from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


# -----------------------------
# Numeric mention model
# -----------------------------

@dataclass(frozen=True)
class NumericMention:
    """A normalized numeric mention extracted from transcript text.

    `value` is a canonical numeric string (e.g., "10", "1.5", "120/80").
    `unit` is an optional canonical unit label (e.g., "mg", "ml", "bpm", "mmhg", "%", "hour", "scale").
    """
    value: str
    unit: str = ""

    @property
    def key(self) -> str:
        return f"{self.value} {self.unit}".strip()


# -----------------------------
# Normalization utilities
# -----------------------------

_WS_RE = re.compile(r"\s+")
_DASH_RE = re.compile(r"[\u2010\u2011\u2012\u2013\u2014\u2015]+")

def _norm_for_numbers(text: str) -> str:
    """Lenient normalization that preserves number-relevant punctuation.

    - Unicode NFKC
    - Lowercase
    - Keep: letters, digits, whitespace, '/', '.', '%', '-', ':', degree symbol
    - Replace other punctuation with spaces
    - Collapse whitespace
    """
    if text is None:
        return ""
    t = unicodedata.normalize("NFKC", str(text)).lower()
    t = _DASH_RE.sub("-", t)
    t = re.sub(r"[^a-z0-9\s\/\.\%\-\°:]+", " ", t)
    t = _WS_RE.sub(" ", t).strip()
    return t


# -----------------------------
# Unit normalization
# -----------------------------

def _norm_unit(raw: str) -> str:
    """Normalize common healthcare units into canonical short labels."""
    if not raw:
        return ""

    u = unicodedata.normalize("NFKC", str(raw)).lower()
    u = re.sub(r"\s+", " ", u).strip()

    # Percent
    if "%" in u or "percent" in u or "percentage" in u:
        return "%"

    # Mass / volume
    if re.fullmatch(r"(mg|milligram|milligrams)", u.replace(" ", "")):
        return "mg"
    if re.fullmatch(r"(g|gram|grams)", u.replace(" ", "")):
        return "g"
    if re.fullmatch(r"(mcg|ug|µg|microgram|micrograms)", u.replace(" ", "")):
        return "mcg"
    if re.fullmatch(r"(ml|milliliter|milliliters|millilitre|millilitres)", u.replace(" ", "")):
        return "ml"
    if re.fullmatch(r"(l|liter|liters|litre|litres)", u.replace(" ", "")):
        return "l"

    # Weight
    if re.fullmatch(r"(kg|kilogram|kilograms)", u.replace(" ", "")):
        return "kg"
    if re.fullmatch(r"(lb|lbs|pound|pounds)", u.replace(" ", "")):
        return "lb"

    # Vitals
    if "beats per minute" in u or u.replace(" ", "") == "bpm":
        return "bpm"
    if u.replace(" ", "") in ("mmhg", "mmhg") or re.fullmatch(r"mm\s*hg", u):
        return "mmhg"

    # Temperature
    u_nospace = u.replace(" ", "").replace("°", "")
    if u_nospace in ("f", "fahrenheit", "degf", "degreesfahrenheit", "degreefahrenheit"):
        return "f"
    if u_nospace in ("c", "celsius", "degc", "degreescelsius", "degreecelsius"):
        return "c"
    if "fahrenheit" in u:
        return "f"
    if "celsius" in u:
        return "c"
    if re.fullmatch(r"°?\s*[fc]", u):
        return u.strip().replace("°", "")

    # Time

    # Counts / dosing forms
    if u_nospace in ("tablet", "tablets"):
        return "tablet"
    if u_nospace in ("pill", "pills"):
        return "pill"
    if u_nospace in ("capsule", "capsules"):
        return "capsule"
    if u_nospace in ("drop", "drops"):
        return "drop"
    if u_nospace in ("puff", "puffs"):
        return "puff"
    if u_nospace in ("unit", "units"):
        return "unit"
    if u_nospace in ("time", "times"):
        return "times"

    if u_nospace in ("h", "hr", "hrs", "hour", "hours"):
        return "hour"
    if u_nospace in ("min", "mins", "minute", "minutes"):
        return "minute"
    if u_nospace in ("sec", "secs", "second", "seconds"):
        return "second"
    if u_nospace in ("day", "days"):
        return "day"
    if u_nospace in ("week", "weeks"):
        return "week"
    if u_nospace in ("month", "months"):
        return "month"
    if u_nospace in ("year", "years"):
        return "year"

    return u_nospace


# -----------------------------
# Number word parsing
# -----------------------------

_ONES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "a": 1, "an": 1,
    "oh": 0,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_SCALES = {
    "hundred": 100,
    "thousand": 1000,
}

def _format_number(val: float) -> str:
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{float(val):.6f}".rstrip("0").rstrip(".")

def _parse_integer_words(words: List[str]) -> Optional[int]:
    """Parse integer number words like 'one hundred twenty three'."""
    if not words:
        return None

    # Common BP-style shorthand: "one twenty five" => 125
    if len(words) in (2, 3) and words[0] in _ONES and 1 <= _ONES[words[0]] <= 9 and words[1] in _TENS:
        base = _ONES[words[0]] * 100 + _TENS[words[1]]
        if len(words) == 3 and words[2] in _ONES:
            base += _ONES[words[2]]
        return base

    total = 0
    current = 0
    for w in words:
        if w == "and":
            continue
        if w in _ONES:
            current += _ONES[w]
            continue
        if w in _TENS:
            current += _TENS[w]
            continue
        if w in _SCALES:
            scale = _SCALES[w]
            if scale == 100:
                current = max(1, current) * 100
            else:
                total += current * scale
                current = 0
            continue
        return None
    return total + current

def parse_number_phrase(phrase: str) -> Optional[float]:
    """Parse a number phrase in English (limited, healthcare-friendly).

    Supports:
      - integers: "ten", "one hundred and twenty"
      - decimals: "one point five"
      - halves/quarters: "a half", "two and a half", "three quarters"
    """
    if not phrase:
        return None

    p = _norm_for_numbers(phrase).replace("-", " ")
    words = [w for w in p.split() if w]

    if not words:
        return None

    # Decimal: "... point ..."
    if "point" in words:
        i = words.index("point")
        int_words = words[:i]
        frac_words = words[i + 1 :]
        int_val = _parse_integer_words(int_words) or 0
        digits = []
        for w in frac_words:
            if w in _ONES and 0 <= _ONES[w] <= 9:
                digits.append(str(_ONES[w]))
            elif w.isdigit():
                digits.extend(list(w))
            else:
                break
        if not digits:
            return None
        try:
            return float(f"{int_val}.{''.join(digits)}")
        except Exception:
            return None

    # Fractions / mixed numbers
    if "half" in words or "quarter" in words:
        if words in (["half"], ["a", "half"], ["an", "half"]):
            return 0.5
        if words in (["quarter"], ["a", "quarter"], ["an", "quarter"]):
            return 0.25

        # "three quarters"
        if len(words) == 2 and words[1] == "quarters" and words[0] in _ONES:
            return _ONES[words[0]] * 0.25

        # "two and a half" / "two and half"
        if "and" in words and words[-1] in ("half", "quarter"):
            j = words.index("and")
            base = _parse_integer_words(words[:j])
            if base is None:
                return None
            frac = 0.5 if words[-1] == "half" else 0.25
            return float(base) + frac

    iv = _parse_integer_words(words)
    if iv is None:
        return None
    return float(iv)


# -----------------------------
# Extraction
# -----------------------------

# Pre-compile unit patterns (regex-friendly)
_UNIT_PATTERNS = [
    r"beats\s+per\s+minute",
    r"mm\s*hg",
    r"mmhg",
    r"milligrams?",
    r"micrograms?",
    r"milliliters?",
    r"liters?",
    r"kilograms?",
    r"pounds?",
    r"mg", r"mcg", r"ug", r"µg", r"g", r"ml", r"l", r"bpm", r"kg", r"lb", r"lbs",
    r"percent", r"%",
    r"degrees?\s*(?:fahrenheit|celsius)?",
    r"fahrenheit", r"celsius",
    r"°\s*[fc]",
    r"\bf\b", r"\bc\b",
    r"hours?", r"hrs?", r"hr",
    r"minutes?", r"mins?", r"min",
    r"seconds?", r"secs?", r"sec",
    r"tablets?", r"pills?", r"capsules?", r"drops?", r"puffs?", r"units?", r"times?",
    r"days?", r"weeks?", r"months?", r"years?",
]

_UNIT_RE_SRC = r"(?:%s)" % "|".join(_UNIT_PATTERNS)

# Digit number with optional thousand separators and decimals
_DIGIT_RE = r"(?:\d{1,4}(?:,\d{3})+|\d+)(?:\.\d+)?"

# 120/80 or 120 over 80 (digits)
_BP_DIGIT_RE = re.compile(rf"\b(?P<a>\d{{2,3}})\s*(?:/|over)\s*(?P<b>\d{{2,3}})\b", flags=re.IGNORECASE)

# Percent (digits)
_PCT_DIGIT_RE = re.compile(rf"\b(?P<num>{_DIGIT_RE})\s*(?:%|percent)(?!\w)", flags=re.IGNORECASE)

# Number + unit (digits)
_DIGIT_UNIT_RE = re.compile(rf"\b(?P<num>{_DIGIT_RE})\s*(?P<unit>{_UNIT_RE_SRC})(?!\w)", flags=re.IGNORECASE)

# Standalone digits (as a fallback)
_STANDALONE_DIGIT_RE = re.compile(rf"\b(?P<num>{_DIGIT_RE})\b", flags=re.IGNORECASE)

# Word-number tokens
_NUMWORD = r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|and|a|an|oh|point|half|quarter|quarters)"
_NUMWORD_SEQ = rf"{_NUMWORD}(?:[-\s]+{_NUMWORD})*"

# Word-number + unit
_WORD_UNIT_RE = re.compile(rf"\b(?P<num>{_NUMWORD_SEQ})\s+(?P<unit>{_UNIT_RE_SRC})(?!\w)", flags=re.IGNORECASE)

# Pain context: allow digits or word numbers without units

# Frequency words like "once/twice/thrice" -> numeric count (unit="times")
_FREQ_WORD_RE = re.compile(r"\b(?P<w>once|twice|thrice)\b", flags=re.IGNORECASE)

_PAIN_CTX_RE = re.compile(
    rf"\b(?:"
    rf"pain(?:\s+(?:level|scale))?(?:\s+(?:is|at))?"
    rf"|level\s+of\s+pain(?:\s+(?:is|at))?"
    rf"|on\s+a\s+scale\s+of"
    rf")\s+(?P<num>{_DIGIT_RE}|{_NUMWORD_SEQ})(?!\w)",
    flags=re.IGNORECASE,
)

# BP context with words: "<numwords> over <numwords>"
_BP_WORD_RE = re.compile(rf"\b(?P<a>{_NUMWORD_SEQ})\s+over\s+(?P<b>{_NUMWORD_SEQ})\b", flags=re.IGNORECASE)


# Time of day (clock time) patterns.
# These help treat equivalent expressions consistently, e.g.:
#   "twelve o'clock" == "12:00" == "12 pm" (when am/pm present)
_TIME_DIGIT_RE = re.compile(r"\b(?P<h>\d{1,2})\s*:\s*(?P<m>\d{2})(?:\s*(?P<ampm>am|pm))?\b", flags=re.IGNORECASE)
_TIME_AMPM_RE = re.compile(r"\b(?P<h>\d{1,2})(?:\s*:\s*(?P<m>\d{2}))?\s*(?P<ampm>am|pm)\b", flags=re.IGNORECASE)
_TIME_OCLOCK_RE = re.compile(rf"\b(?P<h>\d{{1,2}}|{_NUMWORD_SEQ})\s+o\s*clock\b", flags=re.IGNORECASE)
_NOON_MIDNIGHT_RE = re.compile(r"\b(?P<w>noon|midnight)\b", flags=re.IGNORECASE)

# Optional spoken-time forms
_HALF_PAST_RE = re.compile(rf"\bhalf\s+past\s+(?P<h>\d{{1,2}}|{_NUMWORD_SEQ})\b", flags=re.IGNORECASE)
_QUARTER_PAST_RE = re.compile(rf"\bquarter\s+past\s+(?P<h>\d{{1,2}}|{_NUMWORD_SEQ})\b", flags=re.IGNORECASE)
_QUARTER_TO_RE = re.compile(rf"\bquarter\s+to\s+(?P<h>\d{{1,2}}|{_NUMWORD_SEQ})\b", flags=re.IGNORECASE)


def _parse_hour_token(token: str) -> Optional[int]:
    if not token:
        return None
    tok = _norm_for_numbers(token).strip()
    if not tok:
        return None
    if tok.isdigit():
        try:
            h = int(tok)
        except Exception:
            return None
    else:
        val = parse_number_phrase(tok)
        if val is None:
            return None
        # Only accept near-integer hours.
        if abs(val - round(val)) > 1e-6:
            return None
        h = int(round(val))
    if 0 <= h <= 23:
        return h
    return None


def _canonical_time(hour: int, minute: int, ampm: Optional[str] = None) -> Optional[str]:
    if minute < 0 or minute > 59:
        return None
    h = int(hour)
    if ampm:
        ap = ampm.strip().lower()
        if ap not in ("am", "pm"):
            return None
        if h == 12:
            h = 0 if ap == "am" else 12
        elif 1 <= h <= 11:
            h = h + 12 if ap == "pm" else h
        else:
            # if hour is outside 1..12, don't apply am/pm conversion
            return None
    if not (0 <= h <= 23):
        return None
    return f"{h:02d}:{int(minute):02d}"



def extract_numeric_mentions(text: str) -> List[NumericMention]:
    """Extract a list of numeric mentions from text."""
    t = _norm_for_numbers(text)
    mentions: List[NumericMention] = []
    used_spans: List[Tuple[int, int]] = []

    def overlaps(s: int, e: int) -> bool:
        for s2, e2 in used_spans:
            if s < e2 and e > s2:
                return True
        return False

    def add(span: Tuple[int, int], value: str, unit: str = ""):
        s, e = span
        if overlaps(s, e):
            return
        v = (value or "").strip()
        u = (unit or "").strip()
        if not v:
            return
        used_spans.append((s, e))
        mentions.append(NumericMention(value=v, unit=u))

    # 0) Time of day (clock time). This avoids mismatches like:
    #    "twelve o'clock" vs "12:00" vs "12pm".
    for m in _NOON_MIDNIGHT_RE.finditer(t):
        w = (m.group("w") or "").lower()
        canon = "12:00" if w == "noon" else "00:00"
        add(m.span(), canon, "time")

    for m in _TIME_DIGIT_RE.finditer(t):
        try:
            h = int(m.group("h"))
            minute = int(m.group("m"))
        except Exception:
            continue
        canon = _canonical_time(h, minute, m.group("ampm"))
        if canon:
            add(m.span(), canon, "time")

    for m in _TIME_AMPM_RE.finditer(t):
        try:
            h = int(m.group("h"))
        except Exception:
            continue
        try:
            minute = int(m.group("m") or 0)
        except Exception:
            minute = 0
        canon = _canonical_time(h, minute, m.group("ampm"))
        if canon:
            add(m.span(), canon, "time")

    for m in _HALF_PAST_RE.finditer(t):
        h = _parse_hour_token(m.group("h"))
        if h is None:
            continue
        canon = _canonical_time(h, 30)
        if canon:
            add(m.span(), canon, "time")

    for m in _QUARTER_PAST_RE.finditer(t):
        h = _parse_hour_token(m.group("h"))
        if h is None:
            continue
        canon = _canonical_time(h, 15)
        if canon:
            add(m.span(), canon, "time")

    for m in _QUARTER_TO_RE.finditer(t):
        h = _parse_hour_token(m.group("h"))
        if h is None:
            continue
        h2 = (h - 1) % 24
        canon = _canonical_time(h2, 45)
        if canon:
            add(m.span(), canon, "time")

    for m in _TIME_OCLOCK_RE.finditer(t):
        h = _parse_hour_token(m.group("h"))
        if h is None:
            continue
        canon = _canonical_time(h, 0)
        if canon:
            add(m.span(), canon, "time")

    # 1) Blood pressure digits: 120/80 or 120 over 80 (assume mmHg)
    for m in _BP_DIGIT_RE.finditer(t):
        a = m.group("a"); b = m.group("b")
        add(m.span(), f"{int(a)}/{int(b)}", "mmhg")

    # 2) Blood pressure words: "one twenty over eighty"
    for m in _BP_WORD_RE.finditer(t):
        a_phrase = m.group("a"); b_phrase = m.group("b")
        a_val = parse_number_phrase(a_phrase)
        b_val = parse_number_phrase(b_phrase)
        if a_val is None or b_val is None:
            continue
        if not (40 <= a_val <= 260 and 30 <= b_val <= 200):
            continue
        add(m.span(), f"{int(round(a_val))}/{int(round(b_val))}", "mmhg")

    # 3) Percent digits: 93% / 93 percent
    for m in _PCT_DIGIT_RE.finditer(t):
        num = m.group("num").replace(",", "")
        try:
            add(m.span(), _format_number(float(num)), "%")
        except Exception:
            add(m.span(), num, "%")

    # 4) Digits + unit
    for m in _DIGIT_UNIT_RE.finditer(t):
        num = m.group("num").replace(",", "")
        unit = _norm_unit(m.group("unit"))
        try:
            add(m.span(), _format_number(float(num)), unit)
        except Exception:
            add(m.span(), num, unit)

    # 5) Word-number + unit: "ten milligrams", "two and a half hours"
    for m in _WORD_UNIT_RE.finditer(t):
        val = parse_number_phrase(m.group("num"))
        if val is None:
            continue
        unit = _norm_unit(m.group("unit"))
        add(m.span(), _format_number(val), unit)

    # 5b) Frequency words: once/twice/thrice -> {1,2,3} times
    for m in _FREQ_WORD_RE.finditer(t):
        w = (m.group("w") or "").lower()
        val_map = {"once": 1, "twice": 2, "thrice": 3}
        if w not in val_map:
            continue
        add(m.span(), str(val_map[w]), "times")

    # 6) Pain level context: number without unit, label as "scale"
    for m in _PAIN_CTX_RE.finditer(t):
        num_s = m.group("num")
        if re.fullmatch(_DIGIT_RE, num_s):
            try:
                add(m.span(), _format_number(float(num_s.replace(",", ""))), "scale")
            except Exception:
                add(m.span(), num_s.replace(",", ""), "scale")
        else:
            val = parse_number_phrase(num_s)
            if val is not None:
                add(m.span(), _format_number(val), "scale")

    # 7) Standalone digits (fallback). Keep unit="".
    for m in _STANDALONE_DIGIT_RE.finditer(t):
        s, e = m.span()
        if overlaps(s, e):
            continue
        num = m.group("num").replace(",", "")
        # Avoid obvious years to reduce noise a bit.
        try:
            iv = int(float(num))
            if 1900 <= iv <= 2100:
                continue
        except Exception:
            pass
        try:
            add(m.span(), _format_number(float(num)))
        except Exception:
            add(m.span(), num)

    return mentions


# -----------------------------
# Scoring
# -----------------------------

def _prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    """Precision/recall/F1 with edge-case handling (keep numeric 0..1)."""
    tp = int(tp); fp = int(fp); fn = int(fn)

    if tp + fp > 0:
        precision = tp / (tp + fp)
    else:
        precision = 1.0 if (tp + fn) == 0 else 0.0

    if tp + fn > 0:
        recall = tp / (tp + fn)
    else:
        # no ref positives; treat as perfect recall
        recall = 1.0

    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0
    return precision, recall, f1


def score_numeric_pair(*, reference_text: str, transcript_text: str) -> Dict[str, Any]:
    """Score numeric mentions between reference and hypothesis transcripts.

    We extract "numeric mentions" (numbers with optional normalized units) from both texts and
    compare them as multisets. This yields detection precision/recall/F1 on numeric mentions.

    Returns:
      num_precision, num_recall, num_f1
      num_tp, num_fp, num_fn
      num_ref_total, num_hyp_total
      missing_in_hyp (list[str]), extra_in_hyp (list[str])
      debug lists (ref_mentions/hyp_mentions truncated)
    """
    ref_mentions = extract_numeric_mentions(reference_text or "")
    hyp_mentions = extract_numeric_mentions(transcript_text or "")

    ref_keys = [m.key for m in ref_mentions if m.key]
    hyp_keys = [m.key for m in hyp_mentions if m.key]

    ref_c = Counter(ref_keys)
    hyp_c = Counter(hyp_keys)

    tp = 0
    for k, ref_n in ref_c.items():
        tp += min(ref_n, hyp_c.get(k, 0))

    ref_total = sum(ref_c.values())
    hyp_total = sum(hyp_c.values())
    fp = hyp_total - tp
    fn = ref_total - tp

    precision, recall, f1 = _prf(tp, fp, fn)

    missing: List[str] = []
    extra: List[str] = []

    for k, n in ref_c.items():
        d = n - hyp_c.get(k, 0)
        if d > 0:
            missing.append(f"{k}×{d}" if d > 1 else k)
    for k, n in hyp_c.items():
        d = n - ref_c.get(k, 0)
        if d > 0:
            extra.append(f"{k}×{d}" if d > 1 else k)

    missing.sort()
    extra.sort()

    return {
        "num_precision": precision,
        "num_recall": recall,
        "num_f1": f1,
        "num_tp": tp,
        "num_fp": fp,
        "num_fn": fn,
        "num_ref_total": ref_total,
        "num_hyp_total": hyp_total,
        "missing_in_hyp": missing,
        "extra_in_hyp": extra,
        "ref_mentions": ref_keys[:200],
        "hyp_mentions": hyp_keys[:200],
    }
