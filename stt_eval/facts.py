from __future__ import annotations

"""Clinical facts scoring (healthcare/eldercare).

This module implements a lightweight, transcript-only scoring method:
given a ground-truth facts JSON (reference/<stem>.facts.json) and a
hypothesis transcript, we check whether the transcript contains
evidence for each declared fact.

Design goals:
  - Backward/forward compatible facts JSON parsing (lenient).
  - Only score facts that are explicitly declared (non-null) in facts.json.
  - Penalize polarity flips (negation mistakes) explicitly.
  - Keep the scoring deterministic and easy to debug.

Important limitation:
  This does NOT do true clinical NLP extraction; it uses pragmatic
  string/regex heuristics suitable for STT evaluation dashboards.
"""

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .numbers import extract_numeric_mentions, NumericMention
from .text_normalize import normalize_for_wer_ground_truth


# -----------------------------
# Models
# -----------------------------


@dataclass(frozen=True)
class BoolConcept:
    """A boolean concept (e.g., symptom present/absent)."""

    category: str
    name: str
    expected: bool
    aliases: Tuple[str, ...] = ()

    @property
    def label(self) -> str:
        return f"{self.category}:{self.name}"


@dataclass(frozen=True)
class NumericConcept:
    """A numeric concept with optional unit (e.g., SpO2 93%)."""

    category: str
    name: str
    value: str
    unit: str = ""
    context_terms: Tuple[str, ...] = ()

    @property
    def label(self) -> str:
        u = f" {self.unit}".strip()
        return f"{self.category}:{self.name}={self.value}{(' ' + self.unit) if self.unit else ''}".strip()

    @property
    def key(self) -> str:
        return f"{self.value} {self.unit}".strip()


@dataclass(frozen=True)
class TextConcept:
    """A string concept (e.g., pain location: lower back)."""

    category: str
    name: str
    phrase: str
    context_terms: Tuple[str, ...] = ()

    @property
    def label(self) -> str:
        return f"{self.category}:{self.name}='{self.phrase}'"


# -----------------------------
# Normalization / matching utils
# -----------------------------


_WS_RE = re.compile(r"\s+")


def _norm(text: str) -> str:
    """Normalize text for robust token matching."""
    return normalize_for_wer_ground_truth(text or "")


def _tokens(text: str) -> List[str]:
    t = _norm(text)
    return t.split() if t else []


def _phrase_tokens(phrase: str) -> List[str]:
    return _tokens(phrase)


def _find_phrase_positions(tokens: List[str], phrase_tokens: List[str]) -> List[int]:
    """Return start indices where phrase_tokens occurs in tokens."""
    if not tokens or not phrase_tokens or len(phrase_tokens) > len(tokens):
        return []
    out: List[int] = []
    m = len(phrase_tokens)
    for i in range(0, len(tokens) - m + 1):
        if tokens[i : i + m] == phrase_tokens:
            out.append(i)
    return out


_NEG_CUES = {
    "no",
    "not",
    "never",
    "without",
    "deny",
    "denies",
    "denied",
    "negative",
    "none",
}


def _is_negated(tokens: List[str], start_idx: int) -> bool:
    """Heuristic negation detection around a concept mention.

    We look for common cues in a small window before the mention.
    This is intentionally conservative.
    """
    if not tokens:
        return False

    # window of 6 tokens before the mention
    w0 = max(0, start_idx - 6)
    window = tokens[w0:start_idx]

    # direct cues
    for t in window:
        if t in _NEG_CUES:
            return True
        # contractions
        if t.endswith("n't"):
            return True

    # bigrams like "negative for"
    if len(window) >= 2:
        for i in range(len(window) - 1):
            if window[i] == "negative" and window[i + 1] == "for":
                return True

    return False


def _any_term_positions(tokens: List[str], terms: Iterable[str]) -> List[int]:
    """Return all start positions of any term/alias."""
    out: List[int] = []
    for term in terms:
        pt = _phrase_tokens(term)
        if not pt:
            continue
        out.extend(_find_phrase_positions(tokens, pt))
    out.sort()
    return out


def _has_context_near(tokens: List[str], idx: int, context_terms: Iterable[str], window: int = 8) -> bool:
    if not context_terms:
        return True
    lo = max(0, idx - window)
    hi = min(len(tokens), idx + window + 1)
    span = tokens[lo:hi]
    span_text = " ".join(span)
    # context terms can be multiword; check each by token matching
    for ct in context_terms:
        cpt = _phrase_tokens(ct)
        if not cpt:
            continue
        if _find_phrase_positions(span, cpt):
            return True
        # fallback substring for short contexts
        if ct in span_text:
            return True
    return False


def _canonical_float_str(x: Any) -> Optional[str]:
    if x is None:
        return None
    try:
        v = float(x)
        if abs(v - round(v)) < 1e-9:
            return str(int(round(v)))
        return f"{v:.6f}".rstrip("0").rstrip(".")
    except Exception:
        return None


# -----------------------------
# Facts parsing
# -----------------------------


def load_facts_json(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("facts JSON must be an object (top-level dict)")
    return data


def _as_list(x: Any) -> List[Any]:
    if x is None:
        return []
    if isinstance(x, list):
        return x
    return [x]


def parse_facts_spec(spec: Dict[str, Any]) -> Tuple[List[BoolConcept], List[NumericConcept], List[TextConcept]]:
    """Parse a facts.json object into concept lists.

    The parser is lenient; unknown keys are ignored.
    Only non-null values create concepts.
    """

    bools: List[BoolConcept] = []
    nums: List[NumericConcept] = []
    texts: List[TextConcept] = []

    # --- pain ---
    pain = spec.get("pain") if isinstance(spec.get("pain"), dict) else {}
    if isinstance(pain, dict):
        present = pain.get("present")
        if isinstance(present, bool):
            bools.append(BoolConcept(category="pain", name="pain", expected=present, aliases=()))

        sev = pain.get("severity_0_10")
        sev_s = _canonical_float_str(sev)
        if sev_s is not None:
            # Use the numeric extractor's pain-context unit label.
            nums.append(
                NumericConcept(
                    category="pain",
                    name="severity_0_10",
                    value=sev_s,
                    unit="scale",
                    context_terms=("pain", "pain level", "scale"),
                )
            )

        loc = pain.get("location")
        for l in _as_list(loc):
            if isinstance(l, str) and l.strip():
                texts.append(TextConcept(category="pain", name="location", phrase=l.strip(), context_terms=("pain",)))

    # --- symptoms ---
    symptoms = spec.get("symptoms")
    for item in _as_list(symptoms):
        if isinstance(item, str) and item.strip():
            bools.append(BoolConcept(category="symptom", name=item.strip(), expected=True, aliases=()))
        elif isinstance(item, dict):
            name = (item.get("name") or item.get("term") or item.get("text") or "").strip()
            if not name:
                continue
            present = item.get("present")
            if present is None:
                # If present not specified, assume it is a positive finding.
                present = True
            if not isinstance(present, bool):
                continue
            aliases = tuple(a.strip() for a in _as_list(item.get("aliases") or item.get("alias")) if isinstance(a, str) and a.strip())
            bools.append(BoolConcept(category="symptom", name=name, expected=present, aliases=aliases))

    # --- events ---
    events = spec.get("events")
    for item in _as_list(events):
        if isinstance(item, str) and item.strip():
            bools.append(BoolConcept(category="event", name=item.strip(), expected=True, aliases=()))
        elif isinstance(item, dict):
            name = (item.get("name") or item.get("term") or item.get("text") or "").strip()
            if not name:
                continue
            occurred = item.get("occurred")
            if occurred is None:
                occurred = item.get("present")
            if occurred is None:
                occurred = True
            if not isinstance(occurred, bool):
                continue
            aliases = tuple(a.strip() for a in _as_list(item.get("aliases") or item.get("alias")) if isinstance(a, str) and a.strip())
            bools.append(BoolConcept(category="event", name=name, expected=occurred, aliases=aliases))

    # --- vitals ---
    vitals = spec.get("vitals") if isinstance(spec.get("vitals"), dict) else {}
    if isinstance(vitals, dict):
        # blood pressure
        bp = vitals.get("blood_pressure")
        sys_v = dia_v = None
        if isinstance(bp, str) and bp.strip():
            m = re.search(r"(?P<a>\d{2,3})\s*(?:/|over)\s*(?P<b>\d{2,3})", bp)
            if m:
                sys_v = m.group("a")
                dia_v = m.group("b")
        elif isinstance(bp, dict):
            sys_v = _canonical_float_str(bp.get("systolic") or bp.get("sys"))
            dia_v = _canonical_float_str(bp.get("diastolic") or bp.get("dia"))
        if sys_v is not None and dia_v is not None:
            nums.append(
                NumericConcept(
                    category="vitals",
                    name="blood_pressure",
                    value=f"{int(float(sys_v))}/{int(float(dia_v))}",
                    unit="mmhg",
                    context_terms=("blood pressure", "bp"),
                )
            )

        pulse = _canonical_float_str(vitals.get("pulse_bpm") or vitals.get("heart_rate_bpm") or vitals.get("hr_bpm"))
        if pulse is not None:
            nums.append(
                NumericConcept(
                    category="vitals",
                    name="pulse_bpm",
                    value=pulse,
                    unit="bpm",
                    context_terms=("pulse", "heart rate"),
                )
            )

        spo2 = _canonical_float_str(vitals.get("spo2_percent") or vitals.get("o2_sat_percent") or vitals.get("oxygen_saturation_percent"))
        if spo2 is not None:
            nums.append(
                NumericConcept(
                    category="vitals",
                    name="spo2_percent",
                    value=spo2,
                    unit="%",
                    context_terms=("oxygen", "spo2", "o2", "sat", "saturation"),
                )
            )

        tf = _canonical_float_str(vitals.get("temperature_f") or vitals.get("temp_f"))
        tc = _canonical_float_str(vitals.get("temperature_c") or vitals.get("temp_c"))
        if tf is not None:
            nums.append(
                NumericConcept(
                    category="vitals",
                    name="temperature_f",
                    value=tf,
                    unit="f",
                    context_terms=("temperature", "temp"),
                )
            )
        if tc is not None:
            nums.append(
                NumericConcept(
                    category="vitals",
                    name="temperature_c",
                    value=tc,
                    unit="c",
                    context_terms=("temperature", "temp"),
                )
            )

    # --- medications ---
    meds = spec.get("medications")
    for item in _as_list(meds):
        if not isinstance(item, dict):
            continue
        name = (item.get("name") or item.get("drug") or item.get("term") or "").strip()
        if not name:
            continue
        aliases = tuple(a.strip() for a in _as_list(item.get("aliases") or item.get("alias")) if isinstance(a, str) and a.strip())

        # If dose/unit provided, treat it as numeric concept scoped to this med.
        dose_s = _canonical_float_str(item.get("dose") or item.get("amount"))
        unit = (item.get("unit") or "").strip().lower()
        if dose_s is not None:
            # Normalize common unit spellings lightly.
            unit = unicodedata.normalize("NFKC", unit)
            unit = re.sub(r"\s+", "", unit)
            unit = unit.replace("µ", "u")
            if unit in ("milligram", "milligrams"):
                unit = "mg"
            if unit in ("microgram", "micrograms", "ug"):
                unit = "mcg"
            if unit in ("milliliter", "milliliters"):
                unit = "ml"

            nums.append(
                NumericConcept(
                    category="med",
                    name=name,
                    value=dose_s,
                    unit=unit,
                    context_terms=(name, *aliases),
                )
            )
        else:
            # Otherwise just check that the med is mentioned.
            bools.append(BoolConcept(category="med", name=name, expected=True, aliases=aliases))

    return bools, nums, texts


# -----------------------------
# Scoring
# -----------------------------


def _prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    tp = int(tp); fp = int(fp); fn = int(fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if (tp + fn) == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def _match_bool(concept: BoolConcept, hyp_tokens: List[str]) -> Tuple[bool, Optional[bool], Optional[int]]:
    """Return (mentioned, polarity_if_mentioned, first_pos)."""
    terms = (concept.name,) + concept.aliases
    positions = _any_term_positions(hyp_tokens, terms)
    if not positions:
        return False, None, None
    pos0 = positions[0]
    neg = _is_negated(hyp_tokens, pos0)
    polarity = not neg
    return True, polarity, pos0


def _match_text(concept: TextConcept, hyp_tokens: List[str]) -> bool:
    positions = _any_term_positions(hyp_tokens, (concept.phrase,))
    if not positions:
        return False
    # If no context terms are provided, any exact phrase match counts.
    if not concept.context_terms:
        return True

    # Otherwise, require at least one matched position to have the expected
    # context nearby. This prevents spurious matches when the phrase appears
    # in an unrelated context.
    for p in positions:
        if _has_context_near(hyp_tokens, p, concept.context_terms, window=10):
            return True
    return False


def _match_numeric(concept: NumericConcept, hyp_text: str, hyp_tokens: List[str], hyp_mentions: List[NumericMention]) -> Tuple[bool, bool]:
    """Return (matched_correct, mentioned_context).

    mentioned_context is True if the concept's context terms are present near any numeric.
    """
    expected_key = concept.key
    expected_val = concept.value
    expected_unit = concept.unit

    # 1) Direct mention match via numeric extractor.
    hyp_keys = [m.key for m in hyp_mentions]
    if expected_key and expected_key in hyp_keys:
        return True, True

    # 2) Lenient fallback: match value with any unit if the context is nearby.
    #    Useful when the transcript drops the unit (e.g., "pulse is 72").
    if expected_val:
        for m in hyp_mentions:
            if m.value != expected_val:
                continue
            # if expected_unit is empty, any is ok
            if not expected_unit:
                return True, True
            # accept missing unit if context exists
            if not m.unit:
                # check context near the numeric mention span by token proximity:
                # We approximate by scanning tokens for context terms anywhere.
                if _any_term_positions(hyp_tokens, concept.context_terms):
                    return True, True
            # accept same canonical unit
            if m.unit == expected_unit:
                return True, True
            # accept percent sign vs 'percent' already canonicalized
            if expected_unit == "%" and m.unit == "%":
                return True, True

    # 3) Special-case: temperature may appear without explicit unit.
    if concept.name.startswith("temperature") and expected_val:
        for m in hyp_mentions:
            if m.value == expected_val and (m.unit in ("", concept.unit)):
                if _any_term_positions(hyp_tokens, concept.context_terms):
                    return True, True

    # Determine if the concept was mentioned (context present) even if value mismatch.
    mentioned_context = bool(_any_term_positions(hyp_tokens, concept.context_terms)) if concept.context_terms else False
    return False, mentioned_context


def score_facts_pair(*, facts_spec: Dict[str, Any], transcript_text: str) -> Dict[str, Any]:
    """Score clinical facts against a hypothesis transcript.

    Returns:
      fact_precision, fact_recall, fact_f1
      fact_tp, fact_fp, fact_fn
      neg_flip_rate, neg_flip_count, neg_total
      missing_facts, extra_facts (string labels)
      details (per-fact debug)
    """

    bool_concepts, num_concepts, text_concepts = parse_facts_spec(facts_spec or {})

    hyp_text = transcript_text or ""
    hyp_tokens = _tokens(hyp_text)
    hyp_mentions = extract_numeric_mentions(hyp_text)

    tp = fp = fn = 0
    neg_flip = 0
    neg_total = 0
    missing: List[str] = []
    extra: List[str] = []
    details: List[Dict[str, Any]] = []

    # --- boolean concepts ---
    for c in bool_concepts:
        mentioned, polarity, pos0 = _match_bool(c, hyp_tokens)
        if not mentioned:
            fn += 1
            missing.append(c.label)
            details.append({"fact": c.label, "type": "bool", "expected": c.expected, "mentioned": False, "polarity": None, "status": "FN"})
            continue

        # polarity: True means affirmative mention, False means negated mention
        assert polarity is not None
        if polarity == c.expected:
            tp += 1
            details.append({"fact": c.label, "type": "bool", "expected": c.expected, "mentioned": True, "polarity": polarity, "status": "TP"})
        else:
            # Wrong polarity: count as both FN (missed correct fact) and FP (asserted opposite)
            fn += 1
            fp += 1
            missing.append(c.label)
            extra.append(c.label)
            neg_flip += 1
            details.append({"fact": c.label, "type": "bool", "expected": c.expected, "mentioned": True, "polarity": polarity, "status": "FLIP"})

        # For negation metrics, only count when the concept is mentioned.
        neg_total += 1

    # --- numeric concepts ---
    for c in num_concepts:
        matched, mentioned_context = _match_numeric(c, hyp_text, hyp_tokens, hyp_mentions)
        if matched:
            tp += 1
            details.append({"fact": c.label, "type": "num", "expected": c.key, "matched": True, "status": "TP"})
        else:
            fn += 1
            missing.append(c.label)
            # If context appears but the expected numeric did not, treat as a mismatch (FP+FN).
            if mentioned_context:
                fp += 1
                extra.append(c.label)
                details.append({"fact": c.label, "type": "num", "expected": c.key, "matched": False, "status": "MISMATCH"})
            else:
                details.append({"fact": c.label, "type": "num", "expected": c.key, "matched": False, "status": "FN"})

    # --- text concepts ---
    for c in text_concepts:
        ok = _match_text(c, hyp_tokens)
        if ok:
            tp += 1
            details.append({"fact": c.label, "type": "text", "expected": c.phrase, "matched": True, "status": "TP"})
        else:
            fn += 1
            missing.append(c.label)
            details.append({"fact": c.label, "type": "text", "expected": c.phrase, "matched": False, "status": "FN"})

    precision, recall, f1 = _prf(tp, fp, fn)
    neg_flip_rate = (neg_flip / neg_total) if neg_total > 0 else None

    return {
        "fact_precision": precision,
        "fact_recall": recall,
        "fact_f1": f1,
        "fact_tp": tp,
        "fact_fp": fp,
        "fact_fn": fn,
        "neg_flip_rate": neg_flip_rate,
        "neg_flip_count": neg_flip,
        "neg_total": neg_total,
        "missing_facts": missing,
        "extra_facts": extra,
        "details": details,
    }


# -----------------------------
# Template generation (annotation helper)
# -----------------------------

_SYMPTOM_LEXICON = [
    # Common eldercare / triage symptoms
    "chest pain",
    "shortness of breath",
    "difficulty breathing",
    "dizziness",
    "lightheadedness",
    "nausea",
    "vomiting",
    "fever",
    "cough",
    "headache",
    "confusion",
    "weakness",
    "fatigue",
    "swelling",
    "bleeding",
    "diarrhea",
    "constipation",
]

_EVENT_LEXICON = [
    "fall",
    "fainting",
    "missed dose",
    "skipped dose",
    "missed medication",
    "refused medication",
    "refused food",
    "refused to eat",
]

_MED_PATTERNS = [
    # "take ibuprofen 200 mg"
    re.compile(r"\b(?:take|taking|took|give|given|giving|start|started|on)\s+(?P<name>[a-z][a-z\-]*(?:\s+[a-z][a-z\-]*){0,2})\s+(?P<dose>\d+(?:\.\d+)?)\s*(?P<unit>mg|mcg|g|ml)\b"),
    # "200 mg of ibuprofen"
    re.compile(r"\b(?P<dose>\d+(?:\.\d+)?)\s*(?P<unit>mg|mcg|g|ml)\s+(?:of\s+)?(?P<name>[a-z][a-z\-]*(?:\s+[a-z][a-z\-]*){0,2})\b"),
]

def _to_float_or_int(x: str):
    try:
        f = float(x)
        if abs(f - round(f)) < 1e-9:
            return int(round(f))
        return f
    except Exception:
        return x

def _clean_name(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"[^a-z0-9\s\-]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    # Drop leading filler words
    s = re.sub(r"^(the|a|an)\s+", "", s)
    return s

def generate_facts_template_from_transcript(transcript_text: str, domain: str = "healthcare_eldercare") -> Dict[str, Any]:
    """Generate a draft facts.json template from a transcript.

    This is an annotation helper. It attempts to prefill likely vitals / meds /
    symptoms from the transcript using simple heuristics and the numeric extractor.

    IMPORTANT: The output SHOULD BE REVIEWED by a human before being used as GT.
    """
    transcript_text = transcript_text or ""
    tokens = _tokens(transcript_text)

    # Numeric mentions
    mentions = extract_numeric_mentions(transcript_text)
    # Count duplicates (multiset)
    counts: Dict[str, int] = {}
    for m in mentions:
        counts[m.key] = counts.get(m.key, 0) + 1
    mentions_out = [
        {"value": m.value, "unit": m.unit, "key": m.key, "count": counts.get(m.key, 1)}
        for m in mentions
    ]

    # Heuristic regex helpers on a lenient lowercase text
    t = unicodedata.normalize("NFKC", transcript_text).lower()
    t = re.sub(r"\s+", " ", t).strip()

    # Vitals defaults
    vitals: Dict[str, Any] = {
        "blood_pressure": None,
        "pulse_bpm": None,
        "spo2_percent": None,
        "temperature_f": None,
        "temperature_c": None,
    }

    # Blood pressure: prefer numeric extractor bp mention
    for m in mentions:
        if m.unit == "mmhg" and "/" in m.value:
            vitals["blood_pressure"] = m.value
            break

    # Pulse / heart rate
    m_pulse = re.search(r"\b(?:pulse|heart rate|hr)\b[^0-9]{0,20}(?P<num>\d{2,3})\b", t)
    if m_pulse:
        vitals["pulse_bpm"] = int(m_pulse.group("num"))
    else:
        for m in mentions:
            if m.unit == "bpm":
                try:
                    v = int(float(m.value))
                    if 25 <= v <= 260:
                        vitals["pulse_bpm"] = v
                        break
                except Exception:
                    continue

    # SpO2 / oxygen saturation
    m_spo2 = re.search(r"\b(?:spo2|o2\s*sat|oxygen\s*saturation|saturation|sat)\b[^0-9]{0,25}(?P<num>\d{2,3})\s*(?:%|percent)?", t)
    if m_spo2:
        vitals["spo2_percent"] = int(m_spo2.group("num"))
    else:
        # fallback: any percent mention + context word anywhere
        has_o2_ctx = any(w in tokens for w in ("oxygen", "spo2", "saturation", "o2", "sat"))
        if has_o2_ctx:
            for m in mentions:
                if m.unit == "%":
                    try:
                        v = int(float(m.value))
                        if 50 <= v <= 100:
                            vitals["spo2_percent"] = v
                            break
                    except Exception:
                        continue

    # Temperature
    m_temp = re.search(r"\b(?:temperature|temp)\b[^0-9]{0,25}(?P<num>\d+(?:\.\d+)?)\s*(?:°?\s*(?P<u>[fc])|degrees?\s*(?P<u2>fahrenheit|celsius))?", t)
    if m_temp:
        val = float(m_temp.group("num"))
        u = (m_temp.group("u") or "")
        if not u and m_temp.group("u2"):
            u2 = m_temp.group("u2")
            u = "f" if "fahr" in u2 else "c"
        # guess if unit missing
        if not u:
            if 93.0 <= val <= 110.0:
                u = "f"
            elif 30.0 <= val <= 45.0:
                u = "c"
        if u == "f":
            vitals["temperature_f"] = val if abs(val - round(val)) > 1e-9 else int(round(val))
        elif u == "c":
            vitals["temperature_c"] = val if abs(val - round(val)) > 1e-9 else int(round(val))

    # Pain
    pain_present = None
    pain_sev = None
    pain_loc: List[str] = []

    # Pain severity (scale 0-10) detection
    m_pain = re.search(r"\b(?:pain(?: level)?|on a scale of)\b[^0-9]{0,25}(?P<num>\d{1,2})\b(?:\s*(?:/|out of)\s*10\b)?", t)
    if m_pain:
        try:
            v = int(m_pain.group("num"))
            if 0 <= v <= 10:
                pain_sev = v
        except Exception:
            pass
    else:
        # pattern like "8 out of 10 pain"
        m_pain2 = re.search(r"\b(?P<num>\d{1,2})\s*(?:/|out of)\s*10\b[^a-z]{0,10}\bpain\b", t)
        if m_pain2:
            try:
                v = int(m_pain2.group("num"))
                if 0 <= v <= 10:
                    pain_sev = v
            except Exception:
                pass

    # Pain polarity suggestion (conservative).
    # - If the transcript explicitly says "no pain" / "not in pain" / "without pain" => present=False
    # - If a pain severity was detected => present=True
    # - Otherwise keep null unless there is an explicit "in pain" statement.
    if re.search(r"\b(?:no|not|without)\s+pain\b", t) or re.search(r"\bnot\s+in\s+pain\b", t):
        pain_present = False
    elif pain_sev is not None:
        pain_present = True
    elif re.search(r"\b(?:in|with)\s+pain\b", t):
        pain_present = True

    # Symptoms (auto-detected)
    symptoms: List[Dict[str, Any]] = []
    for phrase in _SYMPTOM_LEXICON:
        pos = _any_term_positions(tokens, (phrase,))
        if not pos:
            continue
        present = not _is_negated(tokens, pos[0])
        symptoms.append({"name": phrase, "present": present})

    # Events (auto-detected)
    events: List[Dict[str, Any]] = []
    for phrase in _EVENT_LEXICON:
        pos = _any_term_positions(tokens, (phrase,))
        if not pos:
            continue
        occurred = not _is_negated(tokens, pos[0])
        events.append({"name": phrase, "occurred": occurred})

    # Medications (very simple heuristic)
    meds: List[Dict[str, Any]] = []
    seen_med = set()
    for pat in _MED_PATTERNS:
        for m in pat.finditer(t):
            name = _clean_name(m.group("name"))
            if not name or len(name) < 2:
                continue
            dose = _to_float_or_int(m.group("dose"))
            unit = (m.group("unit") or "").lower()
            key = (name, str(dose), unit)
            if key in seen_med:
                continue
            seen_med.add(key)
            meds.append({"name": name, "dose": dose, "unit": unit, "aliases": []})

    template: Dict[str, Any] = {
        "domain": domain or "healthcare_eldercare",
        "__generated": True,
        "__needs_review": True,
        "hints": {
            "numeric_mentions": mentions_out,
            "note": "Auto-generated draft. Review carefully and set unknown fields to null.",
        },
        "pain": {
            "present": pain_present,
            "severity_0_10": pain_sev,
            "location": pain_loc,
        },
        "symptoms": symptoms,
        "medications": meds,
        "vitals": vitals,
        "events": events,
    }
    return template
