from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata
from typing import Dict, List, Literal, Optional, Tuple
from pathlib import Path
from functools import lru_cache



# -----------------------------
# Normalization (WER-oriented)
# -----------------------------

# Matches bracketed non-lexical tags like [laughter], (noise), {crosstalk}
_NON_LEXICAL_TAG_RE = re.compile(r"(\[[^\]]*\]|\([^\)]*\)|\{[^\}]*\})")

# Replace most punctuation/symbols with space.
# Keep apostrophes (') because they often belong inside English words (don't, I'm).
_PUNCT_TO_SPACE_RE = re.compile(r"[^\w\s']+", flags=re.UNICODE)

# Treat hyphens/dashes as word separators.
_DASH_RE = re.compile(r"[\u2010\u2011\u2012\u2013\u2014\u2015\-]+")

# Collapse whitespace.
_WS_RE = re.compile(r"\s+")

# Blood pressure / fraction-like patterns: canonicalize "150/79" and "150 over 79" -> "150 79"
_BP_SLASH_RE = re.compile(r"\b(\d{2,3})\s*/\s*(\d{2,3})\b")
_BP_OVER_RE  = re.compile(r"\b(\d{2,3})\s+over\s+(\d{2,3})\b")

# Common filler / hesitation tokens to remove (WER-oriented), e.g., "hmm", "mmm", "mm", "um"
_FILLER_RE = re.compile(r"\b(?:hmm+|mmm+|mm|um+)\b")
# --- number/time normalization (WER-oriented) ---
# We canonicalize to *digits* (not words) because many STT engines emit digits
# and because digit->word can create unnatural tokens (e.g., "12:00" -> "twelve zero").
# This block focuses on small numbers (0-99) and "o'clock" times.
_TIME_COLON_RE = re.compile(r"\b(\d{1,2})\s*:\s*(\d{2})\b")
_OCLOCK_DIGIT_RE = re.compile(r"\b(\d{1,2})\s*o'?clock\b")
# Matches number words in [0..99], including hyphenated forms like "twenty-one"
_NUMWORD_0_99_RE = re.compile(
    r"\b("
    r"zero|one|two|three|four|five|six|seven|eight|nine|"
    r"ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty(?:[-\s](?:one|two|three|four|five|six|seven|eight|nine))?|"
    r"thirty(?:[-\s](?:one|two|three|four|five|six|seven|eight|nine))?|"
    r"forty(?:[-\s](?:one|two|three|four|five|six|seven|eight|nine))?|"
    r"fifty(?:[-\s](?:one|two|three|four|five|six|seven|eight|nine))?|"
    r"sixty(?:[-\s](?:one|two|three|four|five|six|seven|eight|nine))?|"
    r"seventy(?:[-\s](?:one|two|three|four|five|six|seven|eight|nine))?|"
    r"eighty(?:[-\s](?:one|two|three|four|five|six|seven|eight|nine))?|"
    r"ninety(?:[-\s](?:one|two|three|four|five|six|seven|eight|nine))?"
    r")\b"
)

_SMALL_WORD_TO_INT = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS_WORD_TO_INT = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

def _words_to_int_0_99(phrase: str) -> Optional[int]:
    # phrase is already lowercased in normalize_for_wer
    parts = phrase.replace("-", " ").split()
    if not parts:
        return None
    if len(parts) == 1:
        w = parts[0]
        if w in _SMALL_WORD_TO_INT:
            return _SMALL_WORD_TO_INT[w]
        if w in _TENS_WORD_TO_INT:
            return _TENS_WORD_TO_INT[w]
        return None
    if len(parts) == 2:
        tens, ones = parts
        if tens in _TENS_WORD_TO_INT and ones in _SMALL_WORD_TO_INT:
            o = _SMALL_WORD_TO_INT[ones]
            if 1 <= o <= 9:
                return _TENS_WORD_TO_INT[tens] + o
    return None

def _normalize_number_words_0_99(text: str) -> str:
    def repl(m: re.Match) -> str:
        n = _words_to_int_0_99(m.group(0))
        return str(n) if n is not None else m.group(0)
    return _NUMWORD_0_99_RE.sub(repl, text)

def _normalize_time(text: str) -> str:
    # "12:00" -> "12 00"
    text = _TIME_COLON_RE.sub(
    lambda m: f"{int(m.group(1))} {'00' if int(m.group(2)) == 0 else int(m.group(2))}",
    text
)

    # "12 o'clock" / "12 oclock" -> "12 00"
    text = _OCLOCK_DIGIT_RE.sub(lambda m: f"{m.group(1)} 00", text)
    return text

def _normalize_bp(text: str) -> str:
    # Normalize spoken BP "150 over 79" -> "150 79"
    text = _BP_OVER_RE.sub(r"\1 \2", text)
    # Normalize slash BP "150/79" -> "150 79"
    text = _BP_SLASH_RE.sub(r"\1 \2", text)
    return text

def _remove_fillers(text: str) -> str:
    # Remove hesitation markers; do this before punctuation-to-space to avoid leaving stray punctuation tokens.
    return _FILLER_RE.sub(" ", text)

@dataclass(frozen=True)
class NormalizationConfig:
    """Config for a basic, English-oriented WER normalization."""
    unicode_form: Literal["NFC", "NFD", "NFKC", "NFKD"] = "NFKC"
    lowercase: bool = True
    remove_non_lexical_tags: bool = True
    dash_as_space: bool = True
    keep_apostrophes: bool = True
    normalize_numbers_0_99: bool = True
    normalize_time: bool = True
    normalize_bp: bool = True
    remove_fillers: bool = True


@lru_cache(maxsize=8)
@lru_cache(maxsize=8)
def load_equiv_rules(tsv_path: str) -> Tuple[List[Tuple[re.Pattern, str]], Dict[str, str]]:
    """
    Load equivalence rules from a TSV/whitespace file:

      canonical<TAB>variant1,variant2,...

    - Token variants (single word) are applied as a token map: variant -> canonical.
    - Phrase variants (contain spaces) are applied as regex substitutions on the normalized text:
        "all right" -> "alright"
      (This enables fair, data-driven multi-token equivalence without hard-coding words in code.)

    Returns:
      (phrase_rules, token_map)
        phrase_rules: list of (compiled_regex, replacement_canonical)
        token_map: dict {variant_token -> canonical_token} including canonical -> canonical

    Notes:
    - All keys are lowercased to match normalization.
    - Phrase rules are applied *before* token mapping.
    """
    p = Path(tsv_path)
    if not p.exists():
        return ([], {})

    phrase_rules: List[Tuple[re.Pattern, str]] = []
    token_map: Dict[str, str] = {}

    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue

        # Accept either TSV (preferred) or whitespace-separated lines.
        # Some editors/clipboard operations can silently replace tabs with spaces.
        if "\t" in line:
            parts = line.split("\t", 1)
        else:
            parts = re.split(r"\s+", line, maxsplit=1)
        if len(parts) < 2:
            continue

        canon = parts[0].strip().lower()
        variants = [v.strip().lower() for v in parts[1].split(",") if v.strip()]

        # canonical -> canonical
        token_map[canon] = canon

        for v in variants:
            # Phrase variant: contains whitespace after trimming (multi-token)
            if " " in v:
                toks = [t for t in v.split() if t]
                if not toks:
                    continue
                # Match whole tokens with flexible whitespace between them
                pat = r"\b" + r"\s+".join(re.escape(t) for t in toks) + r"\b"
                phrase_rules.append((re.compile(pat), canon))
            else:
                token_map[v] = canon

    return (phrase_rules, token_map)


def load_equiv_map(tsv_path: str) -> Dict[str, str]:
    """
    Backward-compatible token-only equivalence map loader.
    Phrase rules are available via load_equiv_rules().
    """
    _, token_map = load_equiv_rules(tsv_path)
    return token_map


def apply_equiv_phrases(text: str, phrase_rules: List[Tuple[re.Pattern, str]]) -> str:
    if not text or not phrase_rules:
        return text
    for pat, repl in phrase_rules:
        text = pat.sub(repl, text)
    return text


def apply_equiv_token_map(text: str, equiv: Dict[str, str]) -> str:
    if not text or not equiv:
        return text
    toks = text.split()
    toks = [equiv.get(t, t) for t in toks]
    return " ".join(toks)


def apply_equiv_map(text: str, equiv: Dict[str, str]) -> str:
    """
    Backward-compatible wrapper (token-only).
    For phrase support, call apply_equiv_phrases() first (see normalize_for_wer()).
    """
    return apply_equiv_token_map(text, equiv)


def normalize_for_wer(
    text: str,
    cfg: NormalizationConfig = NormalizationConfig(),
    equiv_path: Optional[str] = None,
) -> str:
    """Normalize text into a WER-ready string (tokenized by spaces)."""
    if text is None:
        return ""

    text = unicodedata.normalize(cfg.unicode_form, text)
    if cfg.lowercase:
        text = text.lower()
        
    if cfg.normalize_numbers_0_99:
        text = _normalize_number_words_0_99(text)

    if cfg.normalize_time:
        text = _normalize_time(text)

    if cfg.normalize_bp:
        text = _normalize_bp(text)

    if cfg.remove_fillers:
        text = _remove_fillers(text)

    if cfg.remove_non_lexical_tags:
        text = _NON_LEXICAL_TAG_RE.sub(" ", text)

    if cfg.dash_as_space:
        text = _DASH_RE.sub(" ", text)

    if cfg.keep_apostrophes:
        text = _PUNCT_TO_SPACE_RE.sub(" ", text)
    else:
        text = re.sub(r"[^\w\s]+", " ", text, flags=re.UNICODE)

    text = _WS_RE.sub(" ", text).strip()

    if equiv_path:
        phrase_rules, equiv = load_equiv_rules(equiv_path)

        # Apply multi-token (phrase) equivalences first, then token equivalences.
        if phrase_rules:
            text = apply_equiv_phrases(text, phrase_rules)
            text = _WS_RE.sub(" ", text).strip()

        if equiv:
            text = apply_equiv_token_map(text, equiv)
    return text


def _tokens(text: str, *, normalize: bool, equiv_path: Optional[str] = None) -> List[str]:
    if not text:
        return []
    if normalize:
                text = normalize_for_wer(text, equiv_path=equiv_path)
    return text.split() if text else []


# -----------------------------
# WER computation (S, D, I)
# -----------------------------

@dataclass(frozen=True)
class WerCounts:
    substitutions: int
    deletions: int
    insertions: int
    ref_words: int

    @property
    def wer(self) -> float:
        return (self.substitutions + self.deletions + self.insertions) / max(1, self.ref_words)


@dataclass(frozen=True)
class AlignmentStep:
    """One aligned step between reference and hypothesis tokens."""
    op: Literal["ok", "sub", "del", "ins"]
    ref: Optional[str]  # token from reference (None for insertion)
    hyp: Optional[str]  # token from hypothesis (None for deletion)
    ref_index: Optional[int]  # 0-based index in reference token list
    hyp_index: Optional[int]  # 0-based index in hypothesis token list


def wer_alignment(
    reference: str,
    hypothesis: str,
    *,
    normalize: bool = True,
    equiv_path: Optional[str] = None,
) -> tuple[WerCounts, list[AlignmentStep]]:
    """Compute WER counts plus an alignment describing where the differences are."""
    r = _tokens(reference, normalize=normalize, equiv_path=equiv_path)
    h = _tokens(hypothesis, normalize=normalize, equiv_path=equiv_path)

    n = len(r)
    m = len(h)

    # dp[i][j] = edit distance between r[:i] and h[:j]
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    back: list[list[Literal["ok", "sub", "del", "ins"] | None]] = [[None] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        dp[i][0] = i
        back[i][0] = "del"
    for j in range(1, m + 1):
        dp[0][j] = j
        back[0][j] = "ins"

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if r[i - 1] == h[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                back[i][j] = "ok"
            else:
                sub = dp[i - 1][j - 1] + 1
                dele = dp[i - 1][j] + 1
                ins = dp[i][j - 1] + 1

                best = min(sub, dele, ins)
                dp[i][j] = best
                # Tie-breaking: prefer substitution, then deletion, then insertion (stable & common)
                if best == sub:
                    back[i][j] = "sub"
                elif best == dele:
                    back[i][j] = "del"
                else:
                    back[i][j] = "ins"

    # Backtrace to produce ops (reverse order)
    i, j = n, m
    rev_ops: list[Literal["ok", "sub", "del", "ins"]] = []
    rev_ref: list[Optional[str]] = []
    rev_hyp: list[Optional[str]] = []

    while i > 0 or j > 0:
        op = back[i][j]
        if op is None:
            break

        if op == "ok":
            rev_ops.append("ok")
            rev_ref.append(r[i - 1])
            rev_hyp.append(h[j - 1])
            i -= 1
            j -= 1
        elif op == "sub":
            rev_ops.append("sub")
            rev_ref.append(r[i - 1])
            rev_hyp.append(h[j - 1])
            i -= 1
            j -= 1
        elif op == "del":
            rev_ops.append("del")
            rev_ref.append(r[i - 1])
            rev_hyp.append(None)
            i -= 1
        else:  # ins
            rev_ops.append("ins")
            rev_ref.append(None)
            rev_hyp.append(h[j - 1])
            j -= 1

    # Reverse to forward order and assign indices
    ops = list(reversed(rev_ops))
    refs = list(reversed(rev_ref))
    hyps = list(reversed(rev_hyp))

    steps: list[AlignmentStep] = []
    ref_i = 0
    hyp_i = 0
    S = D = I = 0

    for op, rt, ht in zip(ops, refs, hyps):
        r_idx = None
        h_idx = None
        if op in ("ok", "sub"):
            r_idx = ref_i
            h_idx = hyp_i
            ref_i += 1
            hyp_i += 1
            if op == "sub":
                S += 1
        elif op == "del":
            r_idx = ref_i
            ref_i += 1
            D += 1
        else:  # ins
            h_idx = hyp_i
            hyp_i += 1
            I += 1

        steps.append(AlignmentStep(op=op, ref=rt, hyp=ht, ref_index=r_idx, hyp_index=h_idx))

    counts = WerCounts(substitutions=S, deletions=D, insertions=I, ref_words=n)
    return counts, steps


def format_alignment_diffs(
    steps: list[AlignmentStep],
    *,
    max_lines: int = 200,
) -> str:
    """Human-readable diff: show only SUB/DEL/INS steps."""
    out: list[str] = []
    k = 0
    for s in steps:
        if s.op == "ok":
            continue
        k += 1
        if k > max_lines:
            out.append(f"... (truncated, showing first {max_lines} diffs)")
            break
        if s.op == "sub":
            out.append(f"{k:04d} SUB  ref[{s.ref_index}]={s.ref}  hyp[{s.hyp_index}]={s.hyp}")
        elif s.op == "del":
            out.append(f"{k:04d} DEL  ref[{s.ref_index}]={s.ref}")
        else:
            out.append(f"{k:04d} INS  hyp[{s.hyp_index}]={s.hyp}")
    return "\n".join(out)


def wer_counts(
    reference: str,
    hypothesis: str,
    *,
    normalize: bool = True,
    equiv_path: Optional[str] = None,
) -> WerCounts:
    """Compute WER counts (S, D, I) between reference and hypothesis."""
    counts, _ = wer_alignment(reference, hypothesis, normalize=normalize, equiv_path=equiv_path)
    return counts

# -----------------------------
# CER (Character Error Rate)
# -----------------------------

def _levenshtein_distance(seq_a: str, seq_b: str) -> int:
    """Compute Levenshtein edit distance between two strings.

    Uses a memory-efficient DP implementation (O(min(n,m)) space).
    """
    a = seq_a or ""
    b = seq_b or ""
    if a == b:
        return 0
    # Ensure b is the shorter string to reduce memory usage
    if len(a) < len(b):
        a, b = b, a

    # Now: len(a) >= len(b)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            ins = cur[j - 1] + 1
            delete = prev[j] + 1
            sub = prev[j - 1] + (0 if ca == cb else 1)
            cur.append(min(ins, delete, sub))
        prev = cur
    return prev[-1]


def cer_rate(
    reference: str,
    hypothesis: str,
    *,
    normalize: bool = True,
    equiv_path: Optional[str] = None,
    remove_spaces: bool = True,
) -> float:
    """Compute Character Error Rate (CER) between reference and hypothesis.

    CER = (S + D + I) / max(1, #ref_chars)

    - If normalize=True, we reuse the WER-oriented normalization (including equiv rules),
      then compute CER at the character level.
    - By default we remove spaces before computing CER because whitespace differences can dominate
      character-level scoring and are often not clinically meaningful.

    Returns a float in [0, +inf), where lower is better.
    """
    ref = reference or ""
    hyp = hypothesis or ""

    if normalize:
        ref = normalize_for_wer(ref, equiv_path=equiv_path)
        hyp = normalize_for_wer(hyp, equiv_path=equiv_path)

    if remove_spaces:
        ref = ref.replace(" ", "")
        hyp = hyp.replace(" ", "")

    n = max(1, len(ref))
    dist = _levenshtein_distance(ref, hyp)
    return dist / n
