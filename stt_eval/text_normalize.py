# Basic WER Ground-Truth Normalization
# Unicode normalization (NFKC) to reduce visually different but equivalent characters.
# Lowercase everything (case-insensitive scoring is common in NIST STT evaluations). 
# Remove punctuation/symbols by turning them into spaces (.,!?;:"()[]{}… etc.).
# Hyphens/dashes (-, –, —) are treated as word separators (replace with spaces).
# Keep apostrophes inside words (e.g., don't) to avoid breaking common English tokens.
# Remove non-lexical event tags if present (e.g., [laughter], (noise), <unk>), because WER is usually computed on lexical tokens after a normalization step. 
# Collapse multiple whitespaces to a single space and trim.

# NIST OpenKWS / KWS eval plans describe an STT scoring pipeline that includes text/token normalization before alignment and error computation (WER).
# NIST KWS15 eval plan targets case-insensitive transcripts (consistent with lowercasing).
# NIST SCTK (Scoring Toolkit) is the official NIST toolkit for scoring/normalization workflows (sclite, etc.).


import re
import unicodedata
from dataclasses import dataclass

# Matches bracketed non-lexical tags like [laughter], (noise), {crosstalk}
_NON_LEXICAL_TAG_RE = re.compile(r"(\[[^\]]*\]|\([^\)]*\)|\{[^\}]*\})")

# Replace most punctuation/symbols with space.
# Keep apostrophes (') because they often belong inside English words (don't, I'm).
_PUNCT_TO_SPACE_RE = re.compile(r"[^\w\s']+", flags=re.UNICODE)

# Treat hyphens/dashes as word separators.
_DASH_RE = re.compile(r"[\u2010\u2011\u2012\u2013\u2014\u2015\-]+")

# Collapse whitespace.
_WS_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class NormalizationConfig:
    unicode_form: str = "NFKC"
    lowercase: bool = True
    remove_non_lexical_tags: bool = True
    dash_as_space: bool = True
    keep_apostrophes: bool = True


def normalize_for_wer_ground_truth(text: str, cfg: NormalizationConfig = NormalizationConfig()) -> str:
    """
    Normalize a human transcript string into a WER-ready *ground-truth* string.

    Rules (basic, English-oriented):
      - Unicode normalize (NFKC)
      - Lowercase
      - Remove bracketed non-lexical tags: [laughter], (noise), {crosstalk}
      - Replace dashes/hyphens with spaces
      - Replace punctuation/symbols with spaces (keep apostrophes)
      - Collapse whitespace
    """
    if text is None:
        return ""

    # 1) Unicode normalization
    text = unicodedata.normalize(cfg.unicode_form, text)

    # 2) Lowercase
    if cfg.lowercase:
        text = text.lower()

    # 3) Remove non-lexical tags (optional)
    if cfg.remove_non_lexical_tags:
        text = _NON_LEXICAL_TAG_RE.sub(" ", text)

    # 4) Dashes to spaces (optional)
    if cfg.dash_as_space:
        text = _DASH_RE.sub(" ", text)

    # 5) Punctuation/symbols to spaces
    #    Keep apostrophes if cfg.keep_apostrophes, otherwise remove them too.
    if cfg.keep_apostrophes:
        text = _PUNCT_TO_SPACE_RE.sub(" ", text)
    else:
        text = re.sub(r"[^\w\s]+", " ", text, flags=re.UNICODE)

    # 6) Collapse whitespace
    text = _WS_RE.sub(" ", text).strip()

    return text


def tokens_for_wer(text: str, cfg: NormalizationConfig = NormalizationConfig()) -> list[str]:
    """
    Convenience: normalize then split into tokens (space-delimited).
    Useful when you later build alignment/WER, but this function itself does not compute WER.
    """
    norm = normalize_for_wer_ground_truth(text, cfg=cfg)
    return norm.split() if norm else []
