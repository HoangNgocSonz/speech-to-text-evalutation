from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .wer import normalize_for_wer


# -----------------------------
# Keyword spec model
# -----------------------------

@dataclass(frozen=True)
class KeywordItem:
    term: str
    kind: str = "phrase"  # informational: "token" | "phrase"
    category: str = ""    # optional grouping label (e.g., symptom/medication/vitals)
    aliases: Tuple[str, ...] = ()


# -----------------------------
# Helpers
# -----------------------------

def stem_candidates(stem: str) -> list[str]:
    """Candidate stems for locating keyword files.

    Supports noisy variants like '<base>_noisy' by also trying '<base>'.
    """
    out: list[str] = []

    def add(s: str):
        if s and s not in out:
            out.append(s)

    add(stem)
    for suf in ("_noisy", "-noisy"):
        if stem.endswith(suf):
            add(stem[: -len(suf)])

    return out


def _norm(text: str, mode: str) -> str:
    """Normalize text for keyword matching."""
    if text is None:
        return ""
    if mode == "wer_normalize":
        return normalize_for_wer(text)
    return " ".join(str(text).lower().split()).strip()


def _contains_phrase(hay_norm: str, needle_norm: str) -> bool:
    """Whole-token/phrase contains check using space padding."""
    if not needle_norm:
        return False
    hay = f" {hay_norm} "
    needle = f" {needle_norm} "
    return needle in hay


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """Compute precision/recall/F1 (standard definition).

    Note: For keyword detection we handle the "no GT positives" case separately in
    `score_keywords_pair()` so we can mark PRF as N/A instead of returning 1.0.
    """
    tp = int(tp)
    fp = int(fp)
    fn = int(fn)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return float(precision), float(recall), float(f1)


def _prf_keywords_with_na(tp: int, fp: int, fn: int) -> tuple[Optional[float], Optional[float], Optional[float]]:
    """Keyword PRF with domain-friendly N/A handling.

    If there are no GT positives in the reference transcript (tp+fn==0), then keyword
    PRF is undefined for that sample. In particular, the previous behavior produced
    F1=1.0 when both GT positives and predicted positives were 0, which inflates
    corpus means. We mark such cases as N/A (None).

    Behavior:
      - If gt_pos == 0 and pred_pos == 0: (None, None, None)
      - If gt_pos == 0 and pred_pos  > 0: (0.0, None, None)  # hallucination-only; recall/F1 undefined
      - Else: standard PRF in [0,1]
    """
    tp = int(tp)
    fp = int(fp)
    fn = int(fn)

    gt_pos = tp + fn
    pred_pos = tp + fp

    if gt_pos == 0:
        if pred_pos == 0:
            return None, None, None
        return 0.0, None, None

    precision = tp / pred_pos if pred_pos > 0 else 0.0
    recall = tp / gt_pos
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return float(precision), float(recall), float(f1)


# -----------------------------
# Load + parse keyword JSON
# -----------------------------

def load_keywords_json(path: Path) -> Dict[str, Any]:
    """Load keyword spec from JSON file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return {"keywords": data}
    if isinstance(data, dict):
        if "keywords" in data and isinstance(data["keywords"], list):
            return data
        if "terms" in data and isinstance(data["terms"], list):
            d = dict(data)
            d["keywords"] = d.pop("terms")
            return d
    raise ValueError(f"Unsupported keyword JSON schema in {path}")


def parse_keyword_items(spec: Dict[str, Any]) -> List[KeywordItem]:
    """Parse keyword items from JSON spec.

    Supported:
      - keywords: ["pain", "lower back", ...]
      - keywords: [{term, type/kind, aliases, category/group}, ...]
    """
    items: List[KeywordItem] = []
    raw_list = spec.get("keywords") or []
    for kw in raw_list:
        if isinstance(kw, str):
            term = kw.strip()
            if term:
                items.append(KeywordItem(term=term))
            continue
        if isinstance(kw, dict):
            term = str(kw.get("term") or kw.get("text") or "").strip()
            if not term:
                continue

            # "kind" is usually token/phrase. Many files use "type" for this.
            kind = str(kw.get("kind") or kw.get("match") or kw.get("type") or "phrase").strip() or "phrase"

            # Optional grouping label (domain-specific). If absent, we can still group by kind.
            category = str(kw.get("category") or kw.get("group") or kw.get("label") or "").strip()

            aliases = kw.get("aliases") or kw.get("alias") or []
            if isinstance(aliases, str):
                aliases = [aliases]
            aliases_t = tuple(str(a).strip() for a in aliases if str(a).strip())
            items.append(KeywordItem(term=term, kind=kind, category=category, aliases=aliases_t))
            continue
        # ignore unknown entries
    return items


# -----------------------------
# Locate keyword file
# -----------------------------

def locate_keyword_file(
    *,
    audio_path: Path,
    ref_dir: Optional[Path] = None,
    keyword_dir: Optional[Path] = None,
) -> Optional[Path]:
    """Find the keyword JSON file for an audio file."""
    stems = stem_candidates(audio_path.stem)
    candidates: List[Path] = []

    # 1) Same folder as audio
    for s in stems:
        candidates += [
            audio_path.with_name(f"{s}.keyword.json"),
            audio_path.with_name(f"{s}.keywords.json"),
        ]

    # 2) keyword_dir (optional)
    if keyword_dir is not None:
        for s in stems:
            candidates += [
                keyword_dir / f"{s}.keyword.json",
                keyword_dir / f"{s}.keywords.json",
            ]

    # 3) ref_dir (optional, avoid duplicates)
    if ref_dir is not None and (keyword_dir is None or keyword_dir != ref_dir):
        for s in stems:
            candidates += [
                ref_dir / f"{s}.keyword.json",
                ref_dir / f"{s}.keywords.json",
            ]

    for p in candidates:
        try:
            if p.exists() and p.is_file() and p.stat().st_size > 0:
                return p
        except OSError:
            continue
    return None


# -----------------------------
# Scoring
# -----------------------------

def score_keywords_pair(*, reference_text: str, transcript_text: str, keyword_file: Path) -> Dict[str, Any]:
    """Compute keyword metrics for a transcript, relative to a reference transcript.

    We treat each keyword item as a binary detection:
      - Ground truth positive: keyword appears in reference transcript
      - Predicted positive: keyword appears in hypothesis transcript

    Then compute Precision/Recall/F1 across items.
    """
    spec = load_keywords_json(keyword_file)
    items = parse_keyword_items(spec)

    scoring_cfg = spec.get("scoring") or {}
    match_mode = str(scoring_cfg.get("match_mode") or "wer_normalize")

    ref_norm = _norm(reference_text or "", match_mode)
    hyp_norm = _norm(transcript_text or "", match_mode)

    details: List[Dict[str, Any]] = []

    kw_total = len(items)
    kw_hit = 0  # found in hypothesis (legacy)
    gt_present = 0
    pred_present = 0
    tp = fp = fn = 0

    group_counts: Dict[str, Dict[str, int]] = {}

    for it in items:
        variants = [it.term, *it.aliases]

        matched_ref = None
        matched_hyp = None

        for v in variants:
            v_norm = _norm(v, match_mode)
            if matched_ref is None and _contains_phrase(ref_norm, v_norm):
                matched_ref = v
            if matched_hyp is None and _contains_phrase(hyp_norm, v_norm):
                matched_hyp = v
            if matched_ref is not None and matched_hyp is not None:
                break

        found_ref = matched_ref is not None
        found_hyp = matched_hyp is not None

        if found_hyp:
            kw_hit += 1
        if found_ref:
            gt_present += 1
        if found_hyp:
            pred_present += 1

        if found_ref and found_hyp:
            tp += 1
        elif (not found_ref) and found_hyp:
            fp += 1
        elif found_ref and (not found_hyp):
            fn += 1

        group = it.category or it.kind or "default"
        gc = group_counts.setdefault(group, {"tp": 0, "fp": 0, "fn": 0, "gt": 0, "pred": 0})
        if found_ref:
            gc["gt"] += 1
        if found_hyp:
            gc["pred"] += 1
        if found_ref and found_hyp:
            gc["tp"] += 1
        elif (not found_ref) and found_hyp:
            gc["fp"] += 1
        elif found_ref and (not found_hyp):
            gc["fn"] += 1

        details.append(
            {
                "term": it.term,
                "kind": it.kind,
                "category": it.category,
                "aliases": list(it.aliases),
                "found_ref": found_ref,
                "matched_ref": matched_ref,
                "found_hyp": found_hyp,
                "matched_hyp": matched_hyp,
            }
        )

    kw_miss = kw_total - kw_hit
    keyword_accuracy = (kw_hit / kw_total) if kw_total > 0 else None  # legacy
    missing_terms = [d["term"] for d in details if not d["found_hyp"]]  # legacy

    missing_in_hyp_terms = [d["term"] for d in details if d["found_ref"] and (not d["found_hyp"])]
    extra_in_hyp_terms = [d["term"] for d in details if (not d["found_ref"]) and d["found_hyp"]]

    precision, recall, f1 = _prf_keywords_with_na(tp, fp, fn)

    group_metrics: Dict[str, Any] = {}
    for g, c in group_counts.items():
        # Apply the same N/A rule per group (if a group has no GT positives, PRF is undefined).
        p, r, ff = _prf_keywords_with_na(c.get("tp", 0), c.get("fp", 0), c.get("fn", 0))
        group_metrics[g] = {
            "kw_tp": int(c.get("tp", 0)),
            "kw_fp": int(c.get("fp", 0)),
            "kw_fn": int(c.get("fn", 0)),
            "kw_ref_present": int(c.get("gt", 0)),
            "kw_hyp_present": int(c.get("pred", 0)),
            "kw_precision": p,
            "kw_recall": r,
            "kw_f1": ff,
        }

    return {
        "keyword_file": str(keyword_file),
        "match_mode": match_mode,
        # legacy presence-based metric
        "kw_total": kw_total,
        "kw_hit": kw_hit,
        "kw_miss": kw_miss,
        "keyword_accuracy": keyword_accuracy,
        "missing_terms": missing_terms,
        # detection-based PRF metric (relative to reference transcript)
        "kw_ref_present": gt_present,
        "kw_hyp_present": pred_present,
        "kw_tp": tp,
        "kw_fp": fp,
        "kw_fn": fn,
        "kw_precision": precision,
        "kw_recall": recall,
        "kw_f1": f1,
        "missing_in_hyp_terms": missing_in_hyp_terms,
        "extra_in_hyp_terms": extra_in_hyp_terms,
        # details / breakdown
        "details": details,
        "group_metrics": group_metrics,
    }


def score_keywords(*, transcript_text: str, keyword_file: Path) -> Dict[str, Any]:
    """Compute legacy keyword presence accuracy for a transcript (no reference).

    This is kept for backward compatibility. Prefer `score_keywords_pair()` for
    precision/recall/F1 relative to the reference transcript.
    """
    spec = load_keywords_json(keyword_file)
    items = parse_keyword_items(spec)

    scoring_cfg = spec.get("scoring") or {}
    match_mode = str(scoring_cfg.get("match_mode") or "wer_normalize")

    hay_norm = _norm(transcript_text, match_mode)

    details: List[Dict[str, Any]] = []
    hit = 0

    for it in items:
        variants = [it.term, *it.aliases]
        found_variant = None
        for v in variants:
            v_norm = _norm(v, match_mode)
            if _contains_phrase(hay_norm, v_norm):
                found_variant = v
                break
        ok = found_variant is not None
        if ok:
            hit += 1
        details.append(
            {
                "term": it.term,
                "kind": it.kind,
                "category": it.category,
                "aliases": list(it.aliases),
                "found": ok,
                "matched": found_variant,
            }
        )

    total = len(items)
    miss = total - hit
    acc = (hit / total) if total > 0 else None
    missing_terms = [d["term"] for d in details if not d["found"]]

    return {
        "keyword_file": str(keyword_file),
        "match_mode": match_mode,
        "kw_total": total,
        "kw_hit": hit,
        "kw_miss": miss,
        "keyword_accuracy": acc,
        "missing_terms": missing_terms,
        "details": details,
    }
