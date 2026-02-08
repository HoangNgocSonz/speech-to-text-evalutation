from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
import math
import traceback
from pathlib import Path
from typing import Any, Dict, List
import csv

from .latency_utils import percentile, mean
from .wer import wer_alignment, format_alignment_diffs, cer_rate
from .keywords import locate_keyword_file, score_keywords, score_keywords_pair
from .numbers import score_numeric_pair
from .facts import load_facts_json, score_facts_pair
from .text_normalize import tokens_for_wer

# -----------------------------
# Stem resolution helpers
# -----------------------------

def stem_candidates(stem: str) -> list[str]:
    """Return candidate stems for locating reference/keyword files.

    This supports noisy variants like '<base>_noisy' by also trying '<base>'.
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


# -----------------------------
# Reliability helpers
# -----------------------------

def _safe_read_text(path: Path) -> str:
    try:
        if path.exists():
            return path.read_text(encoding="utf-8")
    except Exception:
        return ""
    return ""


def _is_timeout_exception(e: BaseException) -> bool:
    # Built-in timeout
    if isinstance(e, TimeoutError):
        return True
    # asyncio timeout (used by websockets and other async libs)
    try:
        import asyncio

        if isinstance(e, asyncio.TimeoutError):
            return True
    except Exception:
        pass

    # requests timeout
    try:
        import requests

        if isinstance(e, requests.exceptions.Timeout):
            return True
    except Exception:
        pass

    # botocore timeout (AWS)
    try:
        from botocore.exceptions import ReadTimeoutError, ConnectTimeoutError

        if isinstance(e, (ReadTimeoutError, ConnectTimeoutError)):
            return True
    except Exception:
        pass

    # Fallback: string match
    try:
        return "timeout" in str(e).lower()
    except Exception:
        return False


def _resolve_reference_txt(*, ref_dir: Path, audio_stem: str) -> Path | None:
    for s in stem_candidates(audio_stem):
        p = ref_dir / f"{s}.txt"
        if p.exists() and p.is_file():
            return p
    p = ref_dir / f"{audio_stem}.txt"
    if p.exists() and p.is_file():
        return p
    return None


def _suspect_truncation(*, audio_path: Path, ref_text: str, hyp_text: str) -> bool:
    """Heuristic truncation detector.

    This flags cases where the hypothesis transcript is *much* shorter than the reference.
    It is intentionally conservative (tries to avoid false positives).
    """
    try:
        from .text_normalize import tokens_for_wer

        ref_toks = tokens_for_wer(ref_text)
        hyp_toks = tokens_for_wer(hyp_text)
        if not ref_toks or not hyp_toks:
            return False

        # Only apply on sufficiently long samples.
        if len(ref_toks) < 30:
            return False

        # If hypothesis is extremely short compared to reference, suspect truncation.
        if len(hyp_toks) < max(3, int(0.20 * len(ref_toks))):
            # Optional: require audio duration to be non-trivial (avoid false positives on very short clips)
            try:
                from .realtime_audio import audio_duration_sec

                dur = audio_duration_sec(str(audio_path))
                if dur is not None and dur < 10.0:
                    return False
            except Exception:
                pass
            return True
    except Exception:
        return False
    return False





from .config import STT_SERVICES, GCP_CREDENTIALS_FILE
from .providers.base import STTProvider, STTResult
from .providers.deepgram_provider import DeepgramProvider
from .providers.aws_transcribe_provider import AwsTranscribeProvider
from .providers.google_stt_provider import GoogleSTTProvider


def build_providers() -> List[STTProvider]:
    providers: List[STTProvider] = []
    for name in STT_SERVICES:
        if name == "deepgram":
            providers.append(DeepgramProvider())
        elif name == "aws_transcribe":
            providers.append(AwsTranscribeProvider())
        elif name == "google_stt":
            providers.append(GoogleSTTProvider())
        else:
            raise ValueError(f"Unknown STT service in STT_SERVICES: {name}")
    return providers

def _json_default(obj):
    # boto3 responses often contain datetime objects
    if isinstance(obj, (dt.datetime, dt.date)):
        return obj.isoformat()
    # just in case something like Path slips in
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def save_result(out_root: Path, result: STTResult, *, variant: str = "") -> Path:
    service_dir = out_root / result.service
    service_dir.mkdir(parents=True, exist_ok=True)

    stem = Path(result.audio_path).stem
    txt_path = service_dir / f"{stem}{variant}.txt"
    json_path = service_dir / f"{stem}{variant}.json"

    txt_path.write_text(result.text, encoding="utf-8")
    json_path.write_text(
        json.dumps(result.raw, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )

    return txt_path

def score_wer_for_file(
    *,
    out_root: Path,
    ref_dir: Path,
    service: str,
    audio_path: Path,
    equiv_file: Path,
    normalize: bool = True,
    hyp_path_override: Path | None = None,
) -> Dict:
    """Compute WER + write a diff file showing where reference and hypothesis differ."""
    stem = audio_path.stem
    # Resolve reference stem (e.g., '<base>_noisy' -> '<base>')
    ref_path = None
    for _s in stem_candidates(stem):
        _p = ref_dir / f"{_s}.txt"
        if _p.exists():
            ref_path = _p
            break
    if ref_path is None:
        ref_path = ref_dir / f"{stem}.txt"
    hyp_path = hyp_path_override or (out_root / service / f"{stem}.txt")

    if not ref_path.exists():
        return {
            "audio": audio_path.name,
            "service": service,
            "wer": None,
            "cer": None,
            "error": f"Missing reference: {ref_path}",
        }
    if not hyp_path.exists():
        return {
            "audio": audio_path.name,
            "service": service,
            "wer": None,
            "cer": None,
            "error": f"Missing hypothesis: {hyp_path}",
        }

    ref_text = ref_path.read_text(encoding="utf-8").strip()
    hyp_text = hyp_path.read_text(encoding="utf-8").strip()

    eq_path = str(equiv_file) if equiv_file.exists() else None
    counts, steps = wer_alignment(ref_text, hyp_text, normalize=normalize, equiv_path=eq_path)
    cer = cer_rate(ref_text, hyp_text, normalize=normalize, equiv_path=eq_path)


    # Build diff text (only SUB/DEL/INS)
    diff_body = format_alignment_diffs(steps, max_lines=1000)
    diff_count = sum(1 for s in steps if s.op != "ok")

    # Write diff file
    diff_dir = out_root / "wer_diffs" / service
    diff_dir.mkdir(parents=True, exist_ok=True)
    diff_path = diff_dir / f"{stem}.diff.txt"

    header = [
        f"audio: {audio_path.name}",
        f"service: {service}",
        f"reference: {ref_path}",
        f"hypothesis: {hyp_path}",
        f"normalize: {normalize}",
        f"equiv_file: {eq_path if eq_path else '(none)'}",
        f"WER: {counts.wer:.6f}",
        f"CER: {cer:.6f}",
        f"S={counts.substitutions} D={counts.deletions} I={counts.insertions} N={counts.ref_words}",
        "",
        "DIFFS (SUB/DEL/INS):",
    ]
    diff_path.write_text("\n".join(header) + "\n" + (diff_body or "(no diffs)") + "\n", encoding="utf-8")

    # Preview a few diff lines for JSON / console
    preview_lines = []
    if diff_body:
        preview_lines = diff_body.splitlines()[:5]

    return {
        "audio": audio_path.name,
        "service": service,
        "wer": counts.wer,
        "cer": cer,
        "S": counts.substitutions,
        "D": counts.deletions,
        "I": counts.insertions,
        "N": counts.ref_words,
        "diff_count": diff_count,
        "diff_path": str(diff_path),
        "diff_preview": preview_lines,
        "error": None,
    }



def score_keywords_for_file(
    *,
    out_root: Path,
    ref_dir: Path,
    keyword_dir: Path | None,
    service: str,
    audio_path: Path,
    hyp_path_override: Path | None = None,
) -> Dict:
    """Compute keyword metrics for one (audio, service) hypothesis transcript.

    Keyword JSON file is discovered via `locate_keyword_file`:
      - <audio_dir>/<stem>.keyword(s).json
      - <keyword_dir>/<stem>.keyword(s).json (if provided)
      - <ref_dir>/<stem>.keyword(s).json

    Metrics:
      - Legacy keyword_accuracy (presence hit / total keyword items)
      - Detection PRF relative to reference transcript:
          kw_precision, kw_recall, kw_f1

    Returns dict keys:
      keyword_accuracy, kw_hit, kw_total, kw_miss,
      kw_precision, kw_recall, kw_f1,
      kw_tp, kw_fp, kw_fn, kw_ref_present, kw_hyp_present,
      kw_missing, kw_extra,
      keyword_file, keyword_match_mode, keyword_details, keyword_error
    """
    stem = audio_path.stem
    hyp_path = hyp_path_override or (out_root / service / f"{stem}.txt")
    if not hyp_path.exists():
        return {
            "keyword_accuracy": None,
            "kw_hit": None,
            "kw_total": None,
            "kw_miss": None,
            "kw_precision": None,
            "kw_recall": None,
            "kw_f1": None,
            "kw_tp": None,
            "kw_fp": None,
            "kw_fn": None,
            "kw_ref_present": None,
            "kw_hyp_present": None,
            "kw_missing": None,
            "kw_extra": None,
            "keyword_file": None,
            "keyword_match_mode": None,
            "keyword_details": None,
            "keyword_error": f"Missing hypothesis: {hyp_path}",
        }

    keyword_file = locate_keyword_file(audio_path=audio_path, ref_dir=ref_dir, keyword_dir=keyword_dir)
    if keyword_file is None:
        return {
            "keyword_accuracy": None,
            "kw_hit": None,
            "kw_total": None,
            "kw_miss": None,
            "kw_precision": None,
            "kw_recall": None,
            "kw_f1": None,
            "kw_tp": None,
            "kw_fp": None,
            "kw_fn": None,
            "kw_ref_present": None,
            "kw_hyp_present": None,
            "kw_missing": None,
            "kw_extra": None,
            "keyword_file": None,
            "keyword_match_mode": None,
            "keyword_details": None,
            "keyword_error": "Missing keyword JSON (expected <stem>.keyword.json or <stem>.keywords.json)",
        }

    # Resolve reference transcript stem (e.g., '<base>_noisy' -> '<base>')
    ref_path = None
    for _s in stem_candidates(stem):
        _p = ref_dir / f"{_s}.txt"
        if _p.exists():
            ref_path = _p
            break
    if ref_path is None:
        ref_path = ref_dir / f"{stem}.txt"

    if not ref_path.exists():
        return {
            "keyword_accuracy": None,
            "kw_hit": None,
            "kw_total": None,
            "kw_miss": None,
            "kw_precision": None,
            "kw_recall": None,
            "kw_f1": None,
            "kw_tp": None,
            "kw_fp": None,
            "kw_fn": None,
            "kw_ref_present": None,
            "kw_hyp_present": None,
            "kw_missing": None,
            "kw_extra": None,
            "keyword_file": str(keyword_file),
            "keyword_match_mode": None,
            "keyword_details": None,
            "keyword_error": f"Missing reference transcript for keyword PRF: {ref_path}",
        }

    hyp_text = hyp_path.read_text(encoding="utf-8").strip()
    ref_text = ref_path.read_text(encoding="utf-8").strip()

    try:
        kw = score_keywords_pair(reference_text=ref_text, transcript_text=hyp_text, keyword_file=keyword_file)
        return {
            # legacy
            "keyword_accuracy": kw.get("keyword_accuracy"),
            "kw_hit": kw.get("kw_hit"),
            "kw_total": kw.get("kw_total"),
            "kw_miss": kw.get("kw_miss"),
            # PRF
            "kw_precision": kw.get("kw_precision"),
            "kw_recall": kw.get("kw_recall"),
            "kw_f1": kw.get("kw_f1"),
            "kw_tp": kw.get("kw_tp"),
            "kw_fp": kw.get("kw_fp"),
            "kw_fn": kw.get("kw_fn"),
            "kw_ref_present": kw.get("kw_ref_present"),
            "kw_hyp_present": kw.get("kw_hyp_present"),
            # string summaries for CSV/debug
            "kw_missing": "; ".join(kw.get("missing_in_hyp_terms") or []),
            "kw_extra": "; ".join(kw.get("extra_in_hyp_terms") or []),
            "keyword_file": kw.get("keyword_file"),
            "keyword_match_mode": kw.get("match_mode"),
            # Keep full details in JSON report (not written to CSV).
            "keyword_details": {
                "details": kw.get("details"),
                "group_metrics": kw.get("group_metrics"),
            },
            "keyword_error": None,
        }
    except Exception as e:
        return {
            "keyword_accuracy": None,
            "kw_hit": None,
            "kw_total": None,
            "kw_miss": None,
            "kw_precision": None,
            "kw_recall": None,
            "kw_f1": None,
            "kw_tp": None,
            "kw_fp": None,
            "kw_fn": None,
            "kw_ref_present": None,
            "kw_hyp_present": None,
            "kw_missing": None,
            "kw_extra": None,
            "keyword_file": str(keyword_file),
            "keyword_match_mode": None,
            "keyword_details": None,
            "keyword_error": str(e),
        }






def score_numbers_for_file(
    *,
    out_root: Path,
    ref_dir: Path,
    service: str,
    audio_path: Path,
    hyp_path_override: Path | None = None,
) -> Dict:
    """Compute numeric mention PRF for one (audio, service) hypothesis transcript.

    We extract numeric mentions (numbers + optional units) from the reference and hypothesis transcripts
    and score them as multisets (precision/recall/F1).

    Returns keys:
      num_precision, num_recall, num_f1,
      num_tp, num_fp, num_fn,
      num_ref_total, num_hyp_total,
      num_missing, num_extra,
      num_details, num_error
    """
    stem = audio_path.stem
    hyp_path = hyp_path_override or (out_root / service / f"{stem}.txt")
    if not hyp_path.exists():
        return {
            "num_precision": None,
            "num_recall": None,
            "num_f1": None,
            "num_tp": None,
            "num_fp": None,
            "num_fn": None,
            "num_ref_total": None,
            "num_hyp_total": None,
            "num_missing": None,
            "num_extra": None,
            "num_details": None,
            "num_error": f"Missing hypothesis: {hyp_path}",
        }

    # Resolve reference transcript stem (e.g., '<base>_noisy' -> '<base>')
    ref_path = None
    for _s in stem_candidates(stem):
        _p = ref_dir / f"{_s}.txt"
        if _p.exists():
            ref_path = _p
            break
    if ref_path is None:
        ref_path = ref_dir / f"{stem}.txt"

    if not ref_path.exists():
        return {
            "num_precision": None,
            "num_recall": None,
            "num_f1": None,
            "num_tp": None,
            "num_fp": None,
            "num_fn": None,
            "num_ref_total": None,
            "num_hyp_total": None,
            "num_missing": None,
            "num_extra": None,
            "num_details": None,
            "num_error": f"Missing reference transcript for number scoring: {ref_path}",
        }

    ref_text = ref_path.read_text(encoding="utf-8").strip()
    hyp_text = hyp_path.read_text(encoding="utf-8").strip()

    try:
        res = score_numeric_pair(reference_text=ref_text, transcript_text=hyp_text)
        return {
            "num_precision": res.get("num_precision"),
            "num_recall": res.get("num_recall"),
            "num_f1": res.get("num_f1"),
            "num_tp": res.get("num_tp"),
            "num_fp": res.get("num_fp"),
            "num_fn": res.get("num_fn"),
            "num_ref_total": res.get("num_ref_total"),
            "num_hyp_total": res.get("num_hyp_total"),
            "num_missing": "; ".join((res.get("missing_in_hyp") or [])[:60]),
            "num_extra": "; ".join((res.get("extra_in_hyp") or [])[:60]),
            "num_details": {
                "ref_mentions": res.get("ref_mentions"),
                "hyp_mentions": res.get("hyp_mentions"),
            },
            "num_error": None,
        }
    except Exception as e:
        return {
            "num_precision": None,
            "num_recall": None,
            "num_f1": None,
            "num_tp": None,
            "num_fp": None,
            "num_fn": None,
            "num_ref_total": None,
            "num_hyp_total": None,
            "num_missing": None,
            "num_extra": None,
            "num_details": None,
            "num_error": str(e),
        }



def locate_facts_file(*, audio_path: Path, ref_dir: Path) -> Path | None:
    """Locate <stem>.facts.json inside ref_dir.

    Supports noisy variants like '<base>_noisy' by also trying '<base>'.
    """
    stem = audio_path.stem
    for s in stem_candidates(stem):
        p = ref_dir / f"{s}.facts.json"
        if p.exists() and p.is_file():
            return p
    return None


def score_facts_for_file(
    *,
    out_root: Path,
    ref_dir: Path,
    service: str,
    audio_path: Path,
    hyp_path_override: Path | None = None,
) -> Dict:
    """Compute clinical facts metrics (Fact PRF + negation flip) for one (audio, service).

    Facts are loaded from ref_dir/<stem>.facts.json.
    If the facts file is missing, metrics are None and facts_error is set.

    Returns keys:
      fact_precision, fact_recall, fact_f1,
      fact_tp, fact_fp, fact_fn,
      neg_flip_rate, neg_flip_count, neg_total,
      fact_missing, fact_extra,
      facts_file, facts_details, facts_error
    """
    stem = audio_path.stem
    hyp_path = hyp_path_override or (out_root / service / f"{stem}.txt")
    if not hyp_path.exists():
        return {
            "fact_precision": None,
            "fact_recall": None,
            "fact_f1": None,
            "fact_tp": None,
            "fact_fp": None,
            "fact_fn": None,
            "neg_flip_rate": None,
            "neg_flip_count": None,
            "neg_total": None,
            "fact_missing": None,
            "fact_extra": None,
            "facts_file": None,
            "facts_details": None,
            "facts_error": f"Missing hypothesis: {hyp_path}",
        }

    facts_file = locate_facts_file(audio_path=audio_path, ref_dir=ref_dir)
    if facts_file is None:
        return {
            "fact_precision": None,
            "fact_recall": None,
            "fact_f1": None,
            "fact_tp": None,
            "fact_fp": None,
            "fact_fn": None,
            "neg_flip_rate": None,
            "neg_flip_count": None,
            "neg_total": None,
            "fact_missing": None,
            "fact_extra": None,
            "facts_file": None,
            "facts_details": None,
            "facts_error": "Missing facts JSON (expected <stem>.facts.json in ref_dir)",
        }

    hyp_text = hyp_path.read_text(encoding="utf-8").strip()

    try:
        facts_spec = load_facts_json(facts_file)
        res = score_facts_pair(facts_spec=facts_spec, transcript_text=hyp_text)
        missing = "; ".join((res.get("missing_facts") or [])[:80])
        extra = "; ".join((res.get("extra_facts") or [])[:80])
        return {
            "fact_precision": res.get("fact_precision"),
            "fact_recall": res.get("fact_recall"),
            "fact_f1": res.get("fact_f1"),
            "fact_tp": res.get("fact_tp"),
            "fact_fp": res.get("fact_fp"),
            "fact_fn": res.get("fact_fn"),
            "neg_flip_rate": res.get("neg_flip_rate"),
            "neg_flip_count": res.get("neg_flip_count"),
            "neg_total": res.get("neg_total"),
            "fact_missing": missing,
            "fact_extra": extra,
            "facts_file": str(facts_file),
            "facts_details": {
                "missing_facts": res.get("missing_facts"),
                "extra_facts": res.get("extra_facts"),
                "details": res.get("details"),
            },
            "facts_error": None,
        }
    except Exception as e:
        return {
            "fact_precision": None,
            "fact_recall": None,
            "fact_f1": None,
            "fact_tp": None,
            "fact_fp": None,
            "fact_fn": None,
            "neg_flip_rate": None,
            "neg_flip_count": None,
            "neg_total": None,
            "fact_missing": None,
            "fact_extra": None,
            "facts_file": str(facts_file),
            "facts_details": None,
            "facts_error": str(e),
        }


def main():
    # Ensure logs stream line-by-line even when stdout is piped (e.g., when running
    # under the FastAPI job runner). Without this, Python may buffer output and the
    # UI will only see logs at the end of the run.
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    try:
        sys.stderr.reconfigure(line_buffering=True)
    except Exception:
        pass

    ap = argparse.ArgumentParser()
    ap.add_argument("--audio_dir", default="audio", help="Folder containing .mp3 files")
    ap.add_argument("--out_dir", default="results", help="Output folder root")
    ap.add_argument("--ext", default=".mp3", help="File extension filter")
    ap.add_argument("--ref_dir", default="reference", help="Folder containing ground-truth .txt")
    ap.add_argument(
        "--keyword_dir",
        default=None,
        help="Folder containing <stem>.keyword(s).json files. If omitted, the tool will look next to each audio file, then in ref_dir.",
    )
    ap.add_argument(
        "--no_normalize",
        action="store_true",
        help="Disable normalization before scoring WER (not recommended)",
    )
    ap.add_argument(
        "--equiv_file",
        default=str(Path(__file__).with_name("equiv_words.tsv")),
        help="TSV mapping for equivalent words: canonical<TAB>variants(comma-separated)",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="Force re-transcribe even if results/<service>/<stem>.txt already exists",
    )
    ap.add_argument(
        "--realtime",
        action="store_true",
        help=(
            "Use realtime streaming transcription and measure latency. "
            "WER/keyword are scored on the FINAL streaming transcript (not batch)."
        ),
    )
    ap.add_argument(
        "--rt_chunk_ms",
        type=int,
        default=100,
        help="Realtime chunk size in milliseconds (default: 100)",
    )
    ap.add_argument(
        "--rt_session_sec",
        type=int,
        default=240,
        help="Max duration per realtime session in seconds (default: 240)",
    )
    ap.add_argument(
        "--rt_sample_rate",
        type=int,
        default=16000,
        help="PCM sample rate for realtime streaming (Hz). Default: 16000.",
    )
    args = ap.parse_args()
    # Auto-set Google ADC credentials from repo config if not already set.
    # You can still override by exporting GOOGLE_APPLICATION_CREDENTIALS in your shell.
    if not os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
        default_creds = Path(__file__).with_name("config") / GCP_CREDENTIALS_FILE
        if default_creds.exists():
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(default_creds)

    audio_dir = Path(args.audio_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_dir = Path(args.ref_dir)

    keyword_dir = Path(args.keyword_dir) if args.keyword_dir else None

    equiv_file = Path(args.equiv_file)

    # Output naming
    # New names (preferred): scores.csv / report.json (can include many metrics, not just WER)
    scores_csv_path = out_dir / "scores.csv"
    report_json_path = out_dir / "report.json"

    wer_rows: List[Dict] = []
    normalize = not args.no_normalize

    files = sorted(audio_dir.glob(f"*{args.ext}"))
    if not files:
        print(f"No files found in {audio_dir} with ext {args.ext}")
        return

    providers = build_providers()
    print("Enabled STT services:", [p.name for p in providers])

    def _load_latency(path: Path) -> Dict | None:
        try:
            if path.exists() and path.stat().st_size > 0:
                return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
        return None

    def _latency_matches_cfg(rep: Dict, *, chunk_ms: int, session_sec: int, sample_rate_hz: int) -> bool:
        cfg = (rep or {}).get("config") or {}
        return (
            int(cfg.get("chunk_ms", -1)) == int(chunk_ms)
            and int(cfg.get("session_sec", -1)) == int(session_sec)
            and int(cfg.get("sample_rate_hz", -1)) == int(sample_rate_hz)
            and bool((rep or {}).get("completed"))
        )

    for audio_path in files:
        print(f"\n=== AUDIO: {audio_path.name} ===")
        for p in providers:
            stem = audio_path.stem
            variant = ".realtime" if args.realtime else ""
            transcript_path = out_dir / p.name / f"{stem}{variant}.txt"
            latency_path = out_dir / "latency" / p.name / f"{stem}.latency.json"

            # Base row: always append a row per (audio, service) so we can compute reliability rates.
            row: Dict[str, Any] = {
                "audio": audio_path.name,
                "service": p.name,
            }

            t0 = time.time()
            transcribe_ok = False
            transcribe_error = False
            transcribe_timeout = False
            transcribe_used_cache = False
            transcribe_error_msg: str | None = None

            try:
                if args.realtime:
                    # Realtime mode: require BOTH streaming transcript + latency report.
                    cached_rep = _load_latency(latency_path)
                    cached_ok = (
                        transcript_path.exists()
                        and transcript_path.stat().st_size > 0
                        and cached_rep is not None
                        and _latency_matches_cfg(
                            cached_rep,
                            chunk_ms=args.rt_chunk_ms,
                            session_sec=args.rt_session_sec,
                            sample_rate_hz=args.rt_sample_rate,
                        )
                    )

                    if cached_ok and (not args.force):
                        transcribe_ok = True
                        transcribe_used_cache = True
                        print(
                            f"-> [{p.name}] SKIP REALTIME (cached): results/{p.name}/{stem}{variant}.txt"
                        )
                    else:
                        print(f"-> [{p.name}] realtime streaming...")
                        res = p.transcribe_realtime(
                            str(audio_path),
                            chunk_ms=args.rt_chunk_ms,
                            session_sec=args.rt_session_sec,
                            sample_rate_hz=args.rt_sample_rate,
                        )
                        save_result(out_dir, res, variant=variant)
                        latency_path.parent.mkdir(parents=True, exist_ok=True)
                        latency_rep = (res.raw or {}).get("latency_report")
                        if latency_rep is None:
                            raise RuntimeError("Provider did not return latency_report in realtime mode")
                        latency_path.write_text(
                            json.dumps(latency_rep, ensure_ascii=False, indent=2, default=_json_default),
                            encoding="utf-8",
                        )
                        transcribe_ok = True
                        print(
                            f"   OK  {time.time() - t0:.2f}s | chars={len(res.text)} | saved: results/{p.name}/{stem}{variant}.txt"
                        )
                else:
                    # Batch mode
                    if transcript_path.exists() and transcript_path.stat().st_size > 0 and (not args.force):
                        transcribe_ok = True
                        transcribe_used_cache = True
                        print(f"-> [{p.name}] SKIP STT (found existing): results/{p.name}/{stem}.txt")
                    else:
                        print(f"-> [{p.name}] transcribing...")
                        res = p.transcribe_file(str(audio_path))
                        save_result(out_dir, res)
                        transcribe_ok = True
                        print(f"   OK  {time.time() - t0:.2f}s | chars={len(res.text)} | saved to results/{p.name}/")

            except Exception as e:
                transcribe_ok = False
                transcribe_error = True
                transcribe_timeout = _is_timeout_exception(e)
                transcribe_error_msg = str(e)
                elapsed = time.time() - t0
                short = transcribe_error_msg.splitlines()[0] if transcribe_error_msg else "(unknown)"
                print(f"   FAIL {elapsed:.2f}s | {short}")

            elapsed = time.time() - t0

            # Transcript presence / emptiness
            hyp_text = _safe_read_text(transcript_path).strip()
            if transcribe_ok and (not transcript_path.exists()):
                # Treat this as an error (shouldn't happen, but be safe)
                transcribe_ok = False
                transcribe_error = True
                transcribe_timeout = False
                transcribe_error_msg = f"Transcript file not created: {transcript_path}"

            transcribe_empty = bool(transcribe_ok) and (hyp_text.strip() == "")
            transcribe_nonempty = bool(transcribe_ok) and (not transcribe_empty)

            # Suspected truncation (heuristic): only when we have a non-empty transcript and a reference transcript.
            trunc_suspected = None
            if transcribe_nonempty:
                ref_path_for_trunc = _resolve_reference_txt(ref_dir=ref_dir, audio_stem=stem)
                if ref_path_for_trunc is not None:
                    ref_text_for_trunc = _safe_read_text(ref_path_for_trunc).strip()
                    trunc_suspected = 1 if _suspect_truncation(
                        audio_path=audio_path,
                        ref_text=ref_text_for_trunc,
                        hyp_text=hyp_text,
                    ) else 0

            row.update(
                {
                    "transcribe_ok": 1 if transcribe_ok else 0,
                    "transcribe_nonempty": 1 if transcribe_nonempty else 0,
                    "transcribe_empty": 1 if transcribe_empty else 0,
                    "transcribe_error": 1 if transcribe_error else 0,
                    "transcribe_timeout": 1 if transcribe_timeout else 0,
                    "transcribe_used_cache": 1 if transcribe_used_cache else 0,
                    "transcribe_elapsed_sec": elapsed,
                    "transcribe_error_msg": transcribe_error_msg,
                    "transcribe_trunc_suspected": trunc_suspected,
                }
            )

            # --- Scoring ---
            # Only compute text-based metrics when a hypothesis transcript exists.
            if transcript_path.exists():
                # WER scoring
                row.update(
                    score_wer_for_file(
                        out_root=out_dir,
                        ref_dir=ref_dir,
                        service=p.name,
                        audio_path=audio_path,
                        equiv_file=equiv_file,
                        normalize=normalize,
                        hyp_path_override=transcript_path,
                    )
                )

                kw_row = score_keywords_for_file(
                    out_root=out_dir,
                    ref_dir=ref_dir,
                    keyword_dir=keyword_dir,   # args are already parsed above
                    service=p.name,
                    audio_path=audio_path,
                    hyp_path_override=transcript_path,
                )
                row.update(kw_row)

                num_row = score_numbers_for_file(
                    out_root=out_dir,
                    ref_dir=ref_dir,
                    service=p.name,
                    audio_path=audio_path,
                    hyp_path_override=transcript_path,
                )
                row.update(num_row)

                facts_row = score_facts_for_file(
                    out_root=out_dir,
                    ref_dir=ref_dir,
                    service=p.name,
                    audio_path=audio_path,
                    hyp_path_override=transcript_path,
                )
                row.update(facts_row)

            else:
                # No hypothesis transcript -> leave metrics empty.
                row.update(
                    {
                        "wer": None,
                        "cer": None,
                        "S": None,
                        "D": None,
                        "I": None,
                        "N": None,
                        "diff_count": None,
                        "diff_path": None,
                        "diff_preview": None,
                        "error": None,
                    }
                )
                # keyword/num/facts placeholders
                row.update(
                    {
                        "keyword_accuracy": None,
                        "kw_hit": None,
                        "kw_total": None,
                        "kw_miss": None,
                        "kw_precision": None,
                        "kw_recall": None,
                        "kw_f1": None,
                        "kw_tp": None,
                        "kw_fp": None,
                        "kw_fn": None,
                        "kw_ref_present": None,
                        "kw_hyp_present": None,
                        "kw_missing": None,
                        "kw_extra": None,
                        "keyword_file": None,
                        "keyword_match_mode": None,
                        "keyword_details": None,
                        "keyword_error": None,
                        "num_precision": None,
                        "num_recall": None,
                        "num_f1": None,
                        "num_tp": None,
                        "num_fp": None,
                        "num_fn": None,
                        "num_ref_total": None,
                        "num_hyp_total": None,
                        "num_missing": None,
                        "num_extra": None,
                        "num_details": None,
                        "num_error": None,
                        "fact_precision": None,
                        "fact_recall": None,
                        "fact_f1": None,
                        "fact_tp": None,
                        "fact_fp": None,
                        "fact_fn": None,
                        "neg_flip_rate": None,
                        "neg_flip_count": None,
                        "neg_total": None,
                        "fact_missing": None,
                        "fact_extra": None,
                        "facts_file": None,
                        "facts_details": None,
                        "facts_error": None,
                    }
                )

            # Add latency summary (realtime only)
            if args.realtime:
                rep = _load_latency(latency_path) or {}
                summ = (rep or {}).get("summary") or {}
                sessions = (rep or {}).get("sessions") or []
                rtfs = [s.get("rtf") for s in sessions if isinstance(s, dict) and (s.get("rtf") is not None)]
                rtf_p90 = percentile(rtfs, 90) if rtfs else None
                row.update(
                    {
                        "latency_ttft_p50_ms": summ.get("ttft_p50_ms"),
                        "latency_ttft_p90_ms": summ.get("ttft_p90_ms"),
                        "latency_ttfinal_p50_ms": summ.get("ttfinal_p50_ms"),
                        "latency_ttfinal_p90_ms": summ.get("ttfinal_p90_ms"),
                        "latency_rtf_mean": summ.get("rtf_mean"),
                        "latency_rtf_p90": rtf_p90,
                        "latency_sessions": summ.get("n_sessions"),
                        "latency_file": str(latency_path),
                        "latency_error": None if rep.get("completed") else "Latency report incomplete",
                    }
                )
            else:
                row.update(
                    {
                        "latency_ttft_p50_ms": None,
                        "latency_ttft_p90_ms": None,
                        "latency_ttfinal_p50_ms": None,
                        "latency_ttfinal_p90_ms": None,
                        "latency_rtf_mean": None,
                        "latency_rtf_p90": None,
                        "latency_sessions": None,
                        "latency_file": None,
                        "latency_error": None,
                    }
                )

            # Console prints for quick feedback
            if row.get("wer") is not None:
                print(f"   WER {row['wer']:.3f} | CER={row.get('cer'):.3f} | S={row.get('S')} D={row.get('D')} I={row.get('I')} N={row.get('N')}")
            if row.get("kw_f1") is not None:
                print(
                    f"   KW F1 {row['kw_f1']:.3f} | P={row.get('kw_precision'):.3f} R={row.get('kw_recall'):.3f} "
                    f"| TP={row.get('kw_tp')} FP={row.get('kw_fp')} FN={row.get('kw_fn')}"
                )
            if row.get("num_f1") is not None:
                print(
                    f"   NUM F1 {row['num_f1']:.3f} | P={row.get('num_precision'):.3f} R={row.get('num_recall'):.3f} "
                    f"| TP={row.get('num_tp')} FP={row.get('num_fp')} FN={row.get('num_fn')}"
                )
            if row.get("fact_f1") is not None:
                nf = row.get("neg_flip_rate")
                nf_s = "N/A" if nf is None else f"{float(nf):.3f}"
                print(
                    f"   FACT F1 {row['fact_f1']:.3f} | P={row.get('fact_precision'):.3f} R={row.get('fact_recall'):.3f} | neg_flip={nf_s}"
                )
            if args.realtime and row.get("latency_ttft_p50_ms") is not None:
                print(
                    f"   LAT ttft_p50={row['latency_ttft_p50_ms']:.0f}ms | ttfinal_p50={row.get('latency_ttfinal_p50_ms'):.0f}ms | rtf_mean={row.get('latency_rtf_mean'):.3f}"
                )

            if transcribe_error:
                if transcribe_timeout:
                    print("   RELIABILITY: timeout")
                else:
                    print("   RELIABILITY: transcribe error")
            elif transcribe_empty:
                print("   RELIABILITY: empty transcript")
            elif trunc_suspected == 1:
                print("   RELIABILITY: suspected truncation")

            wer_rows.append(row)

    
    if wer_rows:
        # 1) CSV
        fieldnames = [
            "audio", "service",
            # reliability / health of STT calls
            "transcribe_ok", "transcribe_nonempty", "transcribe_empty",
            "transcribe_error", "transcribe_timeout", "transcribe_trunc_suspected",
            "transcribe_used_cache", "transcribe_elapsed_sec", "transcribe_error_msg",
            # quality metrics
            "wer", "cer", "S", "D", "I", "N",
            "keyword_accuracy", "kw_hit", "kw_total", "kw_miss",
            "kw_precision", "kw_recall", "kw_f1",
            "kw_tp", "kw_fp", "kw_fn", "kw_ref_present", "kw_hyp_present",
            "kw_missing", "kw_extra",
            "keyword_file", "keyword_match_mode", "keyword_error",
            "num_precision", "num_recall", "num_f1",
            "num_tp", "num_fp", "num_fn", "num_ref_total", "num_hyp_total",
            "num_missing", "num_extra", "num_error",
            "fact_precision", "fact_recall", "fact_f1",
            "fact_tp", "fact_fp", "fact_fn",
            "neg_flip_rate", "neg_flip_count", "neg_total",
            "fact_missing", "fact_extra", "facts_file", "facts_error",
            "latency_ttft_p50_ms", "latency_ttft_p90_ms",
            "latency_ttfinal_p50_ms", "latency_ttfinal_p90_ms",
            "latency_rtf_mean", "latency_rtf_p90", "latency_sessions", "latency_file", "latency_error",
            "diff_count", "diff_path", "error",
        ]

        def _write_scores_csv(path: Path, rows: List[Dict]):
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                for r in rows:
                    w.writerow({k: r.get(k) for k in fieldnames})

        # New names
        _write_scores_csv(scores_csv_path, wer_rows)

                # 2) JSON report (versioned schema)
        #    We keep `rows` for backwards compatibility, but the preferred contract for UIs/analytics is:
        #      - metric_registry
        #      - per_audio_metrics[audio][service][metric]
        #      - service_summary[service].metrics[metric].{mean,p50,p90,p95,min,max,n}

        def _is_finite_number(x) -> bool:
            try:
                v = float(x)
                return math.isfinite(v)
            except Exception:
                return False

        def _agg_stats(values: list[float]) -> Dict:
            vals = [float(v) for v in values if _is_finite_number(v)]
            if not vals:
                return {
                    "n": 0,
                    "mean": None,
                    "p50": None,
                    "p90": None,
                    "p95": None,
                    "min": None,
                    "max": None,
                }
            return {
                "n": len(vals),
                "mean": mean(vals),
                "p50": percentile(vals, 50),
                "p90": percentile(vals, 90),
                "p95": percentile(vals, 95),
                "min": min(vals),
                "max": max(vals),
            }

        # Metric registry: stable keys + metadata for UI/analytics.
        # Add future metrics here (e.g., cer, kw_f1, num_f1, neg_flip, fact_f1, reliability, etc.).
        metric_registry = {
            # Reliability (binary 0/1 per audio; per-service mean ~= rate)
            "transcribe_ok": {
                "label": "Transcribe OK",
                "direction": "higher",
                "unit": "",
                "description": "1 if the STT request completed without exception (cached counts as OK); 0 otherwise.",
            },
            "transcribe_nonempty": {
                "label": "Non-empty transcript",
                "direction": "higher",
                "unit": "",
                "description": "1 if transcription succeeded and produced a non-empty transcript; 0 otherwise.",
            },
            "transcribe_empty": {
                "label": "Empty transcript",
                "direction": "lower",
                "unit": "",
                "description": "1 if transcription succeeded but transcript text is empty/whitespace; 0 otherwise.",
            },
            "transcribe_error": {
                "label": "Transcribe error",
                "direction": "lower",
                "unit": "",
                "description": "1 if an exception occurred during transcription; 0 otherwise.",
            },
            "transcribe_timeout": {
                "label": "Timeout",
                "direction": "lower",
                "unit": "",
                "description": "1 if the transcription error was classified as a timeout; 0 otherwise.",
            },
            "transcribe_trunc_suspected": {
                "label": "Suspected truncation",
                "direction": "lower",
                "unit": "",
                "description": "1 if hypothesis transcript is much shorter than reference (heuristic); 0 otherwise.",
            },
            "wer": {
                "label": "WER",
                "direction": "lower",
                "unit": "",
                "description": "Word Error Rate vs reference transcript (lower is better).",
            },
            "cer": {
                "label": "CER",
                "direction": "lower",
                "unit": "",
                "description": "Character Error Rate vs reference transcript (lower is better).",
            },
            "keyword_accuracy": {
                "label": "KW presence rate (legacy)",
                "direction": "higher",
                "unit": "",
                "description": "Legacy metric: fraction of keyword items that appear in the hypothesis transcript (hit/total). This is NOT a classification accuracy because it ignores whether the keywords appear in the reference transcript and does not penalize false positives.",
            },
            "kw_precision": {
                "label": "KW precision",
                "direction": "higher",
                "unit": "",
                "description": "Keyword detection precision relative to the reference transcript (higher is better). If no keyword items appear in the reference transcript for an audio, recall/F1 are N/A and precision is only defined when the hypothesis predicts any keyword (otherwise N/A).",
            },
            "kw_recall": {
                "label": "KW recall",
                "direction": "higher",
                "unit": "",
                "description": "Keyword detection recall relative to the reference transcript (higher is better). N/A for audios where none of the keyword items appear in the reference transcript.",
            },
            "kw_f1": {
                "label": "KW F1",
                "direction": "higher",
                "unit": "",
                "description": "Keyword detection F1 relative to the reference transcript (higher is better). N/A for audios where none of the keyword items appear in the reference transcript.",
            },
            "num_precision": {
                "label": "Num precision",
                "direction": "higher",
                "unit": "",
                "description": "Numeric mention detection precision relative to the reference transcript (higher is better).",
            },
            "num_recall": {
                "label": "Num recall",
                "direction": "higher",
                "unit": "",
                "description": "Numeric mention detection recall relative to the reference transcript (higher is better).",
            },
            "num_f1": {
                "label": "Num F1",
                "direction": "higher",
                "unit": "",
                "description": "Numeric mention detection F1 relative to the reference transcript (higher is better).",
            },
            "fact_precision": {
                "label": "Fact precision",
                "direction": "higher",
                "unit": "",
                "description": "Clinical fact extraction precision from the hypothesis transcript against the ground-truth facts.json (higher is better).",
            },
            "fact_recall": {
                "label": "Fact recall",
                "direction": "higher",
                "unit": "",
                "description": "Clinical fact extraction recall from the hypothesis transcript against the ground-truth facts.json (higher is better).",
            },
            "fact_f1": {
                "label": "Fact F1",
                "direction": "higher",
                "unit": "",
                "description": "Clinical fact extraction F1 from the hypothesis transcript against the ground-truth facts.json (higher is better).",
            },
            "neg_flip_rate": {
                "label": "Negation flip rate",
                "direction": "lower",
                "unit": "",
                "description": "Rate of polarity flips for boolean clinical facts when the concept is mentioned (lower is better).",
            },
            "ttft_p50_ms": {
                "label": "TTFT p50",
                "direction": "lower",
                "unit": "ms",
                "description": "Time-to-first-token p50 in milliseconds (lower is better).",
            },
            "ttft_p90_ms": {
                "label": "TTFT p90",
                "direction": "lower",
                "unit": "ms",
                "description": "Time-to-first-token p90 in milliseconds (lower is better).",
            },
            "ttfinal_p50_ms": {
                "label": "TTFINAL p50",
                "direction": "lower",
                "unit": "ms",
                "description": "Time-to-final transcript p50 in milliseconds (lower is better).",
            },
            "ttfinal_p90_ms": {
                "label": "TTFINAL p90",
                "direction": "lower",
                "unit": "ms",
                "description": "Time-to-final transcript p90 in milliseconds (lower is better).",
            },
            "rtf_mean": {
                "label": "RTF mean",
                "direction": "lower",
                "unit": "",
                "description": "Real-time factor mean (< 1 means faster than realtime; lower is better).",
            },
            "rtf_p90": {
                "label": "RTF p90",
                "direction": "lower",
                "unit": "",
                "description": "Real-time factor p90 across streaming sessions (lower is better).",
            },
        }

        # Per-audio metrics: {audio_name: {service: {metric_key: value}}}
        per_audio_metrics: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for r in wer_rows:
            audio_name = r.get("audio")
            svc = r.get("service")
            if not audio_name or not svc:
                continue
            per_audio_metrics.setdefault(audio_name, {})[svc] = {
                # reliability
                "transcribe_ok": r.get("transcribe_ok"),
                "transcribe_nonempty": r.get("transcribe_nonempty"),
                "transcribe_empty": r.get("transcribe_empty"),
                "transcribe_error": r.get("transcribe_error"),
                "transcribe_timeout": r.get("transcribe_timeout"),
                "transcribe_trunc_suspected": r.get("transcribe_trunc_suspected"),
                "wer": r.get("wer"),
                "cer": r.get("cer"),
                "keyword_accuracy": r.get("keyword_accuracy"),
                "kw_precision": r.get("kw_precision"),
                "kw_recall": r.get("kw_recall"),
                "kw_f1": r.get("kw_f1"),
                "num_precision": r.get("num_precision"),
                "num_recall": r.get("num_recall"),
                "num_f1": r.get("num_f1"),
                "fact_precision": r.get("fact_precision"),
                "fact_recall": r.get("fact_recall"),
                "fact_f1": r.get("fact_f1"),
                "neg_flip_rate": r.get("neg_flip_rate"),
                "ttft_p50_ms": r.get("latency_ttft_p50_ms"),
                "ttft_p90_ms": r.get("latency_ttft_p90_ms"),
                "ttfinal_p50_ms": r.get("latency_ttfinal_p50_ms"),
                "ttfinal_p90_ms": r.get("latency_ttfinal_p90_ms"),
                "rtf_mean": r.get("latency_rtf_mean"),
                "rtf_p90": r.get("latency_rtf_p90"),
            }

        services = sorted({r.get("service") for r in wer_rows if r.get("service")})
        audios = sorted({r.get("audio") for r in wer_rows if r.get("audio")})

        # Aggregate per-service stats
        service_summary_v2: Dict[str, Any] = {}
        for svc in services:
            rows_svc = [r for r in wer_rows if r.get("service") == svc]
            n_rows = len(rows_svc)
            n_error = sum(1 for r in rows_svc if r.get("error"))
            n_keyword_error = sum(1 for r in rows_svc if r.get("keyword_error"))
            n_latency_error = sum(1 for r in rows_svc if r.get("latency_error"))
            n_facts_error = sum(1 for r in rows_svc if r.get("facts_error"))

            # Reliability counters
            n_transcribe_error = sum(1 for r in rows_svc if int(r.get("transcribe_error") or 0) == 1)
            n_transcribe_timeout = sum(1 for r in rows_svc if int(r.get("transcribe_timeout") or 0) == 1)
            n_transcribe_empty = sum(1 for r in rows_svc if int(r.get("transcribe_empty") or 0) == 1)
            n_transcribe_ok = sum(1 for r in rows_svc if int(r.get("transcribe_ok") or 0) == 1)
            n_transcribe_nonempty = sum(1 for r in rows_svc if int(r.get("transcribe_nonempty") or 0) == 1)
            n_trunc_suspected = sum(1 for r in rows_svc if (r.get("transcribe_trunc_suspected") == 1))
            n_trunc_applicable = sum(1 for r in rows_svc if (r.get("transcribe_trunc_suspected") is not None))

            vals_by_metric: Dict[str, list[float]] = {k: [] for k in metric_registry.keys()}
            for audio_name in audios:
                m = (per_audio_metrics.get(audio_name) or {}).get(svc) or {}
                for k in vals_by_metric.keys():
                    v = m.get(k)
                    if _is_finite_number(v):
                        vals_by_metric[k].append(float(v))

            metrics_stats = {k: _agg_stats(vals_by_metric.get(k) or []) for k in metric_registry.keys()}

            # Simple, machine-readable error buckets
            missing_reference = 0
            missing_hypothesis = 0
            missing_facts = 0
            for r in rows_svc:
                err = r.get("error") or ""
                if "Missing reference" in err:
                    missing_reference += 1
                if "Missing hypothesis" in err:
                    missing_hypothesis += 1
                ferr = r.get("facts_error") or ""
                if "Missing facts" in ferr:
                    missing_facts += 1

            service_summary_v2[svc] = {
                "n_rows": n_rows,
                "n_error": n_error,
                "n_keyword_error": n_keyword_error,
                "n_latency_error": n_latency_error,
                "n_facts_error": n_facts_error,
                "reliability": {
                    "n_attempts": n_rows,
                    "n_ok": n_transcribe_ok,
                    "n_nonempty": n_transcribe_nonempty,
                    "n_error": n_transcribe_error,
                    "n_timeout": n_transcribe_timeout,
                    "n_empty": n_transcribe_empty,
                    "n_trunc_suspected": n_trunc_suspected,
                    "n_trunc_applicable": n_trunc_applicable,
                    "ok_rate": (n_transcribe_ok / n_rows) if n_rows else None,
                    "nonempty_rate": (n_transcribe_nonempty / n_rows) if n_rows else None,
                    "error_rate": (n_transcribe_error / n_rows) if n_rows else None,
                    "timeout_rate": (n_transcribe_timeout / n_rows) if n_rows else None,
                    "empty_rate": (n_transcribe_empty / n_rows) if n_rows else None,
                    "trunc_suspected_rate": (n_trunc_suspected / n_trunc_applicable) if n_trunc_applicable else None,
                },
                "errors": {
                    "missing_reference": missing_reference,
                    "missing_hypothesis": missing_hypothesis,
                    "missing_facts": missing_facts,
                },
                "metrics": metrics_stats,
            }

        # Flat summary for backward compatibility with older UIs
        service_summary_flat: Dict[str, Dict[str, Any]] = {}
        for svc, obj in service_summary_v2.items():
            m = (obj or {}).get("metrics") or {}
            rel = (obj or {}).get("reliability") or {}

            def _n(metric_key: str) -> int:
                try:
                    return int((m.get(metric_key) or {}).get("n") or 0)
                except Exception:
                    return 0

            n_latency = max(_n("ttft_p50_ms"), _n("ttfinal_p50_ms"), _n("rtf_mean"), _n("rtf_p90"), _n("ttft_p90_ms"), _n("ttfinal_p90_ms"))

            service_summary_flat[svc] = {
                # reliability (rates across audios in this run)
                "n_attempts": rel.get("n_attempts"),
                "transcribe_ok_rate": rel.get("ok_rate") if rel.get("ok_rate") is not None else (m.get("transcribe_ok") or {}).get("mean"),
                "transcribe_nonempty_rate": rel.get("nonempty_rate") if rel.get("nonempty_rate") is not None else (m.get("transcribe_nonempty") or {}).get("mean"),
                "transcribe_error_rate": rel.get("error_rate") if rel.get("error_rate") is not None else (m.get("transcribe_error") or {}).get("mean"),
                "transcribe_timeout_rate": rel.get("timeout_rate") if rel.get("timeout_rate") is not None else (m.get("transcribe_timeout") or {}).get("mean"),
                "transcribe_empty_rate": rel.get("empty_rate") if rel.get("empty_rate") is not None else (m.get("transcribe_empty") or {}).get("mean"),
                "transcribe_trunc_suspected_rate": rel.get("trunc_suspected_rate") if rel.get("trunc_suspected_rate") is not None else (m.get("transcribe_trunc_suspected") or {}).get("mean"),
                "n_transcribe_error": rel.get("n_error"),
                "n_transcribe_timeout": rel.get("n_timeout"),
                "n_transcribe_empty": rel.get("n_empty"),
                "n_trunc_suspected": rel.get("n_trunc_suspected"),
                "mean_wer": (m.get("wer") or {}).get("mean"),
                "wer_p90": (m.get("wer") or {}).get("p90"),
                "wer_p95": (m.get("wer") or {}).get("p95"),
                "n_wer": (m.get("wer") or {}).get("n"),
                "mean_cer": (m.get("cer") or {}).get("mean"),
                "cer_p90": (m.get("cer") or {}).get("p90"),
                "cer_p95": (m.get("cer") or {}).get("p95"),
                "n_cer": (m.get("cer") or {}).get("n"),
                "n": (m.get("wer") or {}).get("n"),
                "mean_keyword_accuracy": (m.get("keyword_accuracy") or {}).get("mean"),
                "n_kw": (m.get("keyword_accuracy") or {}).get("n"),
                "mean_kw_precision": (m.get("kw_precision") or {}).get("mean"),
                "mean_kw_recall": (m.get("kw_recall") or {}).get("mean"),
                "mean_kw_f1": (m.get("kw_f1") or {}).get("mean"),
                "n_kw_prf": (m.get("kw_f1") or {}).get("n"),
                "mean_num_precision": (m.get("num_precision") or {}).get("mean"),
                "mean_num_recall": (m.get("num_recall") or {}).get("mean"),
                "mean_num_f1": (m.get("num_f1") or {}).get("mean"),
                "n_num_prf": (m.get("num_f1") or {}).get("n"),
                "mean_fact_precision": (m.get("fact_precision") or {}).get("mean"),
                "mean_fact_recall": (m.get("fact_recall") or {}).get("mean"),
                "mean_fact_f1": (m.get("fact_f1") or {}).get("mean"),
                "n_fact_prf": (m.get("fact_f1") or {}).get("n"),
                "mean_neg_flip_rate": (m.get("neg_flip_rate") or {}).get("mean"),
                "n_neg_flip": (m.get("neg_flip_rate") or {}).get("n"),
                "mean_ttft_p50_ms": (m.get("ttft_p50_ms") or {}).get("mean"),
                "mean_ttft_p90_ms": (m.get("ttft_p90_ms") or {}).get("mean"),
                "mean_ttfinal_p50_ms": (m.get("ttfinal_p50_ms") or {}).get("mean"),
                "mean_ttfinal_p90_ms": (m.get("ttfinal_p90_ms") or {}).get("mean"),
                "mean_rtf": (m.get("rtf_mean") or {}).get("mean"),
                "mean_rtf_p90": (m.get("rtf_p90") or {}).get("mean"),
                "n_latency": n_latency,
            }

        report_obj = {
            "report_version": 2,
            "generated_at": dt.datetime.now().isoformat(),
            "config": {
                "audio_dir": str(audio_dir),
                "ref_dir": str(ref_dir),
                "keyword_dir": str(keyword_dir) if keyword_dir else None,
                "equiv_file": str(equiv_file),
                "out_dir": str(out_dir),
                "ext": args.ext,
                "normalize": normalize,
                "realtime": bool(args.realtime),
                "rt_chunk_ms": int(args.rt_chunk_ms),
                "rt_session_sec": int(args.rt_session_sec),
                "rt_sample_rate": int(args.rt_sample_rate),
            },
            "services": services,
            "audios": audios,
            "metric_registry": metric_registry,
            "service_summary": service_summary_v2,
            "service_summary_flat": service_summary_flat,
            "per_audio_metrics": per_audio_metrics,
            # Legacy list-of-rows format (kept for debugging and backwards compatibility)
            "rows": wer_rows,
        }

        service_summary = service_summary_flat  # legacy variable for console printing
        report_json_path.write_text(
            json.dumps(
                report_obj,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        print(f"\nScores written to: {scores_csv_path}")
        print(f"Report written to: {report_json_path}")

        if service_summary:
            print("\n=== SUMMARY (mean) ===")
            for s, dct in service_summary.items():
                if dct["mean_wer"] is None:
                    continue
                mean_wer = dct.get("mean_wer")
                if mean_wer is None:
                    continue
                n_wer = dct.get("n_wer", dct.get("n", 0))

                mean_kw = dct.get("mean_keyword_accuracy")
                n_kw = dct.get("n_kw")

                mean_ttft = dct.get("mean_ttft_p50_ms")
                mean_ttfinal = dct.get("mean_ttfinal_p50_ms")
                mean_rtf = dct.get("mean_rtf")
                n_lat = dct.get("n_latency")

                parts = [f"mean WER={mean_wer:.3f} (n={n_wer})"]
                if mean_kw is not None and n_kw is not None:
                    parts.append(f"mean KW={mean_kw:.3f} (n={n_kw})")
                if mean_ttft is not None and n_lat:
                    parts.append(f"mean TTFT_p50={mean_ttft:.0f}ms (n={n_lat})")
                if mean_ttfinal is not None and n_lat:
                    parts.append(f"mean TTFINAL_p50={mean_ttfinal:.0f}ms")
                if mean_rtf is not None and n_lat:
                    parts.append(f"mean RTF={mean_rtf:.3f}")

                print(f"{s}: " + " | ".join(parts))

    print("\nDone.")


if __name__ == "__main__":
    main()
