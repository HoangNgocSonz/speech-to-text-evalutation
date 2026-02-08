from __future__ import annotations

import json
import os
import re
import shutil
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from subprocess import PIPE, STDOUT, Popen
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from stt_eval.keywords import locate_keyword_file


# Code lives under APP_ROOT. Data (audio/reference/results) lives under DATA_ROOT.
# In AWS deployments, set DATA_ROOT=/data and mount a persistent volume there.
APP_ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("DATA_ROOT", str(APP_ROOT))).resolve()

JOBS_DIR = DATA_ROOT / "results" / "jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------
# Models
# ----------------------------

class RunRequest(BaseModel):
    audio_dir: str = Field(default="audio", description="Folder containing audio files")
    out_dir: str = Field(default="results", description="Output folder root")
    ext: str = Field(default=".mp3", description="File extension filter")
    ref_dir: str = Field(default="reference", description="Folder containing ground-truth .txt")
    keyword_dir: Optional[str] = Field(default=None, description="Optional folder for <stem>.keyword(s).json")

    realtime: bool = Field(default=False)
    force: bool = Field(default=False)
    no_normalize: bool = Field(default=False)

    rt_chunk_ms: int = Field(default=100)
    rt_session_sec: int = Field(default=240)
    rt_sample_rate: int = Field(default=16000)


class FactsTemplateRequest(BaseModel):
    transcript: str = Field(..., description="Reference transcript text to generate a draft facts.json template.")
    domain: str = Field(default="healthcare_eldercare", description="Domain label (for metadata only).")



@dataclass
class Job:
    job_id: str
    status: str  # queued|running|done|error|stopped
    created_at: str
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    exit_code: Optional[int] = None
    params: Dict[str, Any] = None
    cmd: list[str] = None
    log_path: str = ""
    meta_path: str = ""
    error: Optional[str] = None


# ----------------------------
# In-memory job registry
# ----------------------------

_jobs: Dict[str, Job] = {}
_procs: Dict[str, Popen] = {}
_lock = threading.Lock()


# ----------------------------
# Helpers
# ----------------------------

def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())


def _safe_relpath(rel: str) -> Path:
    """Resolve a user-provided path relative to DATA_ROOT, preventing path traversal."""
    if rel is None:
        raise HTTPException(status_code=400, detail="Missing path")
    rel = rel.strip()
    if rel == "":
        raise HTTPException(status_code=400, detail="Empty path")
    # Disallow absolute paths (keeps things predictable for local UI)
    if Path(rel).is_absolute():
        raise HTTPException(status_code=400, detail=f"Absolute paths are not allowed: {rel}")

    p = (DATA_ROOT / rel).resolve()
    try:
        p.relative_to(DATA_ROOT)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Path escapes data root: {rel}")
    return p


# Allow unicode word characters so Vietnamese filenames remain readable.
_FILENAME_SANITIZE_RE = re.compile(r"[^\w._\- ()\[\]]+", flags=re.UNICODE)


def _sanitize_filename(name: str) -> str:
    """Return a filesystem-safe filename (no path separators).

    We keep this fairly permissive (spaces/()[] are ok) because this is a local tool,
    but we still prevent path traversal and control characters.
    """
    if not name:
        return ""
    # Drop any path component that a browser might send.
    name = Path(name).name
    name = name.strip().replace("\x00", "")
    # Replace slashes just in case.
    name = name.replace("/", "_").replace("\\", "_")
    # Replace other weird chars.
    name = _FILENAME_SANITIZE_RE.sub("_", name)
    # Avoid empty / dot names.
    if name in {"", ".", ".."}:
        return ""
    return name


def _unique_path(dir_path: Path, filename: str) -> Path:
    """Return a non-existing file path by appending _N if needed."""
    dir_path.mkdir(parents=True, exist_ok=True)
    p = dir_path / filename
    if not p.exists():
        return p
    stem = p.stem
    suf = p.suffix
    for i in range(1, 10_000):
        cand = dir_path / f"{stem}_{i}{suf}"
        if not cand.exists():
            return cand
    # Extremely unlikely.
    raise HTTPException(status_code=409, detail="Too many files with the same name")


def _parse_keywords_payload(raw: str) -> Dict[str, Any]:
    """Parse keywords input.

    Accepts:
      - JSON list: ["a", "b"]
      - JSON dict: {"keywords": [...]} or {"terms": [...]}
      - Plain text: comma/newline separated
    Returns a JSON-serializable dict in the supported schema.
    """
    raw = (raw or "").strip()
    if not raw:
        raise HTTPException(status_code=400, detail="keywords is required")

    # Try JSON first when it looks like JSON.
    if raw[:1] in ("[", "{"):
        try:
            data = json.loads(raw)
            if isinstance(data, list):
                keywords = [str(x).strip() for x in data if str(x).strip()]
                if not keywords:
                    raise ValueError("empty list")
                return {"keywords": keywords}
            if isinstance(data, dict):
                if isinstance(data.get("keywords"), list):
                    keywords = [str(x).strip() for x in data["keywords"] if str(x).strip()]
                    if not keywords:
                        raise ValueError("empty keywords")
                    # Preserve optional scoring config if the user included it.
                    out = dict(data)
                    out["keywords"] = keywords
                    return out
                if isinstance(data.get("terms"), list):
                    keywords = [str(x).strip() for x in data["terms"] if str(x).strip()]
                    if not keywords:
                        raise ValueError("empty terms")
                    out = dict(data)
                    out["keywords"] = keywords
                    out.pop("terms", None)
                    return out
            # fallthrough -> treat as text
        except Exception:
            # fall back to plain parsing
            pass

    # Plain text parsing: split on newlines / commas.
    parts = []
    for line in raw.splitlines():
        for chunk in line.split(","):
            s = chunk.strip()
            if s:
                parts.append(s)

    # Deduplicate while keeping order.
    seen = set()
    keywords = []
    for p in parts:
        if p.lower() in seen:
            continue
        seen.add(p.lower())
        keywords.append(p)

    if not keywords:
        raise HTTPException(status_code=400, detail="keywords is required")
    return {"keywords": keywords}


def _parse_facts_payload(raw: Optional[str]) -> Optional[Dict[str, Any]]:
    """Parse optional facts JSON payload.

    Accepts:
      - JSON object (dict)
    Returns:
      - dict (JSON-serializable) or None if empty

    Notes:
      - This endpoint is intentionally permissive about schema at this step.
        Later domain-specific evaluation can validate expected keys.
    """
    if raw is None:
        return None
    raw = (raw or "").strip()
    if not raw:
        return None

    # Basic size guard (avoid accidentally pasting huge content).
    if len(raw.encode("utf-8")) > 200_000:
        raise HTTPException(status_code=400, detail="facts payload is too large")

    try:
        data = json.loads(raw)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"facts must be valid JSON: {e}")

    if not isinstance(data, dict):
        raise HTTPException(status_code=400, detail="facts JSON must be an object (top-level dict)")
    return data


def _write_job_meta(job: Job) -> None:
    meta = asdict(job)
    meta_path = Path(job.meta_path)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def _append_log(log_file: Path, line: str) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("a", encoding="utf-8") as f:
        f.write(line)


def _tail_text(path: Path, tail: int = 2000, max_bytes: int = 2_000_000) -> str:
    """Return last ~tail lines of a text file (best-effort)."""
    if not path.exists():
        return ""
    # For simplicity: read last max_bytes and then split.
    data = path.read_bytes()
    if len(data) > max_bytes:
        data = data[-max_bytes:]
    text = data.decode("utf-8", errors="replace")
    lines = text.splitlines()
    if tail and len(lines) > tail:
        lines = lines[-tail:]
    return "\n".join(lines) + ("\n" if lines else "")


# ----------------------------
# Job runner
# ----------------------------

def _run_job(job_id: str) -> None:
    with _lock:
        job = _jobs.get(job_id)
        proc = _procs.get(job_id)

    if not job or not proc:
        return

    log_file = Path(job.log_path)

    job.status = "running"
    job.started_at = _now_iso()
    _write_job_meta(job)

    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            _append_log(log_file, line)
        proc.wait()
        job.exit_code = proc.returncode

        if job.status == "stopped":
            job.finished_at = _now_iso()
        elif proc.returncode == 0:
            job.status = "done"
            job.finished_at = _now_iso()
        else:
            job.status = "error"
            job.finished_at = _now_iso()
            job.error = f"Process exited with code {proc.returncode}"

    except Exception as e:
        job.status = "error"
        job.finished_at = _now_iso()
        job.error = str(e)
    finally:
        _write_job_meta(job)
        with _lock:
            _procs.pop(job_id, None)


def start_job(params: RunRequest) -> Job:
    job_id = uuid.uuid4().hex[:12]

    # Validate paths early and resolve to absolute filesystem paths under DATA_ROOT.
    audio_dir = _safe_relpath(params.audio_dir)
    ref_dir = _safe_relpath(params.ref_dir)
    out_dir = _safe_relpath(params.out_dir)
    keyword_dir = _safe_relpath(params.keyword_dir) if params.keyword_dir else None

    # IMPORTANT: run Python in unbuffered mode so stdout is streamed line-by-line.
    # When stdout is piped (as it is in this API), Python's default buffering can
    # delay output until the process finishes.
    cmd: list[str] = [sys.executable, "-u", "-m", "stt_eval.transcribe_folder"]
    # IMPORTANT: pass absolute paths so the job can run even when DATA_ROOT != APP_ROOT.
    cmd += ["--audio_dir", str(audio_dir)]
    cmd += ["--out_dir", str(out_dir)]
    cmd += ["--ext", params.ext]
    cmd += ["--ref_dir", str(ref_dir)]

    if keyword_dir is not None:
        cmd += ["--keyword_dir", str(keyword_dir)]
    if params.force:
        cmd += ["--force"]
    if params.no_normalize:
        cmd += ["--no_normalize"]

    if params.realtime:
        cmd += ["--realtime"]
        cmd += ["--rt_chunk_ms", str(params.rt_chunk_ms)]
        cmd += ["--rt_session_sec", str(params.rt_session_sec)]
        cmd += ["--rt_sample_rate", str(params.rt_sample_rate)]

    log_path = JOBS_DIR / f"{job_id}.log"
    meta_path = JOBS_DIR / f"{job_id}.json"

    # Ensure out_dir exists
    out_dir.mkdir(parents=True, exist_ok=True)

    # Start process
    # Force unbuffered output in case a different Python entrypoint is used.
    env = dict(os.environ)
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")

    proc = Popen(
        cmd,
        cwd=str(APP_ROOT),
        stdout=PIPE,
        stderr=STDOUT,
        text=True,
        bufsize=1,
        universal_newlines=True,
        env=env,
    )

    job = Job(
        job_id=job_id,
        status="queued",
        created_at=_now_iso(),
        params=params.model_dump(),
        cmd=[str(x) for x in cmd],
        log_path=str(log_path),
        meta_path=str(meta_path),
    )

    with _lock:
        _jobs[job_id] = job
        _procs[job_id] = proc

    # Reset log
    log_path.write_text("", encoding="utf-8")
    _write_job_meta(job)

    t = threading.Thread(target=_run_job, args=(job_id,), daemon=True)
    t.start()

    return job


# ----------------------------
# FastAPI
# ----------------------------

app = FastAPI(title="STT Evaluation API", version="0.1.0")


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "ok": True,
        "python": sys.version.split()[0],
        "app_root": str(APP_ROOT),
        "data_root": str(DATA_ROOT),
    }


@app.get("/api/audios")
def list_audios(
    audio_dir: str = "audio",
    ref_dir: str = "reference",
    keyword_dir: Optional[str] = None,
    ext: Optional[str] = None,
) -> Dict[str, Any]:
    """List audio files and whether they have matching reference/keyword files."""
    a_dir = _safe_relpath(audio_dir)
    r_dir = _safe_relpath(ref_dir)
    k_dir = _safe_relpath(keyword_dir) if keyword_dir else None

    if not a_dir.exists():
        return {"audio_dir": audio_dir, "count": 0, "items": []}

    pattern = f"*{ext}" if ext else "*"
    files = sorted([p for p in a_dir.glob(pattern) if p.is_file()])

    items = []

    def _stem_candidates(stem: str) -> list[str]:
        out: list[str] = []
        def add(s: str):
            if s and s not in out:
                out.append(s)
        add(stem)
        for suf in ("_noisy", "-noisy"):
            if stem.endswith(suf):
                add(stem[: -len(suf)])
        return out

    for p in files:
        stem = p.stem

        # Reference transcript existence
        ref_path = None
        for s in _stem_candidates(stem):
            cand = r_dir / f"{s}.txt"
            if cand.exists() and cand.is_file() and cand.stat().st_size > 0:
                ref_path = cand
                break
        has_ref = ref_path is not None

        # Keyword JSON existence (use the same discovery logic as the scorer)
        kw_path = locate_keyword_file(audio_path=p, ref_dir=r_dir, keyword_dir=k_dir)
        has_kw = kw_path is not None

        # Facts JSON existence (optional clinical ground truth)
        facts_path = None
        for s in _stem_candidates(stem):
            cand = r_dir / f"{s}.facts.json"
            if cand.exists() and cand.is_file() and cand.stat().st_size > 0:
                facts_path = cand
                break
        has_facts = facts_path is not None


        items.append(
            {
                "file": p.name,
                "stem": stem,
                "rel_path": str(p.relative_to(DATA_ROOT)),
                "bytes": p.stat().st_size,
                "mtime": int(p.stat().st_mtime),
                "has_reference": bool(has_ref),
                "reference_rel_path": str(ref_path.relative_to(DATA_ROOT)) if has_ref else None,
                "has_keywords": bool(has_kw),
                "keywords_rel_path": str(kw_path.relative_to(DATA_ROOT)) if has_kw else None,
                "has_facts": bool(has_facts),
                "facts_rel_path": str(facts_path.relative_to(DATA_ROOT)) if has_facts else None,
            }
        )

    return {
        "audio_dir": audio_dir,
        "ref_dir": ref_dir,
        "keyword_dir": keyword_dir,
        "ext": ext,
        "count": len(items),
        "items": items,
    }


@app.post("/api/audios/upload")
def upload_audio(
    file: UploadFile = File(...),
    audio_dir: str = Form("audio"),
    ref_dir: str = Form("reference"),
    keyword_dir: Optional[str] = Form(None),
    transcript: str = Form(...),
    keywords: str = Form(...),
    facts: Optional[str] = Form(None),
    filename: Optional[str] = Form(None),
) -> Dict[str, Any]:
    """Upload one audio file and its ground-truth transcript/keywords.

    - Audio is saved into audio_dir.
    - Transcript is saved into ref_dir as <stem>.txt
    - Keywords are saved into (keyword_dir or ref_dir) as <stem>.keywords.json
    - Facts (optional) are saved into ref_dir as <stem>.facts.json
    """
    if file is None:
        raise HTTPException(status_code=400, detail="Missing file")

    transcript = (transcript or "").strip()
    if not transcript:
        raise HTTPException(status_code=400, detail="transcript is required")

    kw_spec = _parse_keywords_payload(keywords)
    facts_spec = _parse_facts_payload(facts)

    a_dir = _safe_relpath(audio_dir)
    r_dir = _safe_relpath(ref_dir)
    k_dir = _safe_relpath(keyword_dir) if (keyword_dir and keyword_dir.strip()) else None

    # Decide filename
    raw_name = filename.strip() if (filename and filename.strip()) else (file.filename or "")
    safe_name = _sanitize_filename(raw_name)
    if not safe_name:
        # fall back to uuid with best-effort extension
        ext = Path(file.filename or "").suffix or ".bin"
        safe_name = f"audio_{uuid.uuid4().hex[:10]}{ext}"

    # Ensure we keep the original extension if user provided only a stem
    if "." not in safe_name and (file.filename and Path(file.filename).suffix):
        safe_name = safe_name + Path(file.filename).suffix

    # Reject extremely long filenames (helps avoid OS errors)
    if len(safe_name) > 180:
        raise HTTPException(status_code=400, detail="filename is too long")

    # Write the audio file
    audio_path = _unique_path(a_dir, safe_name)
    try:
        with audio_path.open("wb") as f_out:
            shutil.copyfileobj(file.file, f_out)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save audio: {e}")

    stem = audio_path.stem

    # Write transcript
    r_dir.mkdir(parents=True, exist_ok=True)
    ref_path = r_dir / f"{stem}.txt"
    ref_path.write_text(transcript.strip() + "\n", encoding="utf-8")

    # Write keywords
    kw_dir = k_dir or r_dir
    kw_dir.mkdir(parents=True, exist_ok=True)
    kw_path = kw_dir / f"{stem}.keywords.json"
    kw_path.write_text(json.dumps(kw_spec, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write facts (optional)
    facts_path = None
    if facts_spec is not None:
        r_dir.mkdir(parents=True, exist_ok=True)
        facts_path = r_dir / f"{stem}.facts.json"
        facts_path.write_text(json.dumps(facts_spec, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "ok": True,
        "audio": {
            "file": audio_path.name,
            "rel_path": str(audio_path.relative_to(DATA_ROOT)),
            "bytes": audio_path.stat().st_size,
        },
        "reference": {
            "rel_path": str(ref_path.relative_to(DATA_ROOT)),
        },
        "keywords": {
            "rel_path": str(kw_path.relative_to(DATA_ROOT)),
        },
        "facts": {
            "rel_path": str(facts_path.relative_to(DATA_ROOT)) if facts_path else None,
        },
    }


@app.delete("/api/audios")
def delete_audio(
    rel_path: str = Query(..., description="Relative path to the audio file, e.g. audio/foo.mp3"),
    audio_dir: str = Query("audio", description="Audio folder (safety boundary)"),
    ref_dir: str = Query("reference", description="Reference transcript folder"),
    keyword_dir: Optional[str] = Query(None, description="Optional keyword folder"),
    delete_reference: bool = Query(True, description="Also delete <stem>.txt from ref_dir"),
    delete_keywords: bool = Query(True, description="Also delete <stem>.keyword(s).json from keyword_dir/ref_dir"),
    delete_facts: bool = Query(True, description="Also delete <stem>.facts.json from ref_dir"),
) -> Dict[str, Any]:
    """Delete an audio file (and optionally its matching reference/keywords).

    Safety:
      - The audio file must live under `audio_dir`.
      - All deletions are restricted to DATA_ROOT.

    Notes:
      - For transcript/keywords we only delete files matching the *exact* stem of the audio being deleted,
        i.e. <stem>.txt and <stem>.keyword.json / <stem>.keywords.json.
        This avoids accidentally deleting shared reference files for noisy variants.
    """
    a_dir = _safe_relpath(audio_dir)
    r_dir = _safe_relpath(ref_dir)
    k_dir = _safe_relpath(keyword_dir) if (keyword_dir and keyword_dir.strip()) else None

    audio_path = _safe_relpath(rel_path)

    # Ensure audio_path is inside a_dir
    try:
        audio_path.relative_to(a_dir)
    except ValueError:
        raise HTTPException(status_code=400, detail="rel_path must be inside audio_dir")

    if not audio_path.exists() or not audio_path.is_file():
        raise HTTPException(status_code=404, detail="Audio file not found")

    stem = audio_path.stem
    deleted: Dict[str, Any] = {"audio": None, "reference": None, "keywords": [], "facts": None}
    not_found: Dict[str, Any] = {"reference": None, "keywords": [], "facts": None}

    # Delete audio
    try:
        audio_path.unlink()
        deleted["audio"] = str(audio_path.relative_to(DATA_ROOT))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete audio: {e}")

    # Delete transcript (exact stem)
    if delete_reference:
        ref_path = (r_dir / f"{stem}.txt").resolve()
        try:
            ref_path.relative_to(DATA_ROOT)
        except ValueError:
            raise HTTPException(status_code=400, detail="ref_dir escapes data root")
        if ref_path.exists() and ref_path.is_file():
            try:
                ref_path.unlink()
                deleted["reference"] = str(ref_path.relative_to(DATA_ROOT))
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Failed to delete reference: {e}")
        else:
            not_found["reference"] = str(ref_path.relative_to(DATA_ROOT))

    # Delete facts json (exact stem)
    if delete_facts:
        facts_path = (r_dir / f"{stem}.facts.json").resolve()
        try:
            facts_path.relative_to(DATA_ROOT)
        except ValueError:
            raise HTTPException(status_code=400, detail="ref_dir escapes data root")
        if facts_path.exists() and facts_path.is_file():
            try:
                facts_path.unlink()
                deleted["facts"] = str(facts_path.relative_to(DATA_ROOT))
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Failed to delete facts: {e}")
        else:
            not_found["facts"] = str(facts_path.relative_to(DATA_ROOT))

    # Delete keyword json (exact stem)
    if delete_keywords:
        kw_dir = k_dir or r_dir
        candidates = [
            kw_dir / f"{stem}.keyword.json",
            kw_dir / f"{stem}.keywords.json",
        ]
        for kw_path in candidates:
            kw_path = kw_path.resolve()
            try:
                kw_path.relative_to(DATA_ROOT)
            except ValueError:
                raise HTTPException(status_code=400, detail="keyword_dir/ref_dir escapes data root")
            if kw_path.exists() and kw_path.is_file():
                try:
                    kw_path.unlink()
                    deleted["keywords"].append(str(kw_path.relative_to(DATA_ROOT)))
                except Exception as e:
                    raise HTTPException(status_code=500, detail=f"Failed to delete keywords: {e}")
            else:
                not_found["keywords"].append(str(kw_path.relative_to(DATA_ROOT)))

    return {
        "ok": True,
        "rel_path": rel_path,
        "deleted": deleted,
        "not_found": not_found,
    }



@app.post("/api/facts/template")
def generate_facts_template(req: FactsTemplateRequest):
    """Generate a draft facts.json template from a transcript (annotation helper)."""
    from stt_eval.facts import generate_facts_template_from_transcript
    transcript = (req.transcript or "").strip()
    if not transcript:
        raise HTTPException(status_code=400, detail="transcript is empty")
    template = generate_facts_template_from_transcript(transcript, domain=req.domain)
    return {"template": template}


@app.post("/api/run")
def run_eval(req: RunRequest) -> Dict[str, Any]:
    job = start_job(req)
    return {"jobId": job.job_id, "cmd": job.cmd}


@app.get("/api/jobs")
def list_jobs(limit: int = 20) -> Dict[str, Any]:
    with _lock:
        items = list(_jobs.values())
    # newest first
    items = list(reversed(items))
    items = items[: max(1, min(limit, 200))]
    return {
        "jobs": [asdict(j) for j in items],
    }


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> Dict[str, Any]:
    with _lock:
        job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {
        "jobId": job.job_id,
        "status": job.status,
        "created_at": job.created_at,
        "started_at": job.started_at,
        "finished_at": job.finished_at,
        "exit_code": job.exit_code,
        "params": job.params,
        "cmd": job.cmd,
        "log_path": job.log_path,
        "error": job.error,
    }


@app.get("/api/jobs/{job_id}/log")
def get_job_log(job_id: str, tail: int = Query(2000, ge=1, le=20000)):
    with _lock:
        job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    txt = _tail_text(Path(job.log_path), tail=tail)
    return PlainTextResponse(txt)


@app.post("/api/jobs/{job_id}/stop")
def stop_job(job_id: str) -> Dict[str, Any]:
    with _lock:
        job = _jobs.get(job_id)
        proc = _procs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if not proc:
        # already finished
        return {"ok": True, "status": job.status}

    job.status = "stopped"
    _write_job_meta(job)

    try:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
    except Exception as e:
        job.error = str(e)
        job.status = "error"

    _write_job_meta(job)
    return {"ok": True, "status": job.status}


@app.get("/api/read_report")
def read_report(out_dir: str = "results") -> Dict[str, Any]:
    out_path = _safe_relpath(out_dir)
    report_path = out_path / "report.json"
    if not report_path.exists():
        raise HTTPException(status_code=404, detail=f"Missing report.json in {out_dir}")
    try:
        return json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read report.json: {e}")


@app.get("/api/download")
def download_file(path: str):
    """Download a file within data root (read-only).

    Example: /api/download?path=results/scores.csv

    NOTE: This endpoint is intentionally restrictive and only allows files inside DATA_ROOT.
    """
    p = _safe_relpath(path)
    if not p.exists() or not p.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(str(p))


# Serve built frontend (optional): `frontend/dist`
_frontend_dist = APP_ROOT / "frontend" / "dist"
if _frontend_dist.exists():
    app.mount("/", StaticFiles(directory=str(_frontend_dist), html=True), name="frontend")


def _run_dev_server():
    import uvicorn

    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("api_server:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    _run_dev_server()