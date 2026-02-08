from __future__ import annotations

import math
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Generator, Iterable, Optional, Tuple


@dataclass
class SessionSpec:
    idx: int
    start_sec: float
    duration_sec: float


def audio_duration_sec(path: str) -> Optional[float]:
    """Best-effort duration. Uses mutagen (already a dependency in this repo)."""
    try:
        from mutagen import File as MutagenFile

        af = MutagenFile(path)
        if af is None or not hasattr(af, "info") or not hasattr(af.info, "length"):
            return None
        return float(af.info.length)
    except Exception:
        return None


def iter_sessions(total_sec: float, session_sec: int) -> Iterable[SessionSpec]:
    if total_sec <= 0:
        return []
    n = int(math.ceil(total_sec / float(session_sec)))
    out = []
    for i in range(n):
        start = i * session_sec
        dur = min(session_sec, max(0.0, total_sec - start))
        if dur <= 0:
            break
        out.append(SessionSpec(idx=i, start_sec=float(start), duration_sec=float(dur)))
    return out


def _ffmpeg_pcm_process(
    audio_path: str,
    *,
    start_sec: float,
    duration_sec: float,
    sample_rate_hz: int,
) -> subprocess.Popen:
    """Spawn ffmpeg to output mono 16-bit PCM (s16le) to stdout."""
    # Requires ffmpeg binary available on PATH.
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        str(start_sec),
        "-t",
        str(duration_sec),
        "-i",
        str(audio_path),
        "-ac",
        "1",
        "-ar",
        str(sample_rate_hz),
        "-f",
        "s16le",
        "pipe:1",
    ]
    try:
        return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError as e:
        raise RuntimeError(
            "ffmpeg not found. Install ffmpeg and ensure it is on PATH (macOS: brew install ffmpeg)."
        ) from e


def stream_pcm_realtime(
    audio_path: str,
    *,
    session: SessionSpec,
    chunk_ms: int,
    sample_rate_hz: int,
) -> Generator[bytes, None, None]:
    """Yield PCM chunks (s16le mono) for a session.

    This generator also paces output approximately in realtime: it sleeps between yields.
    """
    if chunk_ms <= 0:
        raise ValueError("chunk_ms must be > 0")
    bytes_per_sample = 2  # s16le
    samples_per_chunk = int(sample_rate_hz * (chunk_ms / 1000.0))
    bytes_per_chunk = samples_per_chunk * bytes_per_sample

    proc = _ffmpeg_pcm_process(
        audio_path,
        start_sec=session.start_sec,
        duration_sec=session.duration_sec,
        sample_rate_hz=sample_rate_hz,
    )

    assert proc.stdout is not None
    t_next = time.perf_counter()
    try:
        while True:
            b = proc.stdout.read(bytes_per_chunk)
            if not b:
                break
            # pace ~ realtime
            now = time.perf_counter()
            if now < t_next:
                time.sleep(t_next - now)
            yield b
            t_next += chunk_ms / 1000.0
    finally:
        try:
            proc.stdout and proc.stdout.close()
        except Exception:
            pass
        try:
            proc.terminate()
        except Exception:
            pass
        # Drain stderr to avoid zombies
        try:
            proc.communicate(timeout=2)
        except Exception:
            pass
