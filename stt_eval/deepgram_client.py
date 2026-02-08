from __future__ import annotations

import os
import mimetypes
import requests
from typing import Any, Dict, Optional

from .config import DEEPGRAM_API_KEY, DEEPGRAM_LISTEN_URL


def _guess_content_type(path: str) -> str:
    # For .mp3, mimetypes usually returns 'audio/mpeg'
    ctype, _ = mimetypes.guess_type(path)
    return ctype or "application/octet-stream"


def deepgram_transcribe_file_raw(
    audio_path: str,
    *,
    language: Optional[str] = None,
    model: str = "nova-3",
    smart_format: bool = True,
    punctuate: bool = True,
    diarize: bool = False,
    numerals: bool = True,
    timeout_sec: int = 120,
) -> Dict[str, Any]:
    """
    Call Deepgram (pre-recorded) once and return raw JSON response.
    """
    api_key = os.getenv("DEEPGRAM_API_KEY", DEEPGRAM_API_KEY)
    if not api_key or api_key == "xxxx":
        raise RuntimeError(
            "DEEPGRAM_API_KEY is not set. Put your key in stt_eval/config.py "
            "or export DEEPGRAM_API_KEY in your shell."
        )

    params: Dict[str, Any] = {
        "model": model,
        "smart_format": str(smart_format).lower(),
        "punctuate": str(punctuate).lower(),
        "diarize": str(diarize).lower(),
        "numerals": str(numerals).lower(),
    }
    if language:
        params["language"] = language

    headers = {
        "Authorization": f"Token {api_key}",
        "Content-Type": _guess_content_type(audio_path),
    }

    with open(audio_path, "rb") as f:
        resp = requests.post(
            DEEPGRAM_LISTEN_URL,
            params=params,
            headers=headers,
            data=f.read(),
            timeout=timeout_sec,
        )

    if resp.status_code >= 400:
        raise RuntimeError(f"Deepgram error {resp.status_code}: {resp.text}")

    return resp.json()


def extract_transcript_from_deepgram(raw: Dict[str, Any]) -> str:
    """
    Extract the top transcript string from Deepgram's JSON.
    Returns empty string if not found or silent audio.
    """
    try:
        t = raw["results"]["channels"][0]["alternatives"][0]["transcript"] or ""
        return t.strip()
    except Exception:
        return ""
