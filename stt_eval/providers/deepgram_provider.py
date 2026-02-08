from __future__ import annotations

import os
import mimetypes
import requests
import json
import asyncio
import time
from urllib.parse import urlencode
from typing import Any, Dict, Optional
import threading

try:
    import websockets  # type: ignore
except Exception:
    websockets = None

from ..config import (
    DEEPGRAM_API_KEY,
    DEEPGRAM_LISTEN_URL,
    DEEPGRAM_MODEL,
    DEEPGRAM_LANGUAGE,
)
from .base import STTProvider, STTResult
from ..realtime_audio import audio_duration_sec, iter_sessions, stream_pcm_realtime
from ..latency_utils import percentile, mean


def _guess_content_type(path: str) -> str:
    ctype, _ = mimetypes.guess_type(path)
    return ctype or "application/octet-stream"


def _extract_transcript(raw: Dict[str, Any]) -> str:
    try:
        t = raw["results"]["channels"][0]["alternatives"][0]["transcript"] or ""
        return t.strip()
    except Exception:
        return ""


class DeepgramProvider(STTProvider):
    name = "deepgram"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = DEEPGRAM_MODEL,
        language: Optional[str] = DEEPGRAM_LANGUAGE,
    ):
        self.api_key = api_key or os.getenv("DEEPGRAM_API_KEY", DEEPGRAM_API_KEY)
        self.model = model
        self.language = language

    def transcribe_file(self, audio_path: str) -> STTResult:
        if not self.api_key or self.api_key == "xxxx":
            raise RuntimeError("Deepgram API key missing. Set DEEPGRAM_API_KEY.")

        params: Dict[str, Any] = {
            "model": self.model,
            "smart_format": "true",
            "punctuate": "true",
            "numerals": "true",
        }
        if self.language:
            params["language"] = self.language

        headers = {
            "Authorization": f"Token {self.api_key}",
            "Content-Type": _guess_content_type(audio_path),
        }

        with open(audio_path, "rb") as f:
            resp = requests.post(
                DEEPGRAM_LISTEN_URL,
                params=params,
                headers=headers,
                data=f.read(),
                timeout=120,
            )

        if resp.status_code >= 400:
            raise RuntimeError(f"Deepgram error {resp.status_code}: {resp.text}")

        raw = resp.json()
        text = _extract_transcript(raw)

        return STTResult(service=self.name, audio_path=audio_path, text=text, raw=raw)


    async def _transcribe_one_session_ws(
        self,
        *,
        audio_path: str,
        session,
        chunk_ms: int,
        sample_rate_hz: int,
    ) -> tuple[str, dict]:
        if websockets is None:
            raise RuntimeError(
                "Missing dependency 'websockets'. Install: pip install websockets>=12"
            )

        # Convert REST endpoint to websocket endpoint.
        base = DEEPGRAM_LISTEN_URL
        if base.startswith("https://"):
            base = "wss://" + base[len("https://") :]
        elif base.startswith("http://"):
            base = "ws://" + base[len("http://") :]

        params = {
            "model": self.model,
            "smart_format": "true",
            "punctuate": "true",
            "numerals": "true",
            "interim_results": "true",
            # These help Deepgram return partial/final results earlier during streaming.
            # endpointing is in ms of silence; utterance_end_ms is used for server-side end-of-speech.
            "endpointing": "300",
            "utterance_end_ms": "1000",
            "vad_events": "true",
            "encoding": "linear16",
            "sample_rate": str(int(sample_rate_hz)),
            "channels": "1",
        }
        if self.language:
            params["language"] = self.language

        url = base + "?" + urlencode(params)
        headers = [("Authorization", f"Token {self.api_key}")]

        t0 = time.perf_counter()
        ttft_ms = None
        ttfinal_ms = None
        finals: list[str] = []
        raw_messages: list[dict] = []

        # websockets API changed parameter names for passing headers across versions.
        # - Some versions accept `extra_headers`.
        # - Newer versions accept `additional_headers`.
        # - Very old versions may accept `headers`.
        # If we pass an unsupported kwarg, it may get forwarded to asyncio's
        # BaseEventLoop.create_connection() and crash (as the user saw).
        import inspect

        connect_kwargs: Dict[str, Any] = {"max_size": 32 * 1024 * 1024}
        try:
            sig = inspect.signature(websockets.connect)
            params = sig.parameters
        except Exception:
            params = {}

        if "additional_headers" in params:
            connect_kwargs["additional_headers"] = headers
        elif "extra_headers" in params:
            connect_kwargs["extra_headers"] = headers
        elif "headers" in params:
            connect_kwargs["headers"] = headers
        else:
            raise RuntimeError(
                "Your installed 'websockets' package doesn't support passing headers. "
                "Please upgrade: pip install -U websockets"
            )

        async with websockets.connect(url, **connect_kwargs) as ws:

            async def receiver():
                nonlocal ttft_ms, ttfinal_ms
                try:
                    async for msg in ws:
                        try:
                            d = json.loads(msg)
                        except Exception:
                            continue
                        raw_messages.append(d)

                        # Deepgram common payloads include:
                        # {"channel": {"alternatives": [{"transcript": "..."}]}, "is_final": true/false, ...}
                        transcript = ""
                        try:
                            transcript = (
                                d.get("channel", {})
                                .get("alternatives", [{}])[0]
                                .get("transcript", "")
                                or ""
                            ).strip()
                        except Exception:
                            transcript = ""

                        is_final = bool(d.get("is_final")) or bool(d.get("speech_final"))

                        if transcript and ttft_ms is None:
                            ttft_ms = (time.perf_counter() - t0) * 1000.0
                        if is_final and transcript:
                            finals.append(transcript)
                            ttfinal_ms = (time.perf_counter() - t0) * 1000.0
                except Exception:
                    return

            recv_task = asyncio.create_task(receiver())

            # Send audio chunks paced in realtime.
            # IMPORTANT: stream_pcm_realtime() uses blocking IO + time.sleep().
            # If we iterate it directly inside this async function, it can starve the
            # receiver task and make TTFT look like "end-of-audio" (because we don't
            # process incoming WS messages until late).
            #
            # Fix: run the blocking generator in a background thread and feed an
            # asyncio.Queue, so the event loop stays responsive.
            q: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=50)
            loop = asyncio.get_running_loop()

            def _producer():
                try:
                    for chunk in stream_pcm_realtime(
                        audio_path,
                        session=session,
                        chunk_ms=int(chunk_ms),
                        sample_rate_hz=int(sample_rate_hz),
                    ):
                        asyncio.run_coroutine_threadsafe(q.put(chunk), loop).result()
                finally:
                    asyncio.run_coroutine_threadsafe(q.put(None), loop).result()

            t = threading.Thread(target=_producer, daemon=True)
            t.start()

            while True:
                chunk = await q.get()
                if chunk is None:
                    break
                await ws.send(chunk)

            t.join(timeout=1)

            # Finalize
            try:
                await ws.send(json.dumps({"type": "Finalize"}))
            except Exception:
                pass

            # Give receiver a moment to drain finals, then close.
            await asyncio.sleep(0.5)
            try:
                await ws.close()
            except Exception:
                pass
            try:
                await asyncio.wait_for(recv_task, timeout=2)
            except Exception:
                recv_task.cancel()

        text = " ".join([t for t in finals if t]).strip()
        meta = {
            "idx": session.idx,
            "start_sec": session.start_sec,
            "audio_sec": session.duration_sec,
            "ttft_ms": ttft_ms,
            "ttfinal_ms": ttfinal_ms,
            "rtf": (ttfinal_ms / 1000.0) / max(1e-9, session.duration_sec) if ttfinal_ms is not None else None,
            "messages": raw_messages,
        }
        return text, meta


    def transcribe_realtime(
        self,
        audio_path: str,
        *,
        chunk_ms: int = 100,
        session_sec: int = 240,
        sample_rate_hz: int = 16000,
        language_code: str | None = None,
    ) -> STTResult:
        # Deepgram uses self.language; allow override via language_code for convenience.
        if language_code:
            self.language = language_code

        if not self.api_key or self.api_key == "xxxx":
            raise RuntimeError("Deepgram API key missing. Set DEEPGRAM_API_KEY.")

        total = audio_duration_sec(audio_path)
        if total is None:
            raise RuntimeError(
                "Cannot detect audio duration (needed for realtime sessioning). Install 'mutagen'."
            )
        sessions = list(iter_sessions(total, int(session_sec)))
        if not sessions:
            raise RuntimeError("Audio appears to be empty; cannot stream.")

        async def run_all():
            parts: list[str] = []
            metas: list[dict] = []
            for sess in sessions:
                t, m = await self._transcribe_one_session_ws(
                    audio_path=audio_path,
                    session=sess,
                    chunk_ms=int(chunk_ms),
                    sample_rate_hz=int(sample_rate_hz),
                )
                if t:
                    parts.append(t)
                metas.append(m)
            return " ".join([p for p in parts if p]).strip(), metas

        import time

        full_text, metas = asyncio.run(run_all())

        ttft_vals = [m.get("ttft_ms") for m in metas if m.get("ttft_ms") is not None]
        ttf_vals = [m.get("ttfinal_ms") for m in metas if m.get("ttfinal_ms") is not None]
        rtf_vals = [m.get("rtf") for m in metas if m.get("rtf") is not None]

        latency_report = {
            "mode": "streaming_realtime",
            "config": {
                "chunk_ms": int(chunk_ms),
                "session_sec": int(session_sec),
                "sample_rate_hz": int(sample_rate_hz),
                "language_code": self.language,
            },
            "audio": {"duration_sec": float(total)},
            "sessions": metas,
            "summary": {
                "ttft_p50_ms": percentile(ttft_vals, 50),
                "ttft_p90_ms": percentile(ttft_vals, 90),
                "ttfinal_p50_ms": percentile(ttf_vals, 50),
                "ttfinal_p90_ms": percentile(ttf_vals, 90),
                "rtf_mean": mean(rtf_vals),
                "n_sessions": len(metas),
                "n_sessions_ok": len(ttf_vals),
            },
            "completed": True,
        }

        raw = {
            "provider": "deepgram",
            "latency_report": latency_report,
        }

        return STTResult(service=self.name, audio_path=audio_path, text=full_text, raw=raw)

