from __future__ import annotations

import os
import re
import time
import uuid
import json
import asyncio
from pathlib import Path
from typing import Any, Dict, Optional

import boto3
import requests

from ..config import (
    AWS_ACCESS_KEY_ID,
    AWS_SECRET_ACCESS_KEY,
    AWS_REGION,
    AWS_S3_BUCKET,
    AWS_S3_PREFIX,
    AWS_LANGUAGE_CODE,
    AWS_IDENTIFY_LANGUAGE,
    AWS_POLL_INTERVAL_SEC,
    AWS_POLL_TIMEOUT_SEC,
)
from .base import STTProvider, STTResult
from ..realtime_audio import audio_duration_sec, iter_sessions, stream_pcm_realtime
from ..latency_utils import percentile, mean


def _media_format_from_path(audio_path: str) -> str:
    ext = Path(audio_path).suffix.lower().lstrip(".")
    # Amazon Transcribe supports: mp3, mp4, wav, flac, ogg, amr, webm, m4a ...
    # We'll just pass ext; for m4a you might need "mp4" depending on container.
    return ext or "mp3"


def _extract_transcript_from_transcribe_json(transcribe_json: Dict[str, Any]) -> str:
    # Typical:
    # {"results":{"transcripts":[{"transcript":"..."}], ...}}
    try:
        t = transcribe_json["results"]["transcripts"][0]["transcript"] or ""
        return t.strip()
    except Exception:
        return ""

def _sanitize_job_name(name: str, max_len: int = 200) -> str:
    # Transcribe job name must match: ^[0-9a-zA-Z._-]+
    safe = re.sub(r"[^0-9A-Za-z._-]+", "-", name).strip("-")
    if not safe:
        safe = f"stt-eval-{uuid.uuid4().hex[:10]}"
    return safe[:max_len]


class AwsTranscribeProvider(STTProvider):
    name = "aws_transcribe"

    def __init__(
        self,
        access_key_id: Optional[str] = None,
        secret_access_key: Optional[str] = None,
        region: str = AWS_REGION,
        bucket: str = AWS_S3_BUCKET,
        prefix: str = AWS_S3_PREFIX,
        language_code: str = AWS_LANGUAGE_CODE,
        identify_language: bool = AWS_IDENTIFY_LANGUAGE,
    ):
        # Credentials:
        # - On AWS: prefer IAM Role (do not set keys)
        # - Local: you can still export AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY
        self.access_key_id = (access_key_id or os.getenv("AWS_ACCESS_KEY_ID") or AWS_ACCESS_KEY_ID or "").strip()
        self.secret_access_key = (secret_access_key or os.getenv("AWS_SECRET_ACCESS_KEY") or AWS_SECRET_ACCESS_KEY or "").strip()
        self.region = region
        self.bucket = bucket
        self.prefix = prefix
        self.language_code = language_code
        self.identify_language = identify_language

        if not self.bucket:
            raise RuntimeError("AWS_S3_BUCKET not set (must be a real bucket).")

        # Build clients. If explicit keys were provided, use them; otherwise rely on
        # boto3's default credential chain (env, shared credentials, IAM role, etc.).
        session_kwargs: Dict[str, Any] = {"region_name": self.region}
        if self.access_key_id and self.secret_access_key:
            session_kwargs["aws_access_key_id"] = self.access_key_id
            session_kwargs["aws_secret_access_key"] = self.secret_access_key
            # Support temporary credentials if present.
            token = os.getenv("AWS_SESSION_TOKEN") or os.getenv("AWS_SECURITY_TOKEN")
            if token:
                session_kwargs["aws_session_token"] = token

        session = boto3.Session(**session_kwargs)
        self.s3 = session.client("s3")
        self.transcribe = session.client("transcribe")

    def _upload_to_s3(self, audio_path: str) -> str:
        p = Path(audio_path)
        key = f"{self.prefix}{p.stem}-{uuid.uuid4().hex}{p.suffix}"
        self.s3.upload_file(str(p), self.bucket, key)
        return key

    def _start_job(self, job_name: str, media_uri: str, media_format: str) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {
            "TranscriptionJobName": job_name,
            "Media": {"MediaFileUri": media_uri},
            "MediaFormat": media_format,
        }

        # Language selection mode:
        if self.identify_language:
            kwargs["IdentifyLanguage"] = True
        else:
            kwargs["LanguageCode"] = self.language_code

        self.transcribe.start_transcription_job(**kwargs)
        return kwargs

    def _wait_job(self, job_name: str) -> Dict[str, Any]:
        t0 = time.time()
        while True:
            resp = self.transcribe.get_transcription_job(TranscriptionJobName=job_name)
            job = resp["TranscriptionJob"]
            status = job["TranscriptionJobStatus"]

            if status in ("COMPLETED", "FAILED"):
                return resp

            if time.time() - t0 > AWS_POLL_TIMEOUT_SEC:
                raise RuntimeError(f"AWS Transcribe timeout after {AWS_POLL_TIMEOUT_SEC}s for job {job_name}")

            time.sleep(AWS_POLL_INTERVAL_SEC)

    def transcribe_file(self, audio_path: str) -> STTResult:
        # 1) upload to S3
        s3_key = self._upload_to_s3(audio_path)
        media_uri = f"s3://{self.bucket}/{s3_key}"
        media_format = _media_format_from_path(audio_path)

        # 2) start job
        job_name_raw = f"stt-eval-{Path(audio_path).stem}-{uuid.uuid4().hex[:10]}"
        job_name = _sanitize_job_name(job_name_raw)

        start_kwargs = self._start_job(job_name, media_uri, media_format)

        # 3) poll until completed
        job_resp = self._wait_job(job_name)
        job = job_resp["TranscriptionJob"]

        if job["TranscriptionJobStatus"] == "FAILED":
            reason = job.get("FailureReason", "Unknown")
            raw = {"start_kwargs": start_kwargs, "job_resp": job_resp, "s3_uri": media_uri, "s3_key": s3_key}
            raise RuntimeError(f"AWS Transcribe FAILED: {reason}. Raw={raw}")

        # 4) fetch transcript JSON from provided URL
        transcript_url = job["Transcript"]["TranscriptFileUri"]
        r = requests.get(transcript_url, timeout=60)
        r.raise_for_status()
        transcript_json = r.json()

        text = _extract_transcript_from_transcribe_json(transcript_json)

        raw: Dict[str, Any] = {
            "start_kwargs": start_kwargs,
            "job_resp": job_resp,
            "transcript_url": transcript_url,
            "transcript_json": transcript_json,
            "s3_uri": media_uri,
            "s3_key": s3_key,
        }

        return STTResult(service=self.name, audio_path=audio_path, text=text, raw=raw)


    def transcribe_realtime(
        self,
        audio_path: str,
        *,
        chunk_ms: int = 100,
        session_sec: int = 240,
        sample_rate_hz: int = 16000,
        language_code: str | None = None,
    ) -> STTResult:
        """Realtime streaming transcription using Amazon Transcribe Streaming.

        Notes:
        - Requires the 'amazon-transcribe' Python package.
        - Audio is decoded to PCM s16le mono via ffmpeg (see stt_eval/realtime_audio.py).
        - Returned text is built from FINAL (non-partial) results only.
        """

        total_sec = audio_duration_sec(audio_path)
        if total_sec is None:
            raise RuntimeError(
                "Cannot detect audio duration (needed for realtime sessioning). Install 'mutagen'."
            )
        sessions = list(iter_sessions(total_sec, int(session_sec)))
        if not sessions:
            raise RuntimeError("Audio appears to be empty; cannot stream.")

        lang = language_code or self.language_code or AWS_LANGUAGE_CODE

        # amazon-transcribe uses standard boto3 credential resolution. If you provided
        # explicit keys to this provider, expose them to the environment; otherwise
        # (IAM role / shared creds) requires no action here.
        if self.access_key_id and self.secret_access_key:
            os.environ.setdefault("AWS_ACCESS_KEY_ID", self.access_key_id)
            os.environ.setdefault("AWS_SECRET_ACCESS_KEY", self.secret_access_key)
        if self.region:
            os.environ.setdefault("AWS_DEFAULT_REGION", self.region)

        try:
            from amazon_transcribe.client import TranscribeStreamingClient  # type: ignore
            from amazon_transcribe.handlers import TranscriptResultStreamHandler  # type: ignore
            from amazon_transcribe.model import TranscriptEvent  # type: ignore
        except Exception as e:
            raise RuntimeError(
                "Missing dependency 'amazon-transcribe'. Install it: pip install amazon-transcribe"
            ) from e

        async def _run():
            ttft_vals = []
            ttfinal_vals = []
            rtf_vals = []
            final_parts_all = []
            session_metrics = []

            for sess in sessions:
                client = TranscribeStreamingClient(region=self.region)
                stream = await client.start_stream_transcription(
                    language_code=lang,
                    media_sample_rate_hz=int(sample_rate_hz),
                    media_encoding="pcm",
                )

                t0 = time.perf_counter()
                ttft_ms = None
                ttfinal_ms = None
                final_parts = []

                class _Handler(TranscriptResultStreamHandler):
                    async def handle_transcript_event(self, transcript_event: TranscriptEvent):
                        nonlocal ttft_ms, ttfinal_ms, final_parts
                        results = transcript_event.transcript.results
                        for r in results:
                            if not r.alternatives:
                                continue
                            txt = (r.alternatives[0].transcript or "").strip()
                            if txt and ttft_ms is None:
                                ttft_ms = (time.perf_counter() - t0) * 1000.0
                            # Amazon Transcribe uses is_partial
                            if (not r.is_partial) and txt:
                                final_parts.append(txt)
                                ttfinal_ms = (time.perf_counter() - t0) * 1000.0

                handler = _Handler(stream.output_stream)

                async def _send_audio():
                    for chunk in stream_pcm_realtime(
                        audio_path,
                        session=sess,
                        chunk_ms=int(chunk_ms),
                        sample_rate_hz=int(sample_rate_hz),
                    ):
                        await stream.input_stream.send_audio_event(audio_chunk=chunk)
                    await stream.input_stream.end_stream()

                await asyncio.gather(_send_audio(), handler.handle_events())

                session_text = " ".join([t for t in final_parts if t]).strip()
                if session_text:
                    final_parts_all.append(session_text)

                rtf = None
                if ttfinal_ms is not None and sess.duration_sec > 0:
                    rtf = (ttfinal_ms / 1000.0) / float(sess.duration_sec)

                session_metrics.append(
                    {
                        "idx": sess.idx,
                        "start_sec": sess.start_sec,
                        "audio_sec": sess.duration_sec,
                        "ttft_ms": ttft_ms,
                        "ttfinal_ms": ttfinal_ms,
                        "rtf": rtf,
                    }
                )

                if ttft_ms is not None:
                    ttft_vals.append(ttft_ms)
                if ttfinal_ms is not None:
                    ttfinal_vals.append(ttfinal_ms)
                if rtf is not None:
                    rtf_vals.append(rtf)

            full_text = " ".join([t for t in final_parts_all if t]).strip()

            latency_report = {
                "mode": "streaming_realtime",
                "config": {
                    "chunk_ms": int(chunk_ms),
                    "session_sec": int(session_sec),
                    "sample_rate_hz": int(sample_rate_hz),
                    "language_code": lang,
                },
                "audio": {"duration_sec": float(total_sec)},
                "sessions": session_metrics,
                "summary": {
                    "ttft_p50_ms": percentile(ttft_vals, 50),
                    "ttft_p90_ms": percentile(ttft_vals, 90),
                    "ttfinal_p50_ms": percentile(ttfinal_vals, 50),
                    "ttfinal_p90_ms": percentile(ttfinal_vals, 90),
                    "rtf_mean": mean(rtf_vals),
                    "n_sessions": len(session_metrics),
                    "n_sessions_ok": len(ttfinal_vals),
                },
                "completed": True,
            }
            return {"text": full_text, "latency_report": latency_report}

        res = asyncio.run(_run())

        raw = {
            "provider": "aws_transcribe_streaming",
            "latency_report": res["latency_report"],
        }
        return STTResult(service=self.name, audio_path=audio_path, text=res["text"], raw=raw)
