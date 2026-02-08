from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Dict, Optional

from google.cloud import storage
from google.cloud.speech_v1p1beta1 import SpeechClient, RecognitionAudio, RecognitionConfig
from google.cloud.speech_v1p1beta1 import StreamingRecognitionConfig, StreamingRecognizeRequest
from google.cloud.speech_v1p1beta1.types import RecognitionConfig as RecognitionConfigTypes

from google.protobuf.json_format import MessageToDict

from ..config import GCP_LANGUAGE_CODE, GCP_MODEL, GCP_TIMEOUT_SEC, GCP_GCS_BUCKET, GCP_GCS_PREFIX

from .base import STTProvider, STTResult
from ..realtime_audio import audio_duration_sec, iter_sessions, stream_pcm_realtime
from ..latency_utils import percentile, mean


def _wav_sample_rate_hz(path: str) -> Optional[int]:
    # Only for WAV; MP3 handled by mutagen below.
    import wave
    try:
        with wave.open(path, "rb") as wf:
            return int(wf.getframerate())
    except Exception:
        return None


def _mp3_sample_rate_hz(path: str) -> Optional[int]:
    # Requires: mutagen
    try:
        from mutagen.mp3 import MP3
        info = MP3(path).info
        sr = int(getattr(info, "sample_rate", 0)) if info else 0
        return sr or None
    except Exception:
        return None

def _audio_duration_sec(path: str) -> Optional[float]:
    # Requires: mutagen (works for mp3/wav/flac mostly)
    try:
        from mutagen import File as MutagenFile
        af = MutagenFile(path)
        if af is None or not hasattr(af, "info") or not hasattr(af.info, "length"):
            return None
        return float(af.info.length)
    except Exception:
        return None


def _upload_to_gcs(local_path: str, bucket: str, prefix: str) -> str:
    """
    Upload local file to gs://bucket/prefix/<filename> and return the gs:// URI.
    Requires the service account to have permission to write objects to the bucket.
    """
    client = storage.Client()
    b = client.bucket(bucket)

    filename = Path(local_path).name
    obj_name = filename

    blob = b.blob(obj_name)
    blob.upload_from_filename(local_path)
    return f"gs://{bucket}/{obj_name}"


class GoogleSTTProvider(STTProvider):
    """Google Cloud Speech-to-Text provider.

    Notes:
    - Uses speech_v1p1beta1 to support MP3 encoding.
    - Authentication uses Application Default Credentials (ADC). In this repo,
      transcribe_folder.py can set GOOGLE_APPLICATION_CREDENTIALS automatically.
    """

    name = "google_stt"

    def __init__(
        self,
        language_code: str = GCP_LANGUAGE_CODE,
        model: str = GCP_MODEL,
        timeout_sec: int = GCP_TIMEOUT_SEC,
    ):
        self.language_code = language_code
        self.model = model
        self.timeout_sec = int(timeout_sec)
        self.client = SpeechClient()


    def transcribe_file(self, audio_path: str) -> STTResult:
        p = Path(audio_path)
        ext = p.suffix.lower()

        # Decide inline vs GCS URI
        duration = _audio_duration_sec(audio_path)
        use_gcs = (duration is not None and duration > 60.0)  # > ~60s should use GCS URI

        if use_gcs:
            if not GCP_GCS_BUCKET:
                raise RuntimeError(
                    "Audio > ~60s: Google STT requires a GCS URI. "
                    "Set GCP_GCS_BUCKET in stt_eval/config.py to enable auto-upload."
                )
            gcs_uri = _upload_to_gcs(audio_path, GCP_GCS_BUCKET, GCP_GCS_PREFIX)
            audio = RecognitionAudio(uri=gcs_uri)
        else:
            # Short audio: inline for convenience
            content = p.read_bytes()
            audio = RecognitionAudio(content=content)


        cfg: Dict[str, Any] = {
            "language_code": self.language_code,
            "enable_automatic_punctuation": True,
        }
        if self.model:
            cfg["model"] = self.model

        # Encoding selection
        if ext == ".wav":
            cfg["encoding"] = RecognitionConfig.AudioEncoding.LINEAR16
            sr = _wav_sample_rate_hz(audio_path)
            if sr:
                cfg["sample_rate_hertz"] = sr

        elif ext == ".flac":
            cfg["encoding"] = RecognitionConfig.AudioEncoding.FLAC

        elif ext == ".mp3":
            # MP3 support is provided via v1p1beta1.
            cfg["encoding"] = RecognitionConfig.AudioEncoding.MP3
            sr = _mp3_sample_rate_hz(audio_path)
            if not sr:
                raise RuntimeError(
                    "Cannot detect MP3 sample rate. Install 'mutagen' (pip install mutagen) "
                    "or convert MP3 to WAV/FLAC."
                )
            cfg["sample_rate_hertz"] = sr

        config = RecognitionConfig(**cfg)

        # Use long_running_recognize to handle longer audio reliably
        op = self.client.long_running_recognize(config=config, audio=audio)
        resp = op.result(timeout=self.timeout_sec)

        # Merge transcripts (best alternative from each result chunk)
        parts = []
        for r in resp.results:
            if r.alternatives:
                parts.append((r.alternatives[0].transcript or "").strip())
        text = " ".join([t for t in parts if t]).strip()

        raw = MessageToDict(resp._pb, preserving_proto_field_name=True)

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
        """Stream audio in (approx) real time and collect FINAL transcripts.

        The returned text is built by concatenating FINAL segments only.
        Latency metrics are saved under raw["latency_report"].
        """

        lang = language_code or self.language_code
        total = audio_duration_sec(audio_path) or _audio_duration_sec(audio_path)
        if total is None:
            raise RuntimeError(f"Cannot detect audio duration for {audio_path}. Install mutagen or provide supported audio.")

        sessions = list(iter_sessions(total, int(session_sec)))
        if not sessions:
            raise RuntimeError(f"Audio duration invalid for {audio_path}")

        # Shared config (we decode to LINEAR16 PCM 16kHz mono via ffmpeg)
        cfg_kwargs: Dict[str, Any] = {
            "language_code": lang,
            "sample_rate_hertz": int(sample_rate_hz),
            "encoding": RecognitionConfig.AudioEncoding.LINEAR16,
            "enable_automatic_punctuation": True,
        }
        if self.model:
            cfg_kwargs["model"] = self.model

        all_final_parts: list[str] = []
        session_metrics: list[Dict[str, Any]] = []

        for sess in sessions:
            config = RecognitionConfig(**cfg_kwargs)
            streaming_config = StreamingRecognitionConfig(
                config=config,
                interim_results=True,
            )

            def req_iter():
                # First request includes config
                yield StreamingRecognizeRequest(streaming_config=streaming_config)
                for chunk in stream_pcm_realtime(
                    audio_path,
                    session=sess,
                    chunk_ms=int(chunk_ms),
                    sample_rate_hz=int(sample_rate_hz),
                ):
                    yield StreamingRecognizeRequest(audio_content=chunk)

            t0 = time.perf_counter()
            ttft_ms: float | None = None
            ttfinal_ms: float | None = None
            final_parts: list[str] = []

            # google-cloud-speech API changed across versions:
            # - Newer versions: streaming_recognize(requests=...) where the first request carries streaming_config.
            # - Older versions: streaming_recognize(config, requests) (or config=..., requests=...), where
            #   config is passed separately and requests contain only audio_content.
            import inspect

            sig = None
            try:
                sig = inspect.signature(self.client.streaming_recognize)
            except Exception:
                sig = None

            if sig and ("config" in sig.parameters):
                def audio_only_iter():
                    for chunk in stream_pcm_realtime(
                        audio_path,
                        session=sess,
                        chunk_ms=int(chunk_ms),
                        sample_rate_hz=int(sample_rate_hz),
                    ):
                        yield StreamingRecognizeRequest(audio_content=chunk)

                responses = self.client.streaming_recognize(
                    config=streaming_config,
                    requests=audio_only_iter(),
                )
            else:
                # streaming_recognize returns an iterator of responses
                responses = self.client.streaming_recognize(requests=req_iter())
            for resp in responses:
                for r in resp.results:
                    if not r.alternatives:
                        continue
                    txt = (r.alternatives[0].transcript or "").strip()
                    if txt and ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    if r.is_final:
                        if txt:
                            final_parts.append(txt)
                        ttfinal_ms = (time.perf_counter() - t0) * 1000.0

            # Merge session final parts
            if final_parts:
                all_final_parts.extend(final_parts)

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

        ttft_vals = [m.get("ttft_ms") for m in session_metrics if m.get("ttft_ms") is not None]
        ttf_vals = [m.get("ttfinal_ms") for m in session_metrics if m.get("ttfinal_ms") is not None]
        rtf_vals = [m.get("rtf") for m in session_metrics if m.get("rtf") is not None]

        latency_report = {
            "mode": "streaming_realtime",
            "config": {
                "chunk_ms": int(chunk_ms),
                "session_sec": int(session_sec),
                "sample_rate_hz": int(sample_rate_hz),
                "language_code": lang,
            },
            "audio": {
                "duration_sec": float(total),
            },
            "sessions": session_metrics,
            "summary": {
                "ttft_p50_ms": percentile(ttft_vals, 50),
                "ttft_p90_ms": percentile(ttft_vals, 90),
                "ttfinal_p50_ms": percentile(ttf_vals, 50),
                "ttfinal_p90_ms": percentile(ttf_vals, 90),
                "rtf_mean": mean(rtf_vals),
                "n_sessions": len(session_metrics),
                "n_sessions_ok": len(ttf_vals),
            },
            "completed": True,
        }

        text = " ".join([t for t in all_final_parts if t]).strip()
        raw = {
            "provider": "google_stt",
            "latency_report": latency_report,
        }
        return STTResult(service=self.name, audio_path=audio_path, text=text, raw=raw)

