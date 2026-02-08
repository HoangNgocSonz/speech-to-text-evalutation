from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict


@dataclass
class STTResult:
    service: str
    audio_path: str
    text: str
    raw: Dict[str, Any]


class STTProvider:
    name: str  # e.g. "deepgram", "aws_transcribe"

    def transcribe_file(self, audio_path: str) -> STTResult:
        raise NotImplementedError

    def transcribe_realtime(
        self,
        audio_path: str,
        *,
        chunk_ms: int = 100,
        session_sec: int = 240,
        sample_rate_hz: int = 16000,
        language_code: str | None = None,
    ) -> STTResult:
        """Realtime streaming transcription.

        Implementations should:
        - stream audio in small chunks paced approximately in real time
        - populate result.raw["latency_report"] with TTFT/TTFinal metrics

        The default implementation raises NotImplementedError.
        """
        raise NotImplementedError
