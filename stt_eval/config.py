"""Runtime configuration.

This repo is deployed to AWS and exposed on the public Internet, so **do not**
hardcode secrets here.

All credentials/keys should come from environment variables (or IAM Role on AWS).
"""

from __future__ import annotations

import os


def _split_csv(s: str) -> list[str]:
    return [x.strip() for x in (s or "").split(",") if x.strip()]


# -------------------------
# Which STT services to run
# -------------------------
# Comma-separated: e.g. "aws_transcribe" or "deepgram,aws_transcribe"
# Default is AWS-only for easiest cloud deployment (no external API keys).
STT_SERVICES = _split_csv(os.getenv("STT_SERVICES", "aws_transcribe"))


# -------------
# Deepgram
# -------------
DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY", "")
DEEPGRAM_LISTEN_URL = os.getenv("DEEPGRAM_LISTEN_URL", "https://api.deepgram.com/v1/listen")
DEEPGRAM_MODEL = os.getenv("DEEPGRAM_MODEL", "nova-3")
DEEPGRAM_LANGUAGE = os.getenv("DEEPGRAM_LANGUAGE") or None  # e.g. "en", "vi", or None


# -------------
# AWS Transcribe (Batch)
# -------------
# Credentials:
# - On AWS: use IAM Role (recommended) => do NOT set access key/secret.
# - Local: you can still export AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY.
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID", "")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY", "")

AWS_REGION = os.getenv("AWS_REGION", "ap-southeast-2")

# You MUST provide a bucket for uploading audio
AWS_S3_BUCKET = os.getenv("AWS_S3_BUCKET", "")
AWS_S3_PREFIX = os.getenv("AWS_S3_PREFIX", "stt-eval/audio/")

# Language: choose one of two modes:
AWS_LANGUAGE_CODE = os.getenv("AWS_LANGUAGE_CODE", "en-US")
AWS_IDENTIFY_LANGUAGE = os.getenv("AWS_IDENTIFY_LANGUAGE", "false").lower() == "true"

# Polling configuration
AWS_POLL_INTERVAL_SEC = int(os.getenv("AWS_POLL_INTERVAL_SEC", "2"))
AWS_POLL_TIMEOUT_SEC = int(os.getenv("AWS_POLL_TIMEOUT_SEC", str(10 * 60)))


# -------------------------
# Google Cloud Speech-to-Text
# -------------------------
# If you enable google_stt, provide GOOGLE_APPLICATION_CREDENTIALS or ship a creds file.
GCP_CREDENTIALS_FILE = os.getenv("GCP_CREDENTIALS_FILE", "")
GCP_LANGUAGE_CODE = os.getenv("GCP_LANGUAGE_CODE", "en-US")
GCP_MODEL = os.getenv("GCP_MODEL", "latest_long")
GCP_TIMEOUT_SEC = int(os.getenv("GCP_TIMEOUT_SEC", str(20 * 60)))
GCP_GCS_BUCKET = os.getenv("GCP_GCS_BUCKET", "")
GCP_GCS_PREFIX = os.getenv("GCP_GCS_PREFIX", "")
