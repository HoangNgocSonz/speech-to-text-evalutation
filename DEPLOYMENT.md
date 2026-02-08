# STT Evaluation - Local Deployment Guide

This guide explains how to deploy the STT Evaluation tool on your local machine using Docker.

## Prerequisites

- **Docker** (Docker Desktop on Mac/Windows, or Docker Engine on Linux)
- **Git** (to clone the repository)
- **Python 3.11+** (only for development mode without Docker)
- **Node.js 20+** (only for frontend development)
- API credentials for at least one STT provider:
  - **Deepgram**: API key from [console.deepgram.com](https://console.deepgram.com)
  - **Google STT**: Service account JSON with Speech-to-Text API enabled
  - **AWS Transcribe**: AWS credentials with Transcribe and S3 permissions

## Quick Start

### 1. Clone the Repository

```bash
git clone <repository-url>
cd stt-evaluation_9
```

### 2. Create Environment File

Create a `.env.local` file in the project root:

```bash
# Data root (use /data for Docker compatibility)
DATA_ROOT=/data

# STT providers to enable (comma-separated)
# Options: deepgram, google_stt, aws_transcribe
# IMPORTANT: Use google_stt (not "google")
STT_SERVICES=deepgram,google_stt

# Deepgram - Get key from https://console.deepgram.com/project/xxx/keys
DEEPGRAM_API_KEY=your_deepgram_api_key_here

# Google STT (path inside container, not local path)
GOOGLE_APPLICATION_CREDENTIALS=/data/secrets/gcp.json

# Google Cloud Storage bucket (REQUIRED for audio files > 60 seconds)
# Without this, Google STT will fail for long audio files
GCP_GCS_BUCKET=your-gcs-bucket-name
GCP_GCS_PREFIX=""

# AWS Transcribe (uncomment if using)
# AWS_REGION=ap-southeast-2
# AWS_S3_BUCKET=your-s3-bucket-name
# AWS_S3_PREFIX=stt-eval/audio/
# AWS_LANGUAGE_CODE=en-US
```

### 3. Set Up Google Credentials (if using Google STT)

**Step 3a: Create a Service Account in Google Cloud Console**

1. Go to [Google Cloud Console](https://console.cloud.google.com)
2. Create a new project or select existing one
3. Enable **Cloud Speech-to-Text API**:
   - Navigate to "APIs & Services" → "Enable APIs and Services"
   - Search for "Cloud Speech-to-Text API" and enable it
4. Enable **Cloud Storage** (for audio > 60s):
   - Search for "Cloud Storage" and enable it
   - Create a bucket (note the bucket name for `GCP_GCS_BUCKET`)
5. Create Service Account:
   - Go to "IAM & Admin" → "Service Accounts"
   - Click "Create Service Account"
   - Name: `stt-evaluation` (or any name)
   - Grant roles: `Cloud Speech Client`, `Storage Object Admin`
   - Click "Done"
6. Generate JSON key:
   - Click on the created service account
   - Go to "Keys" tab → "Add Key" → "Create new key"
   - Choose JSON format and download

**Step 3b: Copy credentials to project**

```bash
# Create secrets directory
mkdir -p secrets

# Copy your downloaded JSON file
cp ~/Downloads/your-project-xxxxxx.json secrets/gcp.json

# Secure the file (optional but recommended)
chmod 600 secrets/gcp.json
```

### 4. Build and Run with Docker

```bash
# Build the Docker image
docker build -t stt-eval:local .

# Run the container
docker run -d \
  --name stt-eval-local \
  -p 8000:8000 \
  -v "$(pwd)/data:/data" \
  -v "$(pwd)/secrets:/data/secrets:ro" \
  --env-file .env.local \
  stt-eval:local
```

### 5. Access the Application

Open your browser and navigate to:
```
http://localhost:8000
```

## Directory Structure

```
stt-evaluation_9/
├── data/
│   ├── audio/          # Audio files to evaluate (.mp3, .wav)
│   ├── reference/      # Ground truth transcripts (.txt)
│   │   ├── <stem>.txt           # Reference transcript
│   │   ├── <stem>.keywords.json # Keywords for evaluation
│   │   └── <stem>.facts.json    # Clinical facts (optional)
│   └── results/        # Evaluation outputs
│       ├── deepgram/   # Transcripts from Deepgram
│       ├── google_stt/ # Transcripts from Google STT
│       ├── aws_transcribe/ # Transcripts from AWS
│       ├── scores.csv  # Evaluation metrics
│       └── report.json # Detailed report
├── secrets/
│   └── gcp.json        # Google service account (not in git)
├── frontend/           # React frontend source
├── stt_eval/           # Python backend source
├── Dockerfile
├── .env.local          # Local environment config (not in git)
└── README.md
```

## Common Commands

### View Container Logs

```bash
docker logs -f stt-eval-local
```

### Stop the Container

```bash
docker stop stt-eval-local
```

### Restart the Container

```bash
docker restart stt-eval-local
```

### Remove and Rebuild

```bash
docker rm -f stt-eval-local
docker build -t stt-eval:local .
docker run -d --name stt-eval-local -p 8000:8000 \
  -v "$(pwd)/data:/data" \
  -v "$(pwd)/secrets:/data/secrets:ro" \
  --env-file .env.local \
  stt-eval:local
```

## Development Mode (without Docker)

For development, you can run the frontend and backend separately:

### Backend

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt -r requirements_web.txt

# Set environment variables
export DATA_ROOT=./data
export STT_SERVICES=deepgram,google_stt
export DEEPGRAM_API_KEY=your_key_here
export GOOGLE_APPLICATION_CREDENTIALS=./secrets/gcp.json

# Run the API server
uvicorn api_server:app --reload --port 8000
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

The frontend dev server runs on `http://localhost:5173` and proxies API requests to the backend.

## Adding Test Audio Files

The `<stem>` is the filename without extension. For example, if your audio is `patient-consultation.mp3`, the stem is `patient-consultation`.

### Required Files

1. **Audio file**: Place in `data/audio/<stem>.mp3` (or `.wav`)

2. **Reference transcript**: Create `data/reference/<stem>.txt`
   ```
   Hello Mrs. Smith. How are you feeling today?
   I have a headache and my blood pressure feels high.
   Let me check your blood pressure. It's 140 over 90.
   ```

3. **Keywords file**: Create `data/reference/<stem>.keywords.json`
   ```json
   {
     "keywords": [
       "blood pressure",
       "headache",
       "140 over 90",
       "Mrs. Smith"
     ]
   }
   ```

### Optional Files

4. **Facts file** (for Healthcare mode): Create `data/reference/<stem>.facts.json`
   ```json
   {
     "facts": [
       {
         "type": "symptom",
         "text": "headache",
         "negation": false
       },
       {
         "type": "measurement",
         "text": "blood pressure 140 over 90",
         "negation": false
       }
     ]
   }
   ```

> **Tip**: You can generate a facts template automatically in the UI using the "Generate from transcript" button when adding new audio.

## Troubleshooting

### Container Won't Start

Check the logs:
```bash
docker logs stt-eval-local
```

### API Not Responding

Verify the container is running:
```bash
docker ps
```

Test the health endpoint:
```bash
curl http://localhost:8000/api/health
```

### Google STT Permission Errors

1. Ensure `secrets/gcp.json` exists and has correct permissions
2. Verify the service account has "Cloud Speech-to-Text API User" role
3. Check that GCS bucket exists and service account has write access

### Port Already in Use

Use a different port:
```bash
docker run -d --name stt-eval-local -p 9000:8000 ...
```

Then access at `http://localhost:9000`

## Environment Variables Reference

| Variable | Description | Required |
|----------|-------------|----------|
| `DATA_ROOT` | Root directory for data files | Yes |
| `STT_SERVICES` | Comma-separated list of providers | Yes |
| `DEEPGRAM_API_KEY` | Deepgram API key | If using Deepgram |
| `GOOGLE_APPLICATION_CREDENTIALS` | Path to GCP service account JSON | If using Google |
| `GCP_GCS_BUCKET` | GCS bucket for long audio files | If audio > 60s |
| `AWS_REGION` | AWS region for Transcribe | If using AWS |
| `AWS_S3_BUCKET` | S3 bucket for audio upload | If using AWS |
| `AWS_S3_PREFIX` | S3 key prefix | If using AWS |
