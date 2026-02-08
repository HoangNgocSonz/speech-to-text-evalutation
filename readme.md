# STT Evaluation Tool

A comprehensive Speech-to-Text (STT) evaluation framework for comparing multiple STT providers with healthcare-specific metrics.

![Python](https://img.shields.io/badge/Python-3.11+-blue)
![React](https://img.shields.io/badge/React-18+-61dafb)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED)
![License](https://img.shields.io/badge/License-MIT-green)

## Features

### Multi-Provider Support
- **Deepgram** - Fast, accurate transcription with streaming support
- **Google Cloud STT** - Enterprise-grade speech recognition
- **AWS Transcribe** - Scalable cloud transcription

### Evaluation Metrics
| Metric | Description |
|--------|-------------|
| **WER** | Word Error Rate - standard transcription accuracy |
| **CER** | Character Error Rate - character-level accuracy |
| **Keyword F1** | Precision/Recall for domain-specific keywords |
| **Number Accuracy** | Numeric value extraction accuracy |
| **Fact Detection** | Clinical fact extraction with negation handling |
| **Latency** | Time-to-first-token and realtime factor (streaming) |

### Streaming/Realtime Evaluation
- Measure latency metrics (TTFT, RTF)
- Compare batch vs streaming accuracy
- Session-based evaluation for long audio

## Quick Start

### Using Docker (Recommended)

```bash
# Clone the repository
git clone https://github.com/HoangNgocSonz/speech-to-text-evalutation.git
cd speech-to-text-evalutation

# Create environment file
cp .env.example .env.local
# Edit .env.local with your API keys

# Build and run
docker build -t stt-eval .
docker run -d -p 8000:8000 -v $(pwd)/data:/data --env-file .env.local stt-eval

# Open browser
open http://localhost:8000
```

### Development Mode

```bash
# Backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements_web.txt
uvicorn api_server:app --reload --port 8000

# Frontend (separate terminal)
cd frontend
npm install
npm run dev
```

## Project Structure

```
├── api_server.py          # FastAPI backend
├── stt_eval/              # Core evaluation logic
│   ├── providers/         # STT provider implementations
│   ├── transcribe_folder.py  # Main evaluation runner
│   ├── wer.py             # WER/CER calculation
│   ├── keywords.py        # Keyword matching
│   ├── numbers.py         # Numeric extraction
│   └── facts.py           # Clinical fact scoring
├── frontend/              # React dashboard
├── data/
│   ├── audio/             # Audio files to evaluate
│   ├── reference/         # Ground truth transcripts
│   └── results/           # Evaluation outputs
├── Dockerfile
├── DEPLOYMENT.md          # Local deployment guide
└── DEPLOYMENT_AWS.md      # AWS EC2 deployment guide
```

## Dataset Format

Each audio file requires accompanying reference files:

```
data/
├── audio/
│   └── sample.mp3
└── reference/
    ├── sample.txt              # Ground truth transcript
    ├── sample.keywords.json    # Keywords to detect
    └── sample.facts.json       # Clinical facts (optional)
```

### Keywords JSON Format
```json
{
  "keywords": ["blood pressure", "pulse", "medication"]
}
```

### Facts JSON Format
```json
{
  "facts": [
    {"type": "symptom", "text": "headache", "negation": false},
    {"type": "measurement", "text": "blood pressure 140/90", "negation": false}
  ]
}
```

## Configuration

### Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `STT_SERVICES` | Comma-separated providers (deepgram,google_stt,aws_transcribe) | Yes |
| `DEEPGRAM_API_KEY` | Deepgram API key | If using Deepgram |
| `GOOGLE_APPLICATION_CREDENTIALS` | Path to GCP service account JSON | If using Google |
| `GCP_GCS_BUCKET` | GCS bucket for long audio (>60s) | If using Google |
| `AWS_REGION` | AWS region | If using AWS |
| `AWS_S3_BUCKET` | S3 bucket for audio upload | If using AWS |

## CLI Usage

```bash
# Basic evaluation
python -m stt_eval.transcribe_folder \
  --audio_dir data/audio \
  --out_dir data/results \
  --ref_dir data/reference \
  --ext .mp3

# With realtime/streaming mode
python -m stt_eval.transcribe_folder \
  --audio_dir data/audio \
  --out_dir data/results \
  --realtime \
  --rt_chunk_ms 100

# Force re-evaluation (skip cache)
python -m stt_eval.transcribe_folder --force
```

## Output Files

After evaluation, results are saved to:

- `results/scores.csv` - All metrics in tabular format
- `results/report.json` - Detailed JSON report with aggregations
- `results/<provider>/<stem>.txt` - Individual transcripts
- `results/wer_diffs/<provider>/<stem>.diff.txt` - Word-level diff visualization
- `results/latency/<provider>/<stem>.latency.json` - Streaming latency data

## Deployment

- **Local**: See [DEPLOYMENT.md](DEPLOYMENT.md)
- **AWS EC2**: See [DEPLOYMENT_AWS.md](DEPLOYMENT_AWS.md)

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License.

## Acknowledgments

- [JiWER](https://github.com/jitsi/jiwer) for WER calculation
- [Deepgram](https://deepgram.com), [Google Cloud](https://cloud.google.com/speech-to-text), [AWS](https://aws.amazon.com/transcribe/) for STT APIs
