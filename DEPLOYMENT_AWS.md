# STT Evaluation - AWS EC2 Deployment Guide

This guide explains how to deploy the STT Evaluation tool on an AWS EC2 instance with persistent storage and IAM-based authentication for AWS Transcribe.

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                        AWS Cloud                            │
│  ┌─────────────────┐     ┌─────────────────┐               │
│  │   EC2 Instance  │     │   EBS Volume    │               │
│  │  (t3.small)     │────▶│   (/data)       │               │
│  │                 │     │   - audio/      │               │
│  │  Docker         │     │   - reference/  │               │
│  │  └─ stt-eval    │     │   - results/    │               │
│  └────────┬────────┘     └─────────────────┘               │
│           │                                                 │
│           ▼                                                 │
│  ┌─────────────────┐     ┌─────────────────┐               │
│  │  IAM Role       │     │   S3 Bucket     │               │
│  │  (Transcribe +  │────▶│  (audio upload) │               │
│  │   S3 access)    │     │                 │               │
│  └─────────────────┘     └─────────────────┘               │
└─────────────────────────────────────────────────────────────┘
```

## Prerequisites

- AWS Account with permissions to create EC2, EBS, S3, and IAM resources
- SSH key pair for EC2 access
- (Optional) Deepgram API key
- (Optional) Google Cloud service account JSON

---

## Step 1: Create EC2 Instance

### 1.1 Launch Instance

1. Go to **EC2 Console** → **Launch Instance**
2. Configure:
   - **Name**: `stt-evaluation`
   - **AMI**: Ubuntu Server 22.04 LTS (64-bit x86)
   - **Instance type**: `t3.small` (2 vCPU, 2GB RAM) or larger
   - **Key pair**: Select or create a new key pair
   - **Network settings**: 
     - Allow SSH (port 22) from your IP
     - Allow HTTP (port 80) from anywhere (0.0.0.0/0)
   - **Storage**: 8 GB root volume (default)

3. Click **Launch Instance**

### 1.2 Note Instance Details

After launch, note:
- **Public IP**: e.g., `13.211.190.41`
- **Instance ID**: e.g., `i-0477f9bf708ce1cde`

---

## Step 2: Create and Attach EBS Volume

### 2.1 Create EBS Volume

1. Go to **EC2 Console** → **Volumes** → **Create Volume**
2. Configure:
   - **Size**: 25 GB (or more based on your audio data)
   - **Volume type**: gp3
   - **Availability Zone**: Same as your EC2 instance!
3. Click **Create Volume**

### 2.2 Attach Volume to Instance

1. Select the new volume → **Actions** → **Attach Volume**
2. Select your instance
3. Device name: `/dev/sdf` (will appear as `/dev/nvme1n1` in Ubuntu)
4. Click **Attach**

### 2.3 Format and Mount Volume

SSH into your instance:

```bash
ssh -i ~/path/to/your-key.pem ubuntu@<PUBLIC_IP>
```

Format the volume (only first time!):

```bash
# Check device name
lsblk

# Format with ext4 (WARNING: destroys all data)
sudo mkfs.ext4 /dev/nvme1n1

# Create mount point
sudo mkdir -p /data

# Mount
sudo mount /dev/nvme1n1 /data

# Verify
df -h | grep /data
```

### 2.4 Auto-mount on Reboot

```bash
# Get UUID
sudo blkid /dev/nvme1n1

# Add to fstab (replace UUID with your value)
echo "UUID=<your-uuid> /data ext4 defaults,nofail 0 2" | sudo tee -a /etc/fstab

# Test
sudo umount /data
sudo mount -a
df -h | grep /data
```

### 2.5 Create Data Directories

```bash
sudo mkdir -p /data/audio /data/reference /data/results/jobs /data/secrets
sudo chown -R ubuntu:ubuntu /data
```

---

## Step 3: Create IAM Role for EC2

### 3.1 Create IAM Policy

1. Go to **IAM Console** → **Policies** → **Create Policy**
2. Use JSON editor:

```json
{
    "Version": "2012-10-17",
    "Statement": [
        {
            "Effect": "Allow",
            "Action": [
                "transcribe:StartTranscriptionJob",
                "transcribe:GetTranscriptionJob",
                "transcribe:DeleteTranscriptionJob",
                "transcribe:ListTranscriptionJobs",
                "transcribe:StartStreamTranscription"
            ],
            "Resource": "*"
        },
        {
            "Effect": "Allow",
            "Action": [
                "s3:PutObject",
                "s3:GetObject",
                "s3:DeleteObject",
                "s3:ListBucket"
            ],
            "Resource": [
                "arn:aws:s3:::YOUR-BUCKET-NAME",
                "arn:aws:s3:::YOUR-BUCKET-NAME/*"
            ]
        }
    ]
}
```

3. Name: `stt-eval-transcribe-policy`

### 3.2 Create IAM Role

1. Go to **IAM Console** → **Roles** → **Create Role**
2. **Trusted entity**: AWS Service → EC2
3. **Permissions**: Attach `stt-eval-transcribe-policy`
4. **Name**: `stt-eval-ec2-role`

### 3.3 Attach Role to EC2

1. Go to **EC2 Console** → Select your instance
2. **Actions** → **Security** → **Modify IAM Role**
3. Select `stt-eval-ec2-role`
4. Click **Update IAM Role**

---

## Step 4: Create S3 Bucket

1. Go to **S3 Console** → **Create Bucket**
2. Configure:
   - **Name**: `stt-evaluation-bucket-1` (must be globally unique)
   - **Region**: Same as your EC2 instance
   - **Block public access**: Keep all blocked (default)
3. Click **Create Bucket**

---

## Step 5: Install Docker on EC2

SSH into your instance and run:

```bash
# Update packages
sudo apt-get update

# Install Docker
sudo apt-get install -y docker.io unzip

# Add ubuntu user to docker group
sudo usermod -aG docker ubuntu

# Apply group changes (or logout/login)
newgrp docker

# Verify
docker --version
docker ps
```

---

## Step 6: Upload Code to EC2

From your local machine:

```bash
# Create a zip of your project (excluding unnecessary files)
cd /path/to/stt-evaluation_9
zip -r stt-evaluation.zip . -x "*.git*" -x "node_modules/*" -x "__pycache__/*" -x ".venv/*" -x "data/results/*" -x "data/audio/*"

# Upload to EC2
scp -i ~/path/to/your-key.pem \
  stt-evaluation.zip \
  ubuntu@<PUBLIC_IP>:/home/ubuntu/

# SSH into EC2
ssh -i ~/path/to/your-key.pem ubuntu@<PUBLIC_IP>

# Unzip
cd /home/ubuntu
unzip -q stt-evaluation.zip -d stt-eval-app
cd stt-eval-app
```

---

## Step 7: Set Up Google STT (Optional)

If using Google STT, copy your service account JSON:

From your local machine:

```bash
scp -i ~/path/to/your-key.pem \
  /path/to/gcp-service-account.json \
  ubuntu@<PUBLIC_IP>:/data/secrets/gcp.json
```

On EC2:

```bash
chmod 600 /data/secrets/gcp.json
```

---

## Step 8: Build and Run Docker

### 8.1 Build Docker Image

```bash
cd ~/stt-eval-app
docker build -t stt-eval:latest .
```

### 8.2 Run Container

Run with all three STT services:

```bash
docker run -d \
  --name stt-eval \
  --restart unless-stopped \
  -p 80:8000 \
  -v /data:/data \
  -v /data/secrets:/data/secrets:ro \
  -e DATA_ROOT=/data \
  -e STT_SERVICES=deepgram,google_stt,aws_transcribe \
  -e DEEPGRAM_API_KEY=your_deepgram_api_key \
  -e GOOGLE_APPLICATION_CREDENTIALS=/data/secrets/gcp.json \
  -e GCP_GCS_BUCKET=your-gcs-bucket-name \
  -e AWS_REGION=ap-southeast-2 \
  -e AWS_S3_BUCKET=stt-evaluation-bucket-1 \
  -e AWS_S3_PREFIX=stt-eval/audio/ \
  -e AWS_LANGUAGE_CODE=en-US \
  stt-eval:latest
```

> **Note**: AWS credentials are automatically obtained from the IAM role attached to EC2. No need to set `AWS_ACCESS_KEY_ID` or `AWS_SECRET_ACCESS_KEY`.

### 8.3 Verify

```bash
# Check container is running
docker ps

# Check logs
docker logs -f stt-eval

# Test health endpoint
curl http://localhost/api/health
```

---

## Step 9: Access the Application

Open your browser and navigate to:

```
http://<PUBLIC_IP>/
```

Example: `http://13.211.190.41/`

---

## Step 10: Upload Test Data (Optional)

From your local machine, upload audio and reference files:

### Option A: Using scp (for small datasets)

```bash
# Upload audio files
scp -i ~/path/to/your-key.pem \
  data/audio/*.mp3 \
  ubuntu@<PUBLIC_IP>:/data/audio/

# Upload reference files
scp -i ~/path/to/your-key.pem \
  data/reference/*.txt \
  data/reference/*.json \
  ubuntu@<PUBLIC_IP>:/data/reference/
```

### Option B: Using rsync (recommended for large datasets)

```bash
# Sync all data folders (audio, reference, results)
rsync -avz --progress -e "ssh -i ~/path/to/your-key.pem" \
  data/audio/ ubuntu@<PUBLIC_IP>:/data/audio/

rsync -avz --progress -e "ssh -i ~/path/to/your-key.pem" \
  data/reference/ ubuntu@<PUBLIC_IP>:/data/reference/

# Optional: sync existing results (if you have cached transcripts)
rsync -avz --progress -e "ssh -i ~/path/to/your-key.pem" \
  data/results/ ubuntu@<PUBLIC_IP>:/data/results/
```

> **Tip**: Syncing existing results avoids re-running STT on files you've already processed locally.

---

## Common Operations

### View Logs

```bash
docker logs -f stt-eval
```

### Restart Container

```bash
docker restart stt-eval
```

### Update Application

```bash
# Upload new code
scp -i ~/key.pem stt-evaluation.zip ubuntu@<IP>:/home/ubuntu/

# On EC2
cd ~/stt-eval-app
unzip -o ../stt-evaluation.zip

# Rebuild and restart
docker rm -f stt-eval
docker build -t stt-eval:latest .
docker run -d --name stt-eval ... # (same run command as above)
```

### Check Disk Usage

```bash
df -h /data
du -sh /data/*
```

---

## Security Best Practices

### Restrict SSH Access

After initial setup, restrict SSH to your IP only:

1. Go to **EC2 Console** → **Security Groups**
2. Edit inbound rules for SSH (port 22)
3. Change source from `0.0.0.0/0` to `<Your IP>/32`

### Use HTTPS (Recommended for Production)

For production, set up HTTPS using:
- AWS Application Load Balancer with ACM certificate, or
- Nginx reverse proxy with Let's Encrypt

### Regular Backups

Create EBS snapshots periodically:

1. Go to **EC2 Console** → **Volumes**
2. Select your data volume → **Actions** → **Create Snapshot**

---

## Troubleshooting

### Container Won't Start

```bash
docker logs stt-eval
```

### AWS Transcribe Not Working

1. Verify IAM role is attached to EC2:
   - Go to EC2 Console → Select instance → Security tab → check IAM Role
2. Check S3 bucket exists and has correct permissions
3. Verify AWS_REGION matches your S3 bucket region
4. Check container logs for specific error:

```bash
docker logs stt-eval 2>&1 | grep -i 'aws\|transcribe\|error'
```

### Google STT Errors

1. Verify `/data/secrets/gcp.json` exists
2. Check GCS bucket permissions
3. Ensure Speech-to-Text API is enabled in GCP

### Out of Disk Space

```bash
# Check disk usage
df -h

# Clean Docker
docker system prune -a

# Expand EBS volume if needed (AWS Console)
```

---

## Cost Estimation

| Resource | Specification | Monthly Cost (approx.) |
|----------|---------------|------------------------|
| EC2 t3.small | 2 vCPU, 2GB RAM | ~$15 |
| EBS gp3 25GB | Persistent storage | ~$2 |
| S3 | Audio storage | ~$0.50/GB |
| Data transfer | Outbound | ~$0.09/GB |
| **Total (minimal)** | | **~$20/month** |

> STT API costs vary by provider and usage. Check Deepgram, Google, and AWS pricing pages.
