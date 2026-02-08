# syntax=docker/dockerfile:1

# 1) Build the React/Vite frontend
FROM node:20-slim AS web-build
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build


# 2) Runtime image (FastAPI + STT evaluation code)
FROM python:3.11-slim AS runtime

# Needed for realtime streaming (ffmpeg) and general audio handling.
RUN apt-get update \
  && apt-get install -y --no-install-recommends ffmpeg \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt requirements_web.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements_web.txt

COPY . .

# Copy built frontend dist into the backend container
COPY --from=web-build /app/frontend/dist /app/frontend/dist

ENV HOST=0.0.0.0
ENV PORT=8000

EXPOSE 8000

CMD ["uvicorn", "api_server:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "*"]
