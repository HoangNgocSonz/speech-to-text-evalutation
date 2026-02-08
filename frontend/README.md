# STT Evaluation Frontend (React)

React frontend (Vite) to run `stt_eval.transcribe_folder` via a local API.

## 1) Structure

- `../api_server.py`: FastAPI backend (runs the Python evaluation via subprocess)
- `./`: React UI

## 2) Run in dev mode (recommended)

Open two terminals:

**Terminal A (API):**
```bash
cd stt-evaluation_9
pip install -r requirements.txt -r requirements_web.txt
python api_server.py
```

**Terminal B (Frontend):**
```bash
cd stt-evaluation_9/frontend
npm install
npm run dev
```

Open in your browser: `http://localhost:5173`

## 3) Dev with one command (runs both API + UI)

```bash
cd stt-evaluation_9/frontend
npm install
npm run dev:all
```

## 4) Production-style (build UI and serve via the API)

```bash
cd stt-evaluation_9/frontend
npm install
npm run build

cd ..
python api_server.py
```

Open: `http://localhost:8000`
