# NOVA AI — Advanced Local AI Voice Chatbot

**NOVA AI** is a modern, futuristic, **100% local and private** AI voice assistant built for Windows 11 and NVIDIA GPUs (tuned for **RTX 4050 6GB VRAM**). Communicate by **text or voice** in **English, Hindi (हिन्दी), and Telugu (తెలుగు)** with zero paid APIs or cloud subscriptions.

---

## Features

- **Real-time Local AI Chat** — Powered by **Ollama** + **Qwen 2.5 3B** with SSE streaming, conversation memory, Markdown rendering, offline syntax highlighting, copy code, copy response, and regenerate response.
- **Full Local Voice Pipeline** — Speak into your microphone → **Whisper (`faster-whisper`)** transcribes locally → **Qwen 2.5 3B** answers → **Piper TTS** speaks back naturally.
- **Interactive Voice Studio** — Animated glowing AI Orb with states (`idle`, `listening`, `thinking`, `speaking`), real-time canvas audio waveform, Stop Speaking control, and Replay button.
- **Multilingual Support** — Understands and responds in **English**, **Hindi (हिन्दी)**, and **Telugu (తెలుగు)** with one-click language switching.
- **SQLite Chat Management** — Create, search, rename, revisit, delete, and clear conversations stored locally in `data/nova_ai.db`.
- **Settings & Diagnostics** — Choose Ollama model, Piper voice, speech speed (`0.5x–2.0x`), temperature, language, theme (`Midnight Navy`, `Nebula Purple`, `Obsidian Dark`), and view live GPU/service health.
- **Zero External CDN Required** — Frontend works completely offline out of the box.

---

## Project Structure

```text
NOVA-AI/
├── main.py                  # FastAPI server & REST/SSE endpoints
├── config.py                # Centralized configuration (RTX 4050 optimized)
├── database.py              # Async SQLite layer (WAL mode)
├── requirements.txt         # Python dependencies
├── test_api.py              # API & database verification tests
├── models/
│   ├── __init__.py
│   ├── schemas.py           # Pydantic request/response schemas
│   └── voices/              # Place Piper .onnx + .onnx.json voice files here
├── services/
│   ├── __init__.py
│   ├── ollama_service.py    # Async Ollama LLM client (GPU + streaming)
│   ├── speech_service.py    # Local Whisper STT (faster-whisper + CUDA/CPU)
│   └── tts_service.py       # Local Piper TTS (Python API & CLI binary)
├── static/
│   ├── index.html           # Single-page responsive UI (5 pages)
│   ├── style.css            # Futuristic dark-navy/blue/purple theme
│   ├── app.js               # Chat, streaming, voice, waveform & history logic
│   └── assets/
│       └── nova-orb.svg     # NOVA AI orb logo/favicon
├── templates/
├── uploads/                 # Temporary audio uploads (auto-deleted after STT)
├── data/                    # Local SQLite database (auto-created)
└── README.md
```

---

## Windows 11 Installation Guide

### Step 1: Install Prerequisites

1. **Python 3.10 – 3.13** — Make sure *"Add Python to PATH"* is checked during installation.
2. **FFmpeg** (required for decoding WebM/MP3 browser mic audio in Whisper):
   ```powershell
   winget install Gyan.FFmpeg
   ```
   Restart PowerShell after installing FFmpeg and verify:
   ```powershell
   ffmpeg -version
   ```

### Step 2: Install Ollama & Download Qwen 2.5 3B

1. Download Ollama for Windows from https://ollama.com/download/windows and run the installer (or use `winget`):
   ```powershell
   winget install Ollama.Ollama
   ```
2. Verify Ollama is installed and running:
   ```powershell
   ollama --version
   ```
3. Download the recommended model for **RTX 4050 6GB VRAM** (~1.9–2.2 GB download):
   ```powershell
   ollama pull qwen2.5:3b
   ```
4. Quick test:
   ```powershell
   ollama run qwen2.5:3b "Say hello as NOVA AI in one sentence."
   ```

> **Tip for RTX 4050 (6GB VRAM):** `qwen2.5:3b` uses ~2.2–2.6 GB VRAM, leaving plenty of headroom for `faster-whisper` (`small` INT8/FP16 ~0.5–1 GB VRAM) to run smoothly at the same time.

### Step 3: Set Up NOVA AI Python Environment

Open **PowerShell** inside the `NOVA-AI` folder:

```powershell
# 1. Create a virtual environment
python -m venv .venv

# 2. Activate it
.\.venv\Scripts\Activate.ps1

# 3. Upgrade pip and install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> If PowerShell blocks script execution, run this once:
> ```powershell
> Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
> ```

### Step 4: Download Piper TTS Voice Models (English, Hindi & Telugu)

Create/open the `models\voices\` folder and download **both** the `.onnx` model file and its matching `.onnx.json` config file for each voice you want.

Browse official Piper voices at: https://huggingface.co/rhasspy/piper-voices/tree/main

Recommended voices:
| Language | Voice ID | Quality |
|----------|----------|---------|
| English (US) | `en_US-lessac-medium` | Medium (Balanced) |
| English (US) | `en_US-amy-medium` | Medium (Warm) |
| English (UK) | `en_GB-alba-medium` | Medium (Crisp) |
| Hindi (India) | `hi_IN-rohan-medium` | Medium |
| Hindi (India) | `hi_IN-priyamvada-medium` | Medium |
| Telugu (India) | `te_IN-maya-medium` | Medium |
| Telugu (India) | `te_IN-venkatesh-medium` | Medium |

Example PowerShell download for English (`en_US-lessac-medium`):
```powershell
Invoke-WebRequest -Uri "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx" -OutFile "models\voices\en_US-lessac-medium.onnx"
Invoke-WebRequest -Uri "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json" -OutFile "models\voices\en_US-lessac-medium.onnx.json"
```

> **Note:** Until Piper voice models are placed in `models/voices/`, NOVA AI's Settings toggle **"Browser Speech Fallback"** automatically lets you hear spoken responses using your browser's built-in voice engine.

---

## Running NOVA AI

In PowerShell (with `.venv` activated):

```powershell
# Make sure Ollama is running in the background (or run `ollama serve` in a separate window)
python -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

Then open your browser to:

**http://127.0.0.1:8000**

Interactive API docs (Swagger UI):

**http://127.0.0.1:8000/docs**

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | Status of SQLite, Ollama, GPU VRAM, Whisper STT & Piper TTS |
| `POST` | `/api/chat` | Send chat message (saves context in SQLite, returns full reply) |
| `POST` | `/api/chat/stream` | Real-time streaming chat via Server-Sent Events (SSE) |
| `POST` | `/api/voice/transcribe` | Upload audio file and transcribe locally with Whisper |
| `POST` | `/api/voice/speak` | Synthesize text to `audio/wav` locally with Piper TTS |
| `GET` | `/api/history` | List/search saved conversations (`?q=keyword`) |
| `POST` | `/api/history` | Create a new empty conversation |
| `GET` | `/api/history/{chat_id}` | Fetch a conversation with all messages |
| `PATCH` | `/api/history/{chat_id}` | Rename a conversation |
| `DELETE` | `/api/history/{chat_id}` | Delete a single conversation |
| `DELETE` | `/api/history` | Clear all conversation history |
| `POST` | `/api/history/{chat_id}/regenerate` | Regenerate the last assistant response |
| `GET` | `/api/models` | List installed Ollama models & recommended models |
| `GET` | `/api/voices` | List installed Piper `.onnx` voices & recommended voices |
| `GET` | `/api/settings` | Retrieve persisted user preferences |
| `PUT` | `/api/settings` | Update persisted user preferences |

---

## Optional: Supabase Authentication Setup (Login, Sign Up, Forgot Password & Google OAuth)

NOVA AI includes a complete **Opening / Authentication Portal** powered by **Supabase Auth** (`HttpOnly` cookies, session persistence, protected dashboard routes, per-user SQLite chat isolation, password recovery, and Google OAuth).

1. Create a free project at https://supabase.com.
2. Go to **Project Settings → API** and copy:
   - **Project URL** → `SUPABASE_URL`
   - **anon public key** → `SUPABASE_ANON_KEY` *(never use the `service_role` key here)*
3. Add them to your local `.env` file **or** Render Environment Variables:
   - `SUPABASE_URL` = `https://YOUR_PROJECT_REF.supabase.co`
   - `SUPABASE_ANON_KEY` = `your_supabase_anon_key`
   - `AUTH_REQUIRED` = `true`
   - `AUTH_GOOGLE_ENABLED` = `true`
4. In Supabase Dashboard → **Authentication → URL Configuration**:
   - **Site URL:** `https://nova-ai-ohi3.onrender.com` *(or `http://127.0.0.1:8000` for local dev)*
   - **Redirect URLs** (add all you use):
     - `http://127.0.0.1:8000/`
     - `http://127.0.0.1:8000/login`
     - `http://127.0.0.1:8000/reset-password`
     - `https://nova-ai-ohi3.onrender.com/`
     - `https://nova-ai-ohi3.onrender.com/login`
     - `https://nova-ai-ohi3.onrender.com/reset-password`
5. *(Optional)* Enable **Google OAuth**:
   - In Supabase Dashboard → **Authentication → Providers → Google**, toggle **Enabled** and enter your Google Cloud OAuth Client ID & Secret.
   - Add your Supabase callback URL (`https://YOUR_PROJECT_REF.supabase.co/auth/v1/callback`) to Google Cloud Console's **Authorized redirect URIs**.

> **Offline Local Dev Bypass:** To run NOVA AI purely offline without Supabase login, set `AUTH_REQUIRED=false` in your local `.env`.

---

## Optional Environment Variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `AI_PROVIDER` | `auto` | `auto` (uses OpenAI if key is set, else Ollama), `ollama`, or `openai` |
| `OPENAI_API_KEY` | *(empty)* | Optional OpenAI API key for cloud publishing (never commit!) |
| `OPENAI_MODEL` | `gpt-4o-mini` | Model used when `AI_PROVIDER=openai` |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Local Ollama endpoint |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Default local chat model |
| `OLLAMA_NUM_CTX` | `4096` | Context window size |
| `WHISPER_MODEL` | `small` | Whisper size (`tiny`, `base`, `small`, `medium`) |
| `WHISPER_DEVICE` | `auto` | `auto`, `cuda`, or `cpu` |
| `WHISPER_COMPUTE_TYPE` | `auto` | `int8_float16` (GPU) or `int8` (CPU) |
| `PIPER_VOICE` | `en_US-lessac-medium` | Default Piper voice ID |
| `NOVA_ALLOWED_ORIGINS` | `http://127.0.0.1:8000,http://localhost:8000` | Comma-separated CORS origins |
| `PORT` / `NOVA_PORT` | `8000` | Server port (auto-detected on Render / Railway) |

---

## Optional: Cloud Publishing with OpenAI API (Render / Railway)

NOVA AI remains **100% local with Ollama** by default. If you want to publish it 24/7 on a lightweight CPU cloud host like **Render** or **Railway**:

1. **Keep your API key private:** Copy `.env.example` to `.env` locally (already ignored by `.gitignore`). Never commit `.env` or hardcode keys in source files.
2. Push your code to GitHub (`.gitignore` excludes `.env`, `.venv/`, SQLite DBs, `uploads/`, and `.onnx` voice binaries).
3. Create a Web Service on **Render** or **Railway**:
   - **Build Command:** `pip install -r requirements-cloud.txt`
   - **Start Command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
   - **Environment Variables:**
     - `AI_PROVIDER` = `openai`
     - `OPENAI_API_KEY` = *(your newly generated key — set only in the host dashboard)*
     - `OPENAI_MODEL` = `gpt-4o-mini`
     - `NOVA_ALLOWED_ORIGINS` = `https://your-app-name.onrender.com`
4. Voice playback falls back automatically to the browser's built-in Web Speech API on cloud deployments without local Piper `.onnx` files.

Example in PowerShell:
```powershell
$env:WHISPER_MODEL = "base"
$env:OLLAMA_MODEL = "qwen2.5:3b"
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

---

## Troubleshooting

### 1. "Ollama server is not running" / Offline dot in sidebar
- Open the **Ollama** desktop app from the Start Menu, or run `ollama serve` in a separate PowerShell window.
- Confirm with: `Invoke-RestMethod http://127.0.0.1:11434/api/tags`

### 2. "Model 'qwen2.5:3b' is not installed locally"
- Run: `ollama pull qwen2.5:3b`
- Verify with: `ollama list`

### 3. Whisper transcription error / WebM decoding issue
- Ensure FFmpeg is installed and on `PATH`: `ffmpeg -version`
- If CUDA/cuDNN libraries aren't installed on Windows, NOVA AI automatically falls back to **CPU INT8** mode so transcription still works cleanly.
- To force CPU mode explicitly: `$env:WHISPER_DEVICE = "cpu"`

### 4. Piper TTS says "No Piper voice models found"
- Download both `.onnx` **and** `.onnx.json` files into `NOVA-AI\models\voices\`.
- Refresh **Settings → Refresh Status** to verify Piper shows **Ready**.

### 5. Running out of VRAM on RTX 4050 (6GB)
- Stick with `qwen2.5:3b` (not 7B or 14B).
- Use `WHISPER_MODEL=base` or `small` (default `small` with `int8_float16`).
- Close heavy GPU apps/games while running local voice + LLM simultaneously.

---

## Running Verification Tests

```powershell
# Run built-in unittest verification (works with zero extra test plugins)
python test_api.py
```

---

Built with ❤️ as a local-first AI assistant powered by **FastAPI • Ollama • Qwen 2.5 3B • Whisper • Piper TTS • SQLite**.
