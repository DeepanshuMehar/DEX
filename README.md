# D.E.X — Digital Entity eXperience

[![Version](https://img.shields.io/badge/version-2.0.0-purple.svg)](https://github.com/DeepanshuMehar/DEX/releases/tag/v2.0.0)
[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Groq](https://img.shields.io/badge/Groq-Cloud%20Inference-f55036.svg)](https://groq.com/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**D.E.X** is a personal AI assistant with lightning-fast cloud inference, offline neural text-to-speech, a modern glassmorphism Web UI, and a standalone Desktop App window — all running on your own machine.

Talk to DEX, ask questions, search the live web, generate high-resolution images, analyze live webcam feeds with AI vision, automate apps and media playback, draft long-form content in an interactive editor, and leverage long-term memory via local vector embeddings.

```bash
git lfs install && git clone https://github.com/DeepanshuMehar/DEX.git && cd DEX
pip install -r requirements.txt   # install dependencies
# add your GROQ_API_KEY to .env
python dex.py                     # desktop window (or `python run.py` for browser)
```

Then open **http://localhost:8000**.

---

## Table of Contents

- [What's New in v2.0.0](#whats-new-in-v200)
- [Features](#features)
- [How It Works](#how-it-works)
- [Quick Start & Setup](#quick-start--setup)
- [Project Structure](#project-structure)
- [Configuration](#configuration)
- [Example Commands](#example-commands)
- [API Endpoints](#api-endpoints)
- [Troubleshooting](#troubleshooting)
- [Technologies](#technologies)
- [License](#license)

---

## What's New in v2.0.0

See all releases on the [Releases page](https://github.com/DeepanshuMehar/DEX/releases).

- **Local Kokoro-ONNX TTS**: Replaced cloud Edge TTS with offline `kokoro-onnx` synthesis (`app/services/tts_service.py`) featuring startup warmup and 24 kHz WAV output.
- **Model Assets via Git LFS**: `models/kokoro/kokoro.onnx` (~311 MB) and `models/kokoro/voices.bin` (~27 MB) are tracked and distributed via Git LFS.
- **Kokoro Configuration**: Added `KOKORO_VOICE`, parsed float `TTS_SPEED` (from `TTS_RATE`), `TTS_SAMPLE_RATE` (`24000`), and `TTS_MODEL_PATH` in `config.py`.
- **Regenerated Starter Audio**: Updated `app/generate_thinking_audio.py` and `frontend/audio/starter_1.mp3` – `starter_10.mp3` with Kokoro.
- **Local LLM Prep**: Added `app/services/local_llm_service.py` placeholder for upcoming local LLM support.
- **Dependencies & Polish**: Updated `requirements.txt` (`kokoro`, `onnxruntime`, `soundfile`), adjusted `dex.py` splash loading time (30s → 35s), and minor UI casing updates.

---

## Features

### Unified AI Brain & Three Chat Modes
- **Dex Mode (default)** — A fast two-stage classifier routes every message in ~150–250ms, automatically deciding between general chat, web search, vision, content writing, or task execution (including mixed mode in parallel).
- **General Mode** — Answers using Groq AI plus your personal learning data, with no internet access. Fast and private.
- **Realtime Mode** — Searches the web via Tavily before answering, for fresh information like news, scores, and prices, with a slide-out **Live Search Panel** for sources and citations.

### Image Generation (Free)
Ask Dex to *"generate an image of..."* and it creates a 1024×1024 Flux image via **Pollinations.ai** — no API key, no cost. Runs asynchronously in the background and opens in the dedicated **Viewer Panel (`viewer.html`)** with full-resolution preview, PNG download, and URL copy.

### AI Vision & Live Webcam
Send a photo or use the draggable, resizable webcam viewport. Supports **instant snapshots** and **continuous Live Vision Mode** for object identification, OCR, spatial understanding, and Q&A using Groq Vision.

### Long-Form Content Studio & Editor
Ask Dex to draft essays, emails, reports, poems, or code. Opens automatically in the built-in viewer/editor with live editing, real-time word/character counts, one-click copy, and `.txt` / `.md` export.

### Local Neural TTS, Voice Input & Barge-In
- **Kokoro-ONNX TTS (Offline)** — Streams 24 kHz WAV audio sentence-by-sentence via `kokoro-onnx` + `onnxruntime`, with zero TTS API keys required.
- **Voice Input** — Continuous Web Speech API listening that auto-sends when you stop speaking (Chrome, Edge, Safari).
- **Voice Interruption (Barge-In)** — Start speaking anytime while Dex is talking to immediately interrupt playback and listen.
- **Vocal Thinking Cues** — Pre-generated Kokoro starter phrases (*"One moment please"*, *"On it right now"*) mask backend latency.

### Interactive 3D WebGL Orb
Custom GLSL shader orb rendered in the background that smoothly morphs between Idle, Listening, Thinking, and Speaking states.

### Personal Memory (Local RAG) & Session Persistence
- Drop `.txt` files into `database/learning_data/` with personal notes or preferences.
- Indexed locally with `sentence-transformers/all-MiniLM-L6-v2` and **FAISS** vector search alongside past chats (`database/chats_data/`).
- Conversations survive server restarts with zero third-party memory storage.

### Multi-Key Rotation & Automatic Fallback
Set `GROQ_API_KEY_2`, `GROQ_API_KEY_3`, etc. in `.env` for round-robin load distribution and seamless automatic failover when a key hits its rate limit (429 / daily token cap).

---

## How It Works

### Dex Mode Flow
1. You send a message.
2. **Brain classifier (~150–250ms)** detects intent — general knowledge, web search, camera/vision, content studio, or tasks (image generation, opening URLs, media playback).
3. Contextual follow-ups and corrections (e.g. *"No, I meant the remix"*) are resolved against recent history.
4. The message is routed to the right handler (or multiple handlers in parallel).
5. **Groq LLM** streams the answer back token by token while TTS speaks completed sentences.

### Realtime Mode Flow
1. You send a message.
2. **Query extraction (~300ms)** turns conversational text into a clean search query (e.g. *"what about him?"* → *"Elon Musk latest news"*).
3. **Tavily** fetches live web results with an AI-synthesized answer.
4. Results are injected into the prompt and displayed in the Live Search Panel.
5. **Groq LLM** answers using those live results as its source.

### Memory / Context Flow
1. At startup, `.txt` files in `database/learning_data/` and saved chats are embedded locally using HuggingFace `sentence-transformers`.
2. For each message, the most relevant chunks are retrieved from the **FAISS** index.
3. Those chunks are injected into the AI's context window privately on your machine.

---

## Quick Start & Setup

### Requirements
- **Python 3.10+**
- **Git LFS** (to download the Kokoro TTS model files)
- A free [Groq API key](https://console.groq.com)
- *(Optional)* A free [Tavily API key](https://tavily.com) for live web search

### Installation

1. **Clone with Git LFS**
   ```bash
   git lfs install
   git clone https://github.com/DeepanshuMehar/DEX.git
   cd DEX
   git lfs pull
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure `.env`** in the project root:
   ```env
   GROQ_API_KEY=gsk_your_primary_groq_api_key
   TAVILY_API_KEY=tvly-your_tavily_api_key_optional

   # Optional
   ASSISTANT_NAME=Dex
   DEX_USER_TITLE=Sir
   DEX_OWNER_NAME=Your Name
   KOKORO_VOICE=af_bella
   TTS_RATE=+0%
   ```

4. **Launch DEX**
   - **Desktop Window (recommended):**
     ```bash
     python dex.py
     ```
     *Opens a native PyWebView window with a splash screen and auto-starts the backend server.*
   - **Headless Web Server:**
     ```bash
     python run.py
     ```
     *Starts FastAPI / Uvicorn at [http://localhost:8000](http://localhost:8000).*

---

## Project Structure

```
DEX/
├── dex.py                       # Desktop GUI launcher (PyWebView + splash screen)
├── run.py                       # Web server launcher (FastAPI / Uvicorn)
├── config.py                    # Environment config, TTS/model settings, prompts
├── requirements.txt             # Python package dependencies
├── .gitattributes               # LF normalization & Git LFS rules (*.onnx, *.bin)
├── .env                         # API keys and environment variables
├── LICENSE                      # MIT License
│
├── models/                      # Local model assets (tracked via Git LFS)
│   └── kokoro/
│       ├── kokoro.onnx          # Kokoro-ONNX TTS model weights (~311 MB)
│       └── voices.bin           # Kokoro voice embeddings (~27 MB)
│
├── frontend/                    # Web UI (HTML, CSS, JS — no build tools)
│   ├── index.html               # Main chat interface and control panels
│   ├── viewer.html              # Viewer/editor for generated images & content
│   ├── style.css                # Dark glassmorphic styling & responsive layout
│   ├── script.js                # SSE streaming, audio queue, camera, voice input
│   ├── orb.js                   # Interactive 3D WebGL / GLSL shader orb
│   └── audio/                   # Pre-generated vocal thinking cues (.mp3)
│
├── app/                         # FastAPI Backend
│   ├── main.py                  # API routing, SSE endpoints, TTS, static mounting
│   ├── models.py                # Pydantic request/response schemas
│   ├── generate_thinking_audio.py # Helper to pre-generate Kokoro starter clips
│   ├── services/
│   │   ├── brain_service.py     # Two-stage intent classifier & task parser
│   │   ├── chat_service.py      # Sessions, history, message flow
│   │   ├── groq_service.py      # Groq LLM client, key rotation, streaming
│   │   ├── local_llm_service.py # Placeholder for upcoming local LLM support
│   │   ├── realtime_service.py  # Tavily query synthesis & web search injection
│   │   ├── task_executor.py     # Image gen, YouTube, URLs, searches
│   │   ├── task_manager.py      # Async background task queue & polling
│   │   ├── tts_service.py       # Local Kokoro-ONNX TTS engine & startup warmup
│   │   ├── vector_store.py      # FAISS index + local embeddings (RAG)
│   │   ├── vision_service.py    # Groq Vision camera/image analysis
│   │   └── decision_types.py    # Intent constants and routing mappings
│   └── utils/
│       ├── key_rotation.py      # Round-robin API key rotation helper
│       ├── retry.py             # Resilient retry decorator with backoff
│       └── time_info.py         # Current time/date injection for system prompt
│
└── database/                    # Auto-created persistent storage
    ├── learning_data/           # Personal .txt knowledge files
    ├── chats_data/              # Saved conversations (JSON)
    ├── vector_store/            # FAISS index files
    └── camera_captures/         # Saved vision snapshots
```

---

## Configuration

| Variable | Required | Default | Description |
|---|---|---|---|
| `GROQ_API_KEY` | **Yes** | — | Primary Groq API key ([get one free](https://console.groq.com)) |
| `GROQ_API_KEY_2`, `_3`, ... | No | — | Extra Groq keys for automatic fallback and rotation |
| `TAVILY_API_KEY` | No | — | Tavily API key for live web search ([get one free](https://tavily.com)) |
| `GROQ_MODEL` | No | `openai/gpt-oss-120b` | Main conversational LLM |
| `GROQ_BRAIN_MODEL` | No | `openai/gpt-oss-20b` | Fast intent classification and routing model |
| `INTENT_CLASSIFY_MODEL` | No | `openai/gpt-oss-20b` | Intent classification override |
| `GROQ_VISION_MODEL` | No | `qwen/qwen3.6-27b` | Vision model for camera analysis and image Q&A |
| `ASSISTANT_NAME` | No | `Dex` | Name of the AI assistant |
| `DEX_USER_TITLE` | No | — | How the AI addresses you (e.g. `Sir`, `Boss`) |
| `DEX_OWNER_NAME` | No | — | Your name so Dex recognizes its owner |
| `KOKORO_VOICE` | No | `af_bella` | Kokoro-ONNX voice ID (falls back to `TTS_VOICE` if unset) |
| `TTS_RATE` | No | `+0%` (`1.0x`) | Speech speed modifier (e.g. `+15%`, `-10%`, or `1.1`) |
| `TASK_EXECUTION_TIMEOUT` | No | `30` | Max seconds before timing out background tasks |
| `VISION_MAX_IMAGE_BYTES` | No | `5000000` | Max image upload size in bytes for vision requests |

---

## Example Commands

| Category | Example Prompts |
|---|---|
| **Websites & Apps** | *"Open YouTube and Netflix"*, *"Go to github.com"* |
| **Media Playback** | *"Play Shape of You on YouTube"*, *"Put on some relaxing lofi beats"* |
| **Image Generation** | *"Generate an image of a neon samurai in Tokyo"* |
| **Content Writing** | *"Write an essay on quantum computing"*, *"Draft a sick leave email"* |
| **Realtime Web Search** | *"What are the latest tech headlines today?"*, *"Who won yesterday's match?"* |
| **Vision & Camera** | *"What is this in my hand?"*, *"Read the text on this document"* |
| **Webcam Controls** | *"Open webcam"*, *"Turn on the camera"*, *"Close camera"* |
| **Memory** | *"Do you remember my project notes?"*, *"What is my website link?"* |
| **Corrections** | *"No, I meant the second one"*, *"Play the acoustic version instead"* |

---

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/chat/dex/stream` | `POST` | **Dex Mode** — unified two-stage routing with SSE stream |
| `/chat/stream` | `POST` | **General Mode** — LLM + FAISS memory with SSE stream |
| `/chat/realtime/stream` | `POST` | **Realtime Mode** — Tavily web search + LLM with SSE stream |
| `/chat` | `POST` | General mode — non-streaming |
| `/chat/realtime` | `POST` | Realtime mode — non-streaming |
| `/chat/history/{session_id}` | `GET` | Retrieve full chronological chat history for a session |
| `/tasks/{task_id}` | `GET` | Background task status and rendered content |
| `/tasks/{task_id}/image` | `GET` | Fetch generated image binary for a completed image task |
| `/tts` | `POST` | Generate WAV audio (`audio/wav`) using Kokoro-ONNX |
| `/health` | `GET` | Service readiness check |
| `/api` | `GET` | API directory and endpoint index |

**Request format** (chat endpoints):
```json
{
  "message": "What is the weather like?",
  "session_id": "optional-existing-session-id",
  "tts": true
}
```

---

## Troubleshooting

- **Server won't start** — Ensure `GROQ_API_KEY` is set in `.env`, re-run `pip install -r requirements.txt`, and verify port `8000` is free.
- **Kokoro TTS model missing / fails to load** — Run `git lfs install && git lfs pull` and confirm `models/kokoro/kokoro.onnx` (~311 MB) and `models/kokoro/voices.bin` (~27 MB) are real binaries, not small text pointer files.
- **TTS audio not playing** — Toggle the speaker icon ON before sending a message. On mobile browsers (iOS Safari / Chrome), tap the speaker icon once to unlock audio playback.
- **Voice input not working** — Grant microphone permissions in your browser (Web Speech API works natively in Chrome, Edge, and Safari).
- **Realtime mode returns poor answers** — Check `TAVILY_API_KEY` in `.env` and look for `[TAVILY]` lines in the server logs.
- **Image generation not working** — Confirm internet access and that the server is reachable at `http://localhost:8000`.
- **Vector store errors** — Delete `database/vector_store/` and restart; the FAISS index rebuilds automatically.
- **Slow responses / 429 rate limits** — Add backup keys (`GROQ_API_KEY_2`, `GROQ_API_KEY_3`, ...) in `.env` for automatic key rotation.

---

## Technologies

| Technology | Purpose |
|---|---|
| FastAPI / Uvicorn | Backend web framework & SSE streaming |
| PyWebView | Standalone desktop app window |
| Groq Cloud API + LangChain | Main LLM, fast intent classifier, and vision inference |
| Tavily | Live web search for Realtime mode |
| Pollinations.ai (Flux) | Free 1024×1024 image generation |
| Kokoro-ONNX (`kokoro`, `onnxruntime`, `soundfile`) | Offline neural text-to-speech |
| FAISS + HuggingFace `sentence-transformers` | Local RAG vector search & embeddings |
| Web Speech API | Browser speech-to-text & barge-in |
| Vanilla HTML / CSS / JS + WebGL / GLSL | Glassmorphic UI & interactive 3D orb |
| Git LFS | Large model asset storage (`kokoro.onnx`, `voices.bin`) |

---

## License

This project is open-source and licensed under the [MIT License](LICENSE).

<p align="center">
  <code>python dex.py</code> or <code>python run.py</code> → <a href="http://localhost:8000">http://localhost:8000</a>
</p>
