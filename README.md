# D.E.X — Digital Entity eXperience

[![Version](https://img.shields.io/badge/version-2.0.0-purple.svg)](https://github.com/DeepanshuMehar/DEX/releases/tag/v2.0.0)
[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Groq](https://img.shields.io/badge/Groq-Cloud%20Inference-f55036.svg)](https://groq.com/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**D.E.X** is a personal AI assistant with lightning-fast cloud inference, a modern glassmorphism Web UI, and a native standalone Desktop App interface.

Talk to DEX, ask questions, search the live web, generate high-resolution images, analyze live webcam feeds with AI vision, automate apps and media playback, draft comprehensive content in an interactive editor, and leverage long-term memory via local vector embeddings.

---

## ⚡ Quick Start

```bash
# 1. Clone with Git LFS (required for Kokoro TTS model files)
git lfs install
git clone https://github.com/DeepanshuMehar/DEX.git
cd DEX
git lfs pull

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure your API keys in .env
GROQ_API_KEY=your_groq_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here

# 4. Launch DEX!
# Option A: Standalone Desktop Window (with splash screen)
python dex.py

# Option B: Web Server (Browser access at http://localhost:8000)
python run.py
```

---

## 🆕 What's New in v2.0.0

See all releases on the [Releases page](https://github.com/DeepanshuMehar/DEX/releases).

- **Local Kokoro-ONNX TTS**: Replaced cloud Edge TTS with offline `kokoro-onnx` synthesis (`app/services/tts_service.py`) with startup warmup and 24 kHz WAV streaming.
- **Model Assets via Git LFS**: `models/kokoro/kokoro.onnx` and `models/kokoro/voices.bin` are tracked and distributed through Git LFS.
- **Kokoro Configuration**: Added `KOKORO_VOICE`, parsed float `TTS_SPEED` (from `TTS_RATE`), `TTS_SAMPLE_RATE` (`24000`), and `TTS_MODEL_PATH` in `config.py`.
- **Regenerated Starter Audio**: Updated `app/generate_thinking_audio.py` and `frontend/audio/starter_1.mp3` – `starter_10.mp3` using Kokoro.
- **Local LLM Prep**: Added `app/services/local_llm_service.py` placeholder for upcoming local LLM support.
- **Dependencies & Polish**: Updated `requirements.txt` (`kokoro`, `onnxruntime`, `soundfile`), adjusted `dex.py` splash loading time (30s → 35s), and minor UI casing updates.

---

## ✨ Features

### 🧠 Unified AI Brain & Two-Stage Routing (Dex Mode)
Dex automatically classifies and routes every incoming message in ~150–250ms:
- **General Chat**: Conversational answers, advice, logic, coding, and static knowledge.
- **Realtime Web Search**: Live search via Tavily with auto-synthesized queries, live source cards, and instant summaries.
- **Vision / Camera**: Real-time camera snapshot analysis and visual Q&A powered by Groq Vision models.
- **Task Execution**: Automates browser actions (opening websites, playing YouTube songs/videos, launching searches).
- **Free Image Generation**: Produces 1024×1024 Flux images via Pollinations.ai with background task tracking.
- **Content Studio**: Generates long-form essays, emails, poems, or code and opens them in an interactive viewer/editor.
- **Mixed Mode**: Answers conversational questions while simultaneously executing background/instant tasks in parallel.
- **Contextual Awareness**: Understands clarifications, follow-ups, and user corrections (e.g. *"No, I meant the remix"*, *"Open it with integer 4"*).

---

### 🌐 Live Web Search (Realtime Mode)
- Synthesizes conversational messages into clean, targeted search queries.
- Connects to **Tavily Search API** to retrieve live web results, articles, news, sports scores, and real-time data.
- Includes a dedicated slide-out **Live Search Panel** in the UI to explore sources, citations, and AI summaries.

---

### 👁️ AI Vision & Live Webcam Panel
- Integrated draggable and resizable floating camera viewport in the frontend.
- **Instant Snapshots**: Click the camera icon to attach a photo to your query.
- **Live Vision Mode**: Continuous vision toggle to stream frames with every message.
- Performs object identification, text OCR, spatial scene understanding, and counting using Groq Vision.

---

### 🎨 Free Image Generation & Dedicated Viewer
- Say *"Generate an image of a futuristic cyberpunk city"* and Dex creates it instantly via **Pollinations.ai (Flux)**.
- **Zero API keys required** for image creation.
- **Async Task System**: Tasks run in the background without blocking ongoing chat.
- Opens in a dedicated **Viewer Panel (`viewer.html`)** for full-resolution preview, direct PNG download, and URL copying.

---

### 📝 Long-Form Content Studio & Editor
- Ask Dex to *"Write a comprehensive report on quantum computing"* or *"Draft an application for leave"*.
- Opens automatically in the built-in Content Viewer/Editor with:
  - Live editable textarea
  - Real-time word and character counter
  - One-click copy to clipboard
  - Export to `.txt` or `.md` (Markdown)

---

### 🎙️ Voice Input, Text-to-Speech & Barge-In
- **Voice Input**: Web Speech API integration with continuous auto-listening mode that restarts automatically after responses.
- **Local Neural TTS (Kokoro-ONNX)**: Runs offline via `kokoro-onnx` + `onnxruntime` (`app/services/tts_service.py`) with startup warmup, streaming 24 kHz WAV audio sentence-by-sentence as tokens arrive.
- **Voice Interruption (Barge-in)**: Start speaking anytime while Dex is talking — speech playback immediately stops and Dex listens to you.
- **Vocal Thinking Cues**: Pre-generates and plays lightweight vocal starter phrases (*"One moment please"*, *"On it right now"*) while the AI processes requests.

---

### 🌌 Interactive 3D WebGL Orb
- Custom 3D WebGL / GLSL shader orb rendered in the background.
- Dynamically responds and morphs states (Idle, Listening, Thinking, Speaking) with smooth visual pulses.

---

### 📚 Long-Term Memory & Local RAG Vector Store
- Automatically indexes files in `database/learning_data/*.txt` and past conversations from `database/chats_data/*.json`.
- Runs completely locally using `sentence-transformers/all-MiniLM-L6-v2` embeddings and **FAISS** vector search.
- Dex remembers personal facts, preferences, and previous discussions without third-party data transmission.

---

### 🔄 Multi-Key Rotation & Automatic Fallback
- Support for multiple Groq API keys (`GROQ_API_KEY`, `GROQ_API_KEY_2`, `GROQ_API_KEY_3`, ...).
- Implements round-robin load distribution and automatic zero-downtime key rotation on rate limits (429 / daily token limits).

---

## 📂 Project Structure

```
DEX/
├── dex.py                     # Desktop GUI launcher (PyWebView with splash screen)
├── run.py                     # Web server launcher (FastAPI / Uvicorn)
├── config.py                  # Environment config, system prompts, directory setup
├── requirements.txt           # Python package dependencies
├── DEX.spec                   # PyInstaller build specification for executable
├── .gitattributes             # LF normalization & Git LFS tracking rules (*.onnx, *.bin)
├── .env                       # API keys and environment variables
│
├── models/                    # Local model assets (tracked via Git LFS)
│   └── kokoro/
│       ├── kokoro.onnx        # Kokoro-ONNX TTS model weights (~311 MB)
│       └── voices.bin         # Kokoro voice embeddings (~27 MB)
│
├── frontend/                  # Modern glassmorphism web client (HTML, CSS, JS)
│   ├── index.html             # Main chat interface and control panels
│   ├── viewer.html            # Dedicated viewer/editor for generated images & content
│   ├── style.css              # Dark theme styling, glassmorphism, responsive layout
│   ├── script.js              # SSE streaming handler, audio queue, camera, speech
│   ├── orb.js                 # Interactive 3D WebGL / GLSL shader orb
│   └── audio/                 # Pre-generated vocal thinking cues (.mp3)
│
├── app/                       # FastAPI Backend Engine
│   ├── main.py                # API routing, SSE endpoints, static file mounting
│   ├── models.py              # Pydantic schemas (ChatRequest, ChatResponse, TTSRequest)
│   ├── generate_thinking_audio.py # Helper to pre-generate vocal starter audio (Kokoro)
│   │
│   ├── services/
│   │   ├── brain_service.py   # Two-stage intent classification & task parsing
│   │   ├── chat_service.py    # Conversation state, history formatting, session manager
│   │   ├── groq_service.py    # Groq LLM client, prompt assembly, key rotation, streaming
│   │   ├── local_llm_service.py # Placeholder for upcoming local LLM support
│   │   ├── realtime_service.py # Tavily query synthesis & web search injection
│   │   ├── task_executor.py   # Actions (open URLs, play YouTube, Pollinations, searches)
│   │   ├── task_manager.py    # Async background task queue & polling storage
│   │   ├── tts_service.py     # Local Kokoro-ONNX TTS synthesis & startup warmup
│   │   ├── vision_service.py  # Groq Vision image analysis & visual QA
│   │   ├── vector_store.py    # FAISS vector store indexing and context retrieval (RAG)
│   │   └── decision_types.py  # Intent constants and routing mappings
│   │
│   └── utils/
│       ├── key_rotation.py    # Round-robin key rotation helper
│       ├── retry.py           # Resilient API retry decorator with exponential backoff
│       └── time_info.py       # Time and date injection for system prompts
│
└── database/                  # Auto-created persistent storage
    ├── learning_data/         # Personal .txt knowledge files
    ├── chats_data/            # Saved conversation histories (JSON)
    ├── vector_store/          # FAISS index files
    └── camera_captures/       # Saved vision snapshot captures
```

---

## ⚙️ Configuration (`.env`)

Create a `.env` file in the project root:

```env
# ==========================================
# API Keys (Required & Optional)
# ==========================================
GROQ_API_KEY=gsk_your_primary_groq_api_key
GROQ_API_KEY_2=gsk_your_second_groq_key_optional
GROQ_API_KEY_3=gsk_your_third_groq_key_optional
TAVILY_API_KEY=tvly-your_tavily_api_key_optional

# ==========================================
# Model Configurations (Optional)
# ==========================================
GROQ_MODEL=openai/gpt-oss-120b
GROQ_BRAIN_MODEL=openai/gpt-oss-20b
INTENT_CLASSIFY_MODEL=openai/gpt-oss-20b
GROQ_VISION_MODEL=qwen/qwen3.6-27b

# ==========================================
# Assistant Personality & User Identity
# ==========================================
ASSISTANT_NAME=Dex
DEX_USER_TITLE=Sir
DEX_OWNER_NAME=Your Name

# ==========================================
# Text-to-Speech (Kokoro-ONNX)
# ==========================================
KOKORO_VOICE=af_bella
TTS_RATE=+0%

# ==========================================
# Execution Settings
# ==========================================
TASK_EXECUTION_TIMEOUT=30
VISION_MAX_IMAGE_BYTES=5000000
```

### Configuration Options Reference

| Variable | Required | Default | Description |
|---|---|---|---|
| `GROQ_API_KEY` | **Yes** | — | Primary Groq API key ([Get one free](https://console.groq.com)) |
| `GROQ_API_KEY_2`, `_3`, ... | No | — | Additional Groq keys for automatic failover and load rotation |
| `TAVILY_API_KEY` | No | — | Tavily API key for live web search ([Get one free](https://tavily.com)) |
| `GROQ_MODEL` | No | `openai/gpt-oss-120b` | Main conversational LLM |
| `GROQ_BRAIN_MODEL` | No | `openai/gpt-oss-20b` | LLM used for fast intent classification and routing |
| `GROQ_VISION_MODEL` | No | `qwen/qwen3.6-27b` | Vision model used for camera analysis and image Q&A |
| `ASSISTANT_NAME` | No | `Dex` | Name of the AI assistant |
| `DEX_USER_TITLE` | No | — | How the assistant addresses you (e.g., `Sir`, `Boss`, `Doctor`) |
| `DEX_OWNER_NAME` | No | — | Your name so Dex recognizes its owner |
| `KOKORO_VOICE` | No | `af_bella` | Kokoro-ONNX voice identifier (falls back to `TTS_VOICE` if unset) |
| `TTS_RATE` | No | `+0%` (`1.0x`) | Speech speed modifier — percentage (e.g. `+15%`, `-10%`) or multiplier (e.g. `1.1`) |
| `TASK_EXECUTION_TIMEOUT`| No | `30` | Max seconds before timing out external background tasks |

---

## 🚀 Running DEX

### 1. Standalone Desktop Window (Recommended)
```bash
python dex.py
```
*Launches an elegant desktop GUI window with an animated splash progress screen, automatically initializes the backend server, and provides a native app experience.*

### 2. Headless Web Server
```bash
python run.py
```
*Starts the FastAPI uvicorn server at `http://localhost:8000`. Navigate to `http://localhost:8000` or `http://localhost:8000/app/` in any modern web browser (Chrome, Edge, Safari).*

---

## 💬 Example Commands & Interactions

| Category | Example Voice / Text Prompts |
|---|---|
| **Websites & Apps** | *"Open YouTube and Netflix"*, *"Go to github.com"* |
| **Media Playback** | *"Play Shape of You on YouTube"*, *"Put on some relaxing lofi beats"* |
| **Image Generation** | *"Generate an image of a neon samurai in Tokyo"*, *"Draw a cute golden retriever puppy"* |
| **Content Writing** | *"Write an essay about the future of AI"*, *"Draft a professional sick leave email"* |
| **Realtime Web Search**| *"What are the latest tech headlines today?"*, *"Who won the cricket match yesterday?"* |
| **Vision & Camera** | *"What is this in my hand?"*, *"Read the text on this document"*, *"How many fingers am I holding up?"* |
| **Webcam Controls** | *"Open webcam"*, *"Turn on the camera"*, *"Close camera"* |
| **Memory & Stored Info**| *"Do you remember my website link?"*, *"What are my project notes?"* |
| **Contextual Corrections**| *"No, I meant the second one"*, *"Play the acoustic version instead"* |

---

## 📡 REST API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/chat/dex/stream` | `POST` | **Unified Dex Endpoint**: Two-stage routing (Brain + LLM / Tavily / Vision / Tasks) with SSE stream |
| `/chat/stream` | `POST` | General mode streaming chat (LLM + FAISS Memory) via Server-Sent Events |
| `/chat/realtime/stream` | `POST` | Realtime mode streaming chat (Tavily search + LLM) via SSE |
| `/chat` | `POST` | General mode non-streaming chat |
| `/chat/realtime` | `POST` | Realtime mode non-streaming chat |
| `/chat/history/{session_id}` | `GET` | Retrieve chronological chat history for a session |
| `/tasks/{task_id}` | `GET` | Get background task status and rendered content |
| `/tasks/{task_id}/image` | `GET` | Fetch raw image binary for a completed image task |
| `/tts` | `POST` | Generate and return WAV audio (`audio/wav`) from text using Kokoro-ONNX |
| `/health` | `GET` | Service readiness check (Vector Store, Groq, Realtime, Vision, Tasks) |
| `/api` | `GET` | API directory and endpoint index |

---

## 🔧 Troubleshooting

- **Server fails to start (`GROQ_API_KEY missing`)**:
  Make sure you have created `.env` with a valid `GROQ_API_KEY`.
- **Port 8000 already in use**:
  Ensure no other process is running on port 8000, or stop the conflicting process.
- **Voice input not working**:
  Ensure your browser has microphone permissions enabled. Web Speech API works natively in Chrome, Edge, and Safari.
- **Text-to-Speech audio not playing**:
  Ensure the speaker icon in the input bar is toggled ON. In mobile browsers (iOS Safari / Chrome), interact with the page or tap the speaker icon once to allow audio playback.
- **Kokoro TTS model missing / fails to initialize**:
  Ensure Git LFS pulled the real model weights instead of pointer files: run `git lfs install && git lfs pull` and confirm `models/kokoro/kokoro.onnx` (~311 MB) and `models/kokoro/voices.bin` (~27 MB) exist locally.
- **Vector store errors / out-of-sync context**:
  Delete the `database/vector_store/` directory and restart the application. The FAISS index will rebuild automatically.
- **Groq Rate Limit (429)**:
  Add backup API keys to `.env` (`GROQ_API_KEY_2`, `GROQ_API_KEY_3`, etc.). Dex will automatically rotate keys seamlessly.

---

## 🛠️ Technology Stack

- **Backend**: FastAPI, Uvicorn, Python 3.10+
- **Desktop Window**: PyWebView
- **Inference & LLMs**: Groq Cloud API, LangChain
- **Search Engine**: Tavily Search API
- **Image Generation**: Pollinations.ai (Flux)
- **Local RAG & Embeddings**: FAISS, HuggingFace `sentence-transformers`
- **Text-to-Speech**: Kokoro-ONNX (`kokoro`, `onnxruntime`, `soundfile`)
- **Model Asset Storage**: Git LFS
- **Speech-to-Text**: Web Speech API
- **Frontend UI & Graphics**: Vanilla HTML5/CSS3/JavaScript, WebGL / GLSL Shaders

---

## 📄 License

This project is open-source and licensed under the [MIT License](LICENSE).
