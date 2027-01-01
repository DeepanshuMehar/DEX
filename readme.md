# DEX

A personal AI assistant with a beautiful web UI. Talk to it, ask questions, search the web, generate images, analyze camera photos, and more — all running on your own machine with a single command.

```bash
pip install -r requirements.txt   # install dependencies
# add your GROQ_API_KEY to .env
python run.py                     # start the server
```

Then open **http://localhost:8000**.

---

## Table of Contents

- [Features](#features)
- [Setup](#setup)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [Configuration](#configuration)
- [API Endpoints](#api-endpoints)
- [Troubleshooting](#troubleshooting)
- [Technologies](#technologies)

---

## Features

### Three Chat Modes

- **Dex Mode** (default) — A fast classifier routes each message to the right handler in ~200ms, automatically deciding whether to answer from the model's own knowledge or search the web.
- **General Mode** — Answers using Groq AI plus your personal learning data, with no internet access. Fast and private.
- **Realtime Mode** — Searches the web via Tavily before answering, for fresh information like news, scores, and prices.

### Image Generation (Free)
Ask Dex to "generate an image of..." and it creates one using Pollinations.ai — no API key, no cost, and it works instantly.

### Camera / Vision
Send a photo or use your webcam. Dex analyzes the image and answers questions about it using Llama 4 Scout (free via Groq).

### Text-to-Speech
Responses are spoken aloud as they stream in, using Microsoft Edge's free TTS engine (no API key required). The first sentence starts playing before the full response finishes generating.

### Voice Input
Click the mic and speak your question — it sends automatically once you stop talking. Works in Chrome and Safari.

### Personal Memory (Learning System)
Drop `.txt` files into `database/learning_data/` with any personal information you want Dex to know. They're read at startup and used as context when answering your questions.

### Session Persistence
Conversations are saved to disk, so your chat history survives a server restart.

### Multiple API Keys
Set `GROQ_API_KEY_2`, `GROQ_API_KEY_3`, etc. in `.env` for automatic fallback — if one key hits its rate limit, Dex switches to the next automatically.

---

## Setup

### Requirements

- Python 3.10 or newer
- A free [Groq API key](https://console.groq.com)
- *(Optional)* A free [Tavily API key](https://tavily.com) for web search

### Installation

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Create a `.env` file** in the project root:
   ```env
   GROQ_API_KEY=your_groq_key_here
   TAVILY_API_KEY=your_tavily_key_here

   # Optional
   ASSISTANT_NAME=Dex
   DEX_USER_TITLE=Sir
   DEX_OWNER_NAME=Your Name
   TTS_VOICE=en-GB-RyanNeural
   TTS_RATE=+22%
   ```

3. **Start the server**
   ```bash
   python run.py
   ```

4. **Open the UI** at [http://localhost:8000](http://localhost:8000)

---

## Project Structure

```
DEX/
├── frontend/                   # Web UI (HTML, CSS, JS — no build tools)
│   ├── index.html
│   ├── style.css
│   ├── script.js                # Chat, streaming, TTS player, voice input
│   └── orb.js                   # Animated WebGL orb (GLSL shaders)
│
├── app/                         # Backend (FastAPI)
│   ├── main.py                  # All API endpoints, streaming, TTS
│   ├── models.py                # Request/response data models
│   ├── services/
│   │   ├── chat_service.py      # Sessions, history, message flow
│   │   ├── groq_service.py      # General chat (Groq LLM + vector store)
│   │   ├── realtime_service.py  # Web search + Groq (Realtime mode)
│   │   ├── brain_service.py     # Two-stage intent classifier (Dex mode)
│   │   ├── vector_store.py      # FAISS index + local embeddings (memory)
│   │   ├── task_executor.py     # Image gen, YouTube, web open, etc.
│   │   ├── task_manager.py      # Background task queue and polling
│   │   └── vision_service.py    # Camera/image analysis (Llama 4 Scout)
│   └── utils/
│       ├── time_info.py         # Current time for the AI system prompt
│       ├── retry.py             # Retry wrapper for API calls
│       └── key_rotation.py      # Brain/chat use different API keys
│
├── database/                    # Created automatically on first run
│   ├── learning_data/           # Your .txt files (personal info for the AI)
│   ├── chats_data/               # Saved conversations (JSON)
│   └── vector_store/             # FAISS index files
│
├── config.py                    # All settings and system prompt
├── run.py                       # Start the server: python run.py
├── requirements.txt
└── .env                          # Your API keys (never commit this file)
```

---

## How It Works

### Dex Mode Flow
1. You send a message.
2. **Brain (8B model, ~200ms)** classifies it — general knowledge, web search, camera, or a task (image generation, opening an app, etc.).
3. The message is routed to the right handler.
4. **Chat (70B model)** generates the answer using Groq AI.
5. The answer streams back word by word.

### Realtime Mode Flow
1. You send a message.
2. **Query extraction (8B model, ~300ms)** turns your conversational message into a clean search query — e.g. "what about him?" → "Elon Musk latest news."
3. **Tavily search** fetches web results with an AI-synthesized answer.
4. The results are injected into the AI's prompt.
5. **Groq (70B)** answers using those results as its source.

### Memory / Context Flow
1. At startup, your `.txt` files and past conversations are embedded locally with a HuggingFace model.
2. For every message, the top 5 most relevant chunks are retrieved.
3. Those chunks are added to the AI's context, so it has access to your personal data.

---

## Configuration

### Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `GROQ_API_KEY` | Yes | — | Your primary Groq API key |
| `GROQ_API_KEY_2`, `_3`, ... | No | — | Extra keys for automatic fallback |
| `TAVILY_API_KEY` | No | — | Tavily key for web search |
| `GROQ_MODEL` | No | `llama-3.3-70b-versatile` | Main chat model |
| `ASSISTANT_NAME` | No | `Dex` | Name of the assistant |
| `DEX_USER_TITLE` | No | — | How the AI addresses you (e.g. "Sir") |
| `DEX_OWNER_NAME` | No | — | Your name, so the AI knows who it serves |
| `TTS_VOICE` | No | `en-GB-RyanNeural` | Text-to-speech voice |
| `TTS_RATE` | No | `+22%` | Speech speed |

> Run `edge-tts --list-voices` to see all available TTS voices.

---

## API Endpoints

| Endpoint | Description |
|---|---|
| `POST /chat/stream` | General mode — streaming response |
| `POST /chat/realtime/stream` | Realtime mode — web search + streaming |
| `POST /chat/dex/stream` | Dex mode — auto-routes, streaming |
| `POST /chat` | General mode — non-streaming |
| `POST /chat/realtime` | Realtime mode — non-streaming |
| `GET /chat/history/{session_id}` | Get full chat history for a session |
| `POST /tts` | Generate speech audio for any text |
| `GET /health` | Check server and service status |

**Request format** (all chat endpoints):
```json
{
  "message": "What is the weather like?",
  "session_id": "optional-existing-session-id",
  "tts": true
}
```

---

## Troubleshooting

**Server won't start**
- Make sure `GROQ_API_KEY` is set in `.env`.
- Re-run `pip install -r requirements.txt`.
- Make sure port 8000 is free.

**Realtime mode gives bad answers**
- Check that `TAVILY_API_KEY` is set in `.env`.
- Look for `[TAVILY]` lines in the server logs to confirm search is working.

**TTS not working**
- Click the speaker icon to enable it *before* sending a message.
- On iPhone, you must tap the speaker icon first (a browser security requirement).

**Image generation not working**
- Make sure the server is running and reachable at http://localhost:8000.
- Images are generated by Pollinations.ai, which requires an internet connection.

**Vector store errors**
- Delete the `database/vector_store/` folder and restart — it rebuilds automatically.

**AI is slow**
- This is usually a Groq rate limit. Add more API keys (`GROQ_API_KEY_2`, etc.) for automatic fallback.

---

## Technologies

| Technology | Purpose |
|---|---|
| Groq AI (Llama 3.3 70B) | Main AI responses |
| Groq AI (Llama 3.1 8B) | Fast intent classification |
| Groq AI (Llama 4 Scout) | Image/camera analysis (vision) |
| Tavily | Web search for Realtime mode |
| Pollinations.ai | Free image generation |
| FAISS | Local vector search (memory) |
| HuggingFace sentence-transformers | Local text embeddings |
| edge-tts | Free text-to-speech |
| FastAPI | Backend web framework |
| LangChain | LLM orchestration |
| WebGL / GLSL | Animated orb in the UI |

---

<p align="center">
  <code>python run.py</code> → <a href="http://localhost:8000">http://localhost:8000</a>
</p>
