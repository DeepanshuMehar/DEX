"""
 D.E.X MAIN API
 ====================
 
 This module defines the FastAPI appliocation and all HTTP endpoints. It is
 designed for single-user use: one person runs one server (e.g. python run.py)
 amd ises ot as tjeor personal D.E.X backend. Many People can each run 
 their own copy of this code on their own machine.
 
 ENDPOINTS:
    GET  /                        - Returns API name and list of endpoints.
    GET  /health                  - Returns status of all services (for monitoring).
    POST /chat                    - General chat: pure LLM, no web search. Uses learning data
                                    and past chats via vector-store retrieval only.
    POST /chat/realtime           - Realtime chat: runs tavily web search first. then
                                    sends results + context to Groq. Same session as /chat.
    GET  /chat/history/{id}       - Returns all message for session(general + realtime).

SESSION:
    Both /chat and /chat/realtime use the same session_id. IF you omit session_id,
    the server generates a UUID and returns it; send it back on the next request
    to continue the conversation. Sessions are saved to disk and survive restarts.
   
STARTUP:
    On startup, the lifespan function builds the vector store from learning_data/*.txt
    and chat_data/*.json, then creates Groq, Realtime. and Chat services. On shutdown,
    it saves all in-memory session to disk.
"""

from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from contextlib import asynccontextmanager
import uvicorn
import logging
import json
import time
import re
import base64
import asyncio
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
import edge_tts
from app.models import ChatRequest, ChatResponse, TTSRequest

# User-friendly message when Groq rate limit (daily token quota) is exceeded.
RATE_LIMIT_MESSAGE = (
    "You've reached your daily API limit for this assistant. "
    "Your credits will reset in a few hours, or you can upgrade your plan for more."
    "Please try again later."
)


def _is_rate_limit_error(exc: Exception) -> bool:
    """ True if the exception is a Groq rate limit (429 / token per day)."""
    msg = str(exc).lower()
    return "429" in str(exc) or "rate limit" in msg or "token per day" in msg


from app.services.vector_store import VectorStoreService
from app.services.groq_service import GroqService, AllGroqApisFailedError
from app.services.realtime_service import RealtimeGroqService
from app.services.chat_service import ChatService
from app.services.brain_service import BrainService
from app.services.task_executor import TaskExecutor
from app.services.vision_service import VisionService
from app.services.task_manager import TaskManager    
from config import (
    VECTOR_STORE_DIR, GROQ_API_KEYS, GROQ_MODEL, TAVILY_API_KEY,
    EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP, MAX_CHAT_HISTORY_TURNS,
    ASSISTANT_NAME, TTS_VOICE, TTS_RATE,
)

# --------------------------------------------------------------------------------
# LOGGING 
# --------------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger("D.E.X")


# --------------------------------------------------------------------------------
# GLOBAL SERVICE REFERENCES
# --------------------------------------------------------------------------------
# Set during startup (lifespan) and used by all route handlers.
# Stored as globals so async endpoints can access the same services the same service instances.
vector_store_service: VectorStoreService = None
groq_service: GroqService = None
realtime_service: RealtimeGroqService = None
chat_service: ChatService = None
brain_service: BrainService = None
task_executor: TaskExecutor = None
task_manager: TaskManager = None
vision_service: VisionService = None
chat_service: ChatService = None


def print_title():
    """Print the D.E.X ASCII art title."""
    title = """

╔══════════════════════════════════════════════════════════╗
║                                                          ║
║          ██████╗     ███████╗    ██╗  ██╗                ║
║          ██╔══██╗    ██╔════╝    ╚██╗██╔╝                ║
║          ██║  ██║    █████╗       ╚███╔╝                 ║
║          ██║  ██║    ██╔══╝       ██╔██╗                 ║
║          ██████╔╝    ███████╗    ██╔╝ ██╗                ║
║          ╚═════╝     ╚══════╝    ╚═╝  ╚═╝                ║
║                                                          ║
║              Digital Entity eXperience                   ║
║                                                          ║
╚══════════════════════════════════════════════════════════╝
    """

    print(title)

# --------------------------------------------------------------------------------
# LIFESPAN (STARTUP / SHUTDOWN)
# --------------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager - handles startup and shutdown.

    This function manages the application's lifecycle:
    - STARTUP: Initializes all services in the correct order
        1. VectorStoreService: Creates FAISS index from learning data and chat history
        2. GroqService: Sets up general chat AI service
        3. RealtimeGroqService: Sets up realtime chat with Tavily search
        4. ChatService: Manages chat sessions and conversations
    - RUNTIME: Application runs normally
    - SHUTDOWN: Saves all active chat sessions to disk

    The services are initialized in this specific order because:
    - VectorStoreService must be created first (used by GroqService)
    - GroqService must be created before RealtimeGroqService (it inherits from it)
    - ChatService needs both GroqService and RealtimeGroqService

    All services are stored as global variables so they can be accessed by API endpoints. 
    """
    global vector_store_service,groq_service,realtime_service,chat_service
    global brain_service,task_executor,task_manager,vision_service
    print_title()
    logger.info("=" * 60)
    logger.info("D.E.X - Starting Up...")
    logger.info("=" * 60)
    logger.info("[CONFIG] Assistant name: %s", ASSISTANT_NAME)
    logger.info("[CONFIG] Groq model: %s", GROQ_MODEL)
    logger.info("[CONFIG] Groq API keys loaded: %d", len(GROQ_API_KEYS))
    logger.info("[CONFIG] Tavily API key: %s", "configured" if TAVILY_API_KEY else "NOT SET")
    logger.info("[CONFIG] Image generation: Pollinations.ai (free, no API key)")
    logger.info("[CONFIG] Embedding model: %s", EMBEDDING_MODEL)
    logger.info("[CONFIG] Chunk size: %d | Overlap: %d | Max history turns: %d",
                CHUNK_SIZE, CHUNK_OVERLAP, MAX_CHAT_HISTORY_TURNS)
    
    try:
        # Initialize vector store service
        logger.info("Initializing vector store service...")
        t0 = time.perf_counter()
        vector_store_service = VectorStoreService()
        vector_store_service.create_vector_store()
        logger.info("[TIMING] startup_vector_store: %.3fs", time.perf_counter() - t0)

        # Initialize Groq service (general chat)
        logger.info("Initializing Groq service (general queries)...")
        groq_service = GroqService(vector_store_service)
        logger.info("Groq service initialized successfully")

        # Initialize Realtime Groq service (with Tavily search)
        logger.info("Initializing Realtime Groq service (with Tavily search)...")
        realtime_service = RealtimeGroqService(vector_store_service)
        logger.info("Realtime Groq service initialized successfully")
        
        logger.info("Initializing Brain service (Groq query classification)...")
        brain_service = BrainService(groq_service=groq_service)
        logger.info("Brain service initialized successfully")
        logger.info("Initializing Task executor...")
        task_executor = TaskExecutor(groq_service=groq_service)
        logger.info("Task executor initialized successfully")
        logger.info("Initializing Background task manager...")
        task_manager = TaskManager(task_executor=task_executor)
        logger.info("Background task manager initialized successfully")
        logger.info("Initializing Vision service (Groq)...")
        vision_service = VisionService()
        logger.info("Vision service initialized successfully")

        # Initialize chat service
        logger.info("Initializing chat service...")
        chat_service = ChatService(
            groq_service, realtime_service, brain_service,
            task_executor=task_executor,
            vision_service=vision_service,
            task_manager=task_manager,
        )
        logger.info("Chat service initialized successfully")

        # Startup complete
        logger.info("=" * 60)
        logger.info("Service Status:")
        logger.info("   - Vector Store: Ready")
        logger.info("   - Groq AI (General): Ready")
        logger.info("   - Groq AI (Realtime): Ready")
        logger.info("   - Brain (Unified Decision): Ready")
        logger.info("   - Task Executor: Ready")
        logger.info("   - Background Task Manager: Ready")
        logger.info("   - Vision (Groq): Ready")
        logger.info("   - Chat Service: Ready")
        logger.info("=" * 60)
        logger.info("D.E.X is online and ready!")
        logger.info("API: http://localhost:8000")
        logger.info("Docs: http://localhost:8000/docs")
        logger.info("Frontend: http://localhost:8000/app/ (open in browser)")
        logger.info("=" * 60)

        yield
        
        # Shutdown: Save active sessions
        logger.info("\nShutting down D.E.X...")
        _tts_pool.shutdown(wait=True)
       
        if task_manager:
            task_manager.shutdown()
            
        if chat_service:
            for session_id in list(chat_service.sessions.keys()):
                chat_service.save_chat_session(session_id)
        
        logger.info("All sessions saved. Goodbye!")

    except Exception as e:
        logger.error(f"Fatal error during startup: {e}", exc_info=True)
        raise
    
#--------------------------------------------------------------------------------
# FASTAPI APP AND CORS
# -------------------------------------------------------------------------------
# lifespan runs once at startup(build services) and once at shutdown(save session).
app = FastAPI(
    title="D.E.X API",
    description="Digital Entity eXperience",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None
)

# Allow any origin so a frontend on another port or device can call this API without CORS errors.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class TimingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed = time.perf_counter() - t0
        path = request.url.path
        logger.info("[REQUEST] %s %s ->%s (%.3fs)", request.method, path, response.status_code, elapsed)
        return response

app.add_middleware(TimingMiddleware)

# =================================================================================
# API ENDPOINTS
# =================================================================================

@app.get("/api")
async def api_info():

    return {
        "message": "D.E.X API",
        "endpoints": {
            "/chat": "General chat (non-streaming)",
            "/chat/stream": "General chat (streaming chunks)",
            "/chat/realtime": "Realtime chat (non-streaming)",
            "/chat/realtime/stream": "Realtime chat (streaming chunks)",
            "/chat/dex/stream": "Dex unified route (two-stage brain: classify + route + execute/stream)",
            "/chat/history/{session_id}": "Get chat history",
            "/tasks/{task_id}": "Get backgrouhd task status and result",
            "/health": "System health check",
            "/tts": "Text-to-speech (POST text, returns streamed MP3)"
        }
    }
    
@app.get("/health")
async def health():
    """Return 'healthy" and whether each service (vector_store, groq, realtime, chat) is initialized."""
    
    try:
        return{
            "status": "healthy",
            "vector_store": vector_store_service is not None,
            "groq_service": groq_service is not None,
            "realtime_service": realtime_service is not None,
            "brain_service": brain_service is not None,
            "task_executor": task_executor is not None,
            "task_manager": task_manager is not None,
            "vision_service": vision_service is not None,
            "chat_service": chat_service is not None
            }
    except Exception as e:
        logger.warning("[API /health] Error: %s", e)
        return {"status": "degraded","error": str(e)}
    
    
@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """ 
    General chat endpoint - send a message to D.E.X.

    This endpoint uses the general chatbot mode which does NOT perform web searches.
    It's perfect for:
    - Conversational questions
    - Historical information
    - General knowledge queries
    - Questions that don't require current/realtime information

    HOW IT WORKS:
    1. Receives user message and optional session_id
    2. Gets or creates a chat session
    3. Processes message through GroqService (pure LLM, no web search)
    4. Retrieves context from user data files and past conversations
    5. Generates response using Groq AI
    6. Saves session to disk
    7. Returns response and session_id

    SESSION MANAGEMENT:
    - If session_id is NOT provided: Server generates a new UUID (server-managed)
    - If session_id IS provided: Server uses it (loads from disk if exists, creates new if not)
    - Use the SAME session_id with /chat/realtime to seamlessly switch between modes
    - Sessions persist across server restarts (loaded from disk)

    REQUEST BODY:
    {
        "message": "What is Python?",
        "session_id": "optional-session-id"
    }
    
    RESPONSE :
    {
        "response": "Python is a high-level programming language...",
        "session_id": "session-id-here"
    }
    """
    if not chat_service:
        raise HTTPException(status_code=503, detail="Chat service not initialized")
    
    try:
        # Get existing session or create a new one (and optionally load from disk).
        session_id = chat_service.get_or_create_session(request.session_id)
        # Process with general chat: no web search; context comes from vector store only.
        response_text = chat_service.process_message(session_id, request.message)
        # Save session to disk so it survives restart and can be used by the vector store later.
        chat_service.save_chat_session(session_id)
        logger.info("[API /chat] Done | session_id=%s | response_len=%d", session_id[:12], len(response_text))
        return ChatResponse(response=response_text, session_id=session_id)
    
    except ValueError as e:
        # Invalid session_id (e.g. path traversal " .. " or too long).
        logger.warning(f"Invalid session_id: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    
    except AllGroqApisFailedError as e:
        logger.error("[API /chat] All Groq APIs failed: %s", e)
        raise HTTPException(status_code=503, detail=str(e))
    
    except Exception as e:
        if _is_rate_limit_error(e):
            logger.warning(f"Rate limit hit: {e}")
            raise HTTPException(status_code=429, detail=RATE_LIMIT_MESSAGE)
        logger.error(f"Error processing chat: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error processing chat: {str(e)}")

_SPLIT_RE = re.compile(r"(?<=[.!?,;:])\s+")
_MIN_WORDS_FIRST = 2
_MIN_WORDS = 3
_MERGE_IF_WORDS = 2
_TTS_BUFFER_TIMEOUT = 2.0
_TTS_BUFFER_MIN_WORDS = 4
_ABBREV_HOLD_RE = re.compile(r"^(?:Dr|Mr|Mrs|Ms|Prof|Sr|Jr|St|Vs|Etc)\.$", re.IGNORECASE)

def _should_hold_sentence_for_continuation(sent: str) -> bool:
    
    t = sent.strip()
    
    if not t.endswith("."):
        return False
    
    words = t.split()
    
    if len(words) != 1:
        return False
    
    return bool(_ABBREV_HOLD_RE.match(words[0]))

def _split_sentences(buf: str):

    parts = _SPLIT_RE.split(buf)

    if len(parts) <= 1:
        return [], buf

    raw = [p.strip() for p in parts[:-1] if p.strip()]
    sentences, pending = [], ""

    for s in raw:
        if pending:
            s = (pending + " " + s).strip()
            pending = ""
        min_req =_MIN_WORDS_FIRST if not sentences else _MIN_WORDS
        if len(s.split()) < min_req:
            pending = s
            continue
        sentences.append(s)
    remaining = (pending +" "+ parts[-1].strip()).strip() if pending else parts[-1].strip()
    return sentences, remaining

def _merge_short(sentences):
    if not sentences:
        return []
    merged, i = [], 0
    while i < len(sentences):
        cur = sentences [i]
        j = i + 1
        while j < len(sentences) and len(sentences[j].split()) <= _MERGE_IF_WORDS:
            cur = (cur + " " + sentences[j]).strip()
            j += 1
        merged.append(cur)
        i = j
    return merged

def _generate_tts_sync(text: str, voice: str, rate: str) -> bytes:
    async def _inner():
        communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
        parts = []
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                parts.append(chunk["data"])
        return b"".join(parts)
    return asyncio.run(_inner())

_tts_pool = ThreadPoolExecutor(max_workers=4)

def _stream_generator(session_id: str, chunk_iter, is_realtime: bool, tts_enabled: bool = False):
    yield f"data: {json.dumps({'session_id': session_id, 'chunk':'', 'done': False})}\n\n"

    buffer = ""
    held = None
    is_first = True
    audio_queue = []
    last_submit_time = time.perf_counter()
    def _submit(text):
        nonlocal last_submit_time
        if not text or not text.strip():
            return
        
        audio_queue.append((_tts_pool.submit(_generate_tts_sync, text, TTS_VOICE, TTS_RATE), text))
        last_submit_time = time.perf_counter()
        
    def _drain_ready():
        events = []
        while audio_queue and audio_queue[0][0].done():
            fut, sent = audio_queue.pop(0)
            try:
                audio = fut.result()
                b64 = base64.b64encode(audio).decode("ascii")
                events.append(f"data: {json.dumps({'audio': b64, 'sentence': sent})}\n\n")
            except Exception as exc:
                logger.warning("[TTS-INLINE] Failed for '%s' : %s", sent[:40], exc)
        return events
    def _yield_completed_audio():
        
        if tts_enabled:
            return
        
        for ev in _drain_ready():
            yield ev
            
    try:

        for chunk in chunk_iter:

            if isinstance(chunk, dict) and "_activity" in chunk:
                yield f"data: {json.dumps({'activity': chunk['_activity']})}\n\n"
                yield from _yield_completed_audio()
                continue

            if isinstance(chunk, dict) and "_search_results" in chunk:
                yield f"data: {json.dumps({'search_results': chunk['_search_results']})}\n\n"
                yield from _yield_completed_audio()
                continue

            if isinstance(chunk, dict) and "_actions" in chunk:
                yield f"data: {json.dumps({'actions': chunk['_actions']})} \n\n"
                yield from _yield_completed_audio()
                continue

            if isinstance(chunk, dict) and "_background_tasks" in chunk:
                yield f"data: {json.dumps({'background_tasks': chunk['_background_tasks']})}\n\n"
                yield from _yield_completed_audio()
                continue

            if not chunk:
                yield from _yield_completed_audio()
                continue

            yield f"data: {json.dumps({'chunk': chunk, 'done': False})}\n\n"

            if not tts_enabled:
                continue

            for ev in _drain_ready():
                yield ev
            buffer += chunk
            sentences, buffer = _split_sentences(buffer)
            sentences = _merge_short(sentences)
            
            if held and sentences and len(sentences[0].split()) <= _MERGE_IF_WORDS:
                held = (held +"" + sentences[0]).strip()
                sentences = sentences [1:]

            for i, sent in enumerate(sentences):

                min_w =_MIN_WORDS_FIRST if is_first else _MIN_WORDS

                if len(sent.split()) < min_w:
                    continue

                is_last = (i == len(sentences) - 1)

                if held:
                    _submit(held)
                    held = None
                    is_first = False
                
                if is_last:
                    held = sent
                
                else:
                    _submit(sent)
                    is_first = False
                    
            if buffer and len(buffer.split()) >= _TTS_BUFFER_MIN_WORDS:
                if time.perf_counter() - last_submit_time > _TTS_BUFFER_TIMEOUT:
                    if held:
                        _submit(held)
                        held = None
                        is_first = False      
                    _submit(buffer.strip())
                    buffer = ""
                    is_first = False
            yield from _yield_completed_audio()
            
    except Exception as e:
        for fut, _ in audio_queue:
            fut.cancel()

        yield f"data: {json.dumps({'chunk': '', 'done': True, 'error': str(e)})}\n\n"
        return    
    
    if tts_enabled:
        remaining = buffer.strip()

        if held:

            if remaining and len(remaining.split()) <= _MERGE_IF_WORDS:
                _submit((held + " " + remaining).strip())

            else:
                _submit(held)

                if remaining:
                    _submit(remaining)

        elif remaining:
            _submit(remaining)
            
        for fut, sent in audio_queue:

            try:
            
                audio = fut.result(timeout=15)
                b64 = base64.b64encode(audio).decode("ascii")
                yield f"data: {json.dumps({'audio': b64, 'sentence': sent})}\n\n"

            except FuturesTimeoutError:
                logger.warning("[TTS-INLINE] Timeout for '%s' (15s)", (sent or "")[:40])
            
            except Exception as exc:
                logger.warning("[TTS-INLINE] Failed for '%s': %s", (sent or "")[:40], exc)
            
    yield f"data: {json.dumps({'chunk': '', 'done': True, 'session_id': session_id})}\n\n"

@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):

    if not chat_service:
        raise HTTPException(status_code=503, detail="Chat service not initialized")
    logger.info("[API /chat/stream] Incoming | session_id=%s | message_len=%d | message=%.100s",
                request.session_id or "new", len(request.message), request.message)

    try:
        session_id = chat_service.get_or_create_session(request.session_id)
        chunk_iter = chat_service.process_message_stream(session_id, request.message)
        return StreamingResponse(
                _stream_generator(session_id, chunk_iter, is_realtime=False, tts_enabled=request.tts),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    except AllGroqApisFailedError as e:
        raise HTTPException(status_code=503, detail=str(e))

    except Exception as e:

        if _is_rate_limit_error(e):
            raise HTTPException(status_code=429, detail=RATE_LIMIT_MESSAGE)

        logger.error("[API /chat/stream] Error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat/realtime", response_model=ChatResponse)
async def chat_realtime(request: ChatRequest):
    """ 
    Realtime chat endpoint - send a message to D.E.X with Tavily web search.

    This endpoint uses the realtime chatbot mode which performs web searches via Tavily
    before generating a response. It's perfect for:
    - Current events and news
    - Recent information
    - Questions requiring up-to-date data
    - Anything that needs internet access
    
    HOW IT WORKS:
    1. Receives user message and optional session_id
    2. Gets or creates a chat session (SAME as /chat endpoint)
    3. Searches Tavily for real-time information (fast, AI-optimized, English-only)
    4. Retrieves context from user data files and past conversations
    5. Combines search results with context
    6. Generates response using Groq AI with all available information
    7. Saves session to disk
    8. Returns response and session_id
    
    IMPORTANT: This uses the SAME chat session as /chat endpoint.
    - You can use the same session id for both endpoints
    - This allows seamless switching between general and realtime modes
    - Conversation history is shared between both modes
    - Example: Ask a general guestion, then ask a realtime question, then another general question
    - All in the same conversation context

    SESSION MANAGEMENT:
    - Same as /chat endpoint - sessions are shared
    - If session id is NOT provided: Server generates a new UUID
    - If session id IS provided: Server uses it (loads from disk if exists)

    REQUEST BODY:
    {
        "message": "What's the latest AI news?"
        "session id": "optional-session-id"
    }
    
    RESPONSE:
    {
        "response": "Based on recent search results.
        "session id": "session-id-here"
    }
    
    NOTE: Requires TAVILY APT KEY to be set in env file. If not set, realtime mode
    will not be available and will return a 503 error.
    """
    if not chat_service:
        raise HTTPException(status_code=503, detail="Chat service not initialized")

    if not realtime_service:
        raise HTTPException(status_code=503, detail="Realtime service not initialized")

    logger.info("[API /chat/realtime] Incoming | session_id=%s | message_len=%d | message=%.100s",
                request.session_id or "new", len(request.message), request.message)
    
    try:
        session_id = chat_service.get_or_create_session(request.session_id)
        response_text = chat_service.process_realtime_message(session_id, request.message)
        chat_service.save_chat_session(session_id)
        logger.info("[API /chat/realtime] Done | session_id=%s | response_len=%d", session_id[:12], len(response_text))
        return ChatResponse(response=response_text, session_id=session_id)
    except ValueError as e:
        logger.warning(f"Invalid session_id: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    
    except AllGroqApisFailedError as e:
        logger.error("[API /chat/realtime] All Groq APIs failed: %s", e)
        raise HTTPException(status_code=503, detail=str(e))
    
    except Exception as e:
        
        if _is_rate_limit_error(e):
            logger.warning("[API /chat/realtime] Rate limit hit: %s", e)
            raise HTTPException(status_code=429, detail=RATE_LIMIT_MESSAGE)

        logger.error("[API /chat/realtime] Error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error processing chat: {str(e)}")

@app.post("/chat/realtime/stream")
async def chat_realtime_stream(request: ChatRequest):

    if not chat_service or not realtime_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    logger.info("[API /chat/realtime/stream] Incoming | session_id=%s | message_len=%d | message=%.100s",
                request.session_id or "new", len(request.message), request.message)

    try:

        session_id = chat_service.get_or_create_session(request.session_id)
        chunk_iter = chat_service.process_realtime_message_stream(session_id, request.message)
        return StreamingResponse(
            _stream_generator(session_id, chunk_iter, is_realtime=True, tts_enabled=request.tts),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    except AllGroqApisFailedError as e:
        raise HTTPException(status_code=503, detail=str(e))

    except Exception as e:

        if _is_rate_limit_error(e):
            raise HTTPException(status_code=429, detail=RATE_LIMIT_MESSAGE)

        logger.error("[API /chat/realtime/stream] Error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat/dex/stream")

async def chat_dex_stream(request: ChatRequest):
    if not chat_service:
        raise HTTPException(status_code=503, detail="Service not initialized")
    logger.info(
        "[API /chat/dex/stream] Incoming | session_id=%s | message_len=%d | img=%s | message=%.100s",
        request.session_id or "new",
        len(request.message),
        "yes" if request.imgbase64 else "no",
        request.message,
    )

    try:
        session_id = chat_service.get_or_create_session(request.session_id)
        chunk_iter = chat_service.process_dex_message_stream(
            session_id,request.message, imgbase64=request.imgbase64
        )
        return StreamingResponse(
            _stream_generator(session_id, chunk_iter, is_realtime=True, tts_enabled=request.tts),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    except AllGroqApisFailedError as e:
        raise HTTPException(status_code=503, detail=str(e))

    except Exception as e:
        if _is_rate_limit_error(e):
            raise HTTPException(status_code=429, detail=RATE_LIMIT_MESSAGE)

        logger.error("[API /chat/dex/stream] Error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/tasks/{task_id}")
async def get_task_status(task_id: str):
    if not task_manager:
        raise HTTPException(status_code=503, detail="Task manager not initialized")

    if not task_id or len(task_id) > 32:
        raise HTTPException(status_code=400, detail="Invalid task_id")

    data = task_manager.get_serializable(task_id)

    if not data:
        raise HTTPException(status_code=404, detail="Task not found")

    return data

@app.get("/tasks/{task_id}/image")

async def get_task_image(task_id: str):
    if not task_manager:
        raise HTTPException(status_code=503, detail="Task manager not initialized")

    if not task_id or len(task_id) > 32:
        raise HTTPException(status_code=400, detail="Invalid task_id")

    entry = task_manager.get(task_id)

    if not entry:
        raise HTTPException(status_code=404, detail="Task not found")

    if entry.status != "completed" or not entry.image_bytes:
        raise HTTPException(status_code=404, detail="Image not ready")

    return Response(content=entry.image_bytes, media_type="image/png")

@app.get("/chat/history/{session_id}")
async def get_chat_history(session_id: str):
    """
    Get chat history for a specific session.

    This endpoint retrieves all messages from a chat session, including both
    general and realtime messages since they share the same session.

    HOW IT WORKS:
    1. Receives session id as URL parameter
    2. Retrieves all messages from that session
    3. Returns messages in chronological order

    RESPONSE:
    {
        session id": "session-id",
        "messages": [
            {"role": "user", "content": "Hello"l,
            {"role": "assistant", "content": "Good day. How may I assist you?"}
            ...
        ]
    }  
    
    NOTE: IF session doesn't exist, returns empty messages array.     
    """
    if not chat_service:
        raise HTTPException(status_code=503, detail="Chat service not initialized")

    try:
        # Returns in-memory messages for this session (empty if session not loaded).
        messages = chat_service.get_chat_history(session_id)
        return {
            "session_id": session_id,
            "messages": [{"role": msg.role, "content": msg.content} for msg in messages]
        }
    except Exception as e:
        logger.error(f"Error retrieving history: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error retrieving history: {str(e)}")

@app.post("/tts")
async def text_to_speech(request: TTSRequest):

    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text is required")

    async def generate():

        try:
            communicate = edge_tts.Communicate(text=text, voice=TTS_VOICE, rate=TTS_RATE)
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    yield chunk["data"]

        except Exception as e:
            logger.error("[TTS] Error generating speech: %s", e)

    return StreamingResponse(    
        generate(),
        media_type="audio/mpeg",
        headers={"Cache-Control": "no-cache"},
    )

_frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
if _frontend_dir.exists():
    app.mount("/app", StaticFiles(directory=str(_frontend_dir), html=True), name="frontend")

@app.get("/")
async def root_redirect():
    return RedirectResponse(url="/app/", status_code=302)

# -------------------------------------------------------------------------------
# STANDALONE RUN (python -m app.main)
# --------------------------------------------------------------------------------
def run():
    """Start the uvicorn server (same as run.py; used if someone does python -m app.main)."""
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
    
if __name__ == "__main__":
    run()
