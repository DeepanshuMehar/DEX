"""
GROQ SERVICE MODULE 
===================

This module handle general chat: no web search, only the Groq LLM plus context
from the vector store (learning data + past chats). Used by ChatService for
POST /chat.

MULTIPLE API KEYS (round-robin and fallback):
    - You can set multiple Grog API keys in .env: GROQ API KEY, GROQ API KEY 2,
      GROO API KEY 3,...(no limit).
    - Each request uses one key in rotation: 1st request - 1st key, 2nd request -
      2nd key, 3rd request - 3rd key, then back to 1st key, and so on. Every key
      is used one-by-one so usage is spread across keys.
    - The round-robin counter is shared across all instances (GroqService and
      RealtimeGroqService), so both /chat and /chat/realtime endpoints use the
      same rotation sequence.
    - If the chosen key fails (rate limit 429 or any error), we try the next key,
      then the next, until one succeeds or all have been tried.
    - A11 API key usage is logged with masked keys (first 8 and last 4 chars visible)
      for security and debugging purposes.

FLOW:
  1. get_response(question, chat_history) is called.
  2. We ask the vector store for the top-k chunks most similar to the question (retrieval).
  3. We build a system message: DEX_SYSTEM_PROMPT + current time + retrieved context.
  4. We send to Groq using the next key in rotation (or fallback to next key on failure).
  5. We return the assistant's reply.

Context is only what we retrieve (no full dump of learning data), so token usage stays bounded.
"""

from typing import List, Optional, Iterator

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

import logging
import time

from app.services.vector_store import VectorStoreService
from app.utils.time_info import get_time_information
from app.utils.retry import with_retry
from config import (
    GROQ_API_KEYS,
    GROQ_MODEL,
    DEX_SYSTEM_PROMPT,
    GENERAL_CHAT_ADDENDUM
)


logger = logging.getLogger("D.E.X")

GROQ_REQUEST_TIMEOUT = 60

ALL_APIS_FAILED_MESSAGE = (
    "I'm unable to process your request at the moment. ALL API services are"
    "temporarily unavailable. Please try again in a few minutes."
)

class AllGroqApisFailedError(Exception):
    """ 
    Raised when every configured Groq API key has been tried and all failed.

    This is a custom exception so the API layer can catch it specifically and
    return a 503 Service Unavailable response (rather than a generic 500).
    The error message (ALL_APIS_FAILED_MESSAGE) is user-friendly and safe to
    display directly.

    USAGE IN THE API LAYER:
        try:
            response = groq_service.get_response(question, history)
        except AllGroqApisFailedError as e:
            return JSONResponse(status_code=503, content={"detail": str(e)})
    """
    pass

# =====================================================================================
# HELPER: ESCAPE CURLY BRACES FOR LANGCHAIN
# =====================================================================================
# LangChain prompt templates use {variable_name}. If learning data or chat 
# content contain{ or }, the template engine can break , Doubling the, 
# makes them literal in the final string

def escape_curly_braces(text: str) -> str:
    """
    Double every { and } so LangChain does not treat them as template variables.
    Learning data or chat content might contain { or }; without escaping, invoke() can fail.
    """
    if not text:
        return text
    return text.replace("{", "{{").replace("}", "}}")

_REPEAT_WINDOW = 100
_REPEAT_THRESHOLD = 3
_REPEAT_CHECK_INTERVAL = 200

def _detect_repetition_loop(text: str) -> bool:

    if len(text) < _REPEAT_WINDOW * _REPEAT_THRESHOLD:
        return False

    phrase = text[ -_REPEAT_WINDOW: ]
    return text.count(phrase) >= _REPEAT_THRESHOLD

def _truncate_at_repetition(text: str) -> str:

    if len(text) < _REPEAT_WINDOW * _REPEAT_THRESHOLD:
        return text

    phrase = text[ -_REPEAT_WINDOW: ]
    if text.count(phrase) < _REPEAT_THRESHOLD:
        return text

    first = text.find(phrase)
    second = text.find(phrase, first + 1)

    if second > first:
        return text[:second].rstrip()
    return text

def _is_rate_limit_error(exc: BaseException) -> bool:
    """ 
    Return True if the exception indicates a Groq rate ;o,ot (e.g. 429, tokens per day).
    Used for logging; actual fallback tries the next key on any failure when multiple kleys exist.
    """
    msg = str(exc).lower()
    return "429" in str(exc) or "rate limit" in msg or "token per day" in msg

def _log_timing(label: str, elapsed: float, extra: str = ""):
    """ 
    Log timing in consistent format for performance monitoring.

    All timing logs use the [TIMING] prefix so they can be easily filtered
    with grep: `grep "[TIMING]" dex. log` shows all performance data.
    """
    msg = f"[TIMING] {label}: {elapsed:.3f}s"
    if extra:
        msg += f" ({extra})"
    logger.info(msg)

def _mask_api_key(key: str) -> str:
    """
    Mask an API key for safe logging. Shows first 8 and last 4 characters, masks the middle.
    Example: gsk_1234567890abcdef -> gsk_1234...cdef
    """

    if not key or len(key) <= 12:
        return "***masked***"
    return f"{key[:8]}...{key[-4:]}"

# =====================================================================================
# GROQ SERVICE CLASS
# =====================================================================================   

class GroqService:
    """
    General chat: retrieves context from the vector store and calls the Groq LLM.
    Supports multiple API keys: each request uses the next key in rotation (one-by-one),
    and if that key fails, the server tries the next key until one succeeds or all fail.

    ROUND-ROBIN BEHAVIOR:
    - Request 1 uses key 0 (first key)
    - Request 2 uses key 1 (second key)
    - Request 3 uses key 2 (third key)
    - After all keys are used, cycles back to key 0
    - If a key fails (rate limit, error), tries the next key in sequence
    - All requests share the same round-robin counter (class-level) 
    """
    
    # Class-level counter shared across all instances (GroqService and RealtimeGroqService)
    # This ensures round-robin works across both /chat and /chat/realtime endpoints

    def __init__(self, vector_store_service: VectorStoreService):
        """
        Create one Groq LLM client per API key and store the vector store for retrieval.
        self.llms[i] corresponds to GROQ_API_KEYS[i]; request N uses key at index (N % len(keys)).
        """
        if not GROQ_API_KEYS:
            raise ValueError(
              "No Groq API keys configuired. Set GROQ_API_KEY ( and optionally GROQ_API_KEY_2, GROQ_API_KEY_3, ...) in .env"
            )
        # One ChatGroq instance per key; each request will use one of these in rotation.
        self.llms = [
            ChatGroq(
              groq_api_key=key,
              model_name=GROQ_MODEL,
              temperature=0.5,
              max_tokens=1024,
              request_timeout=GROQ_REQUEST_TIMEOUT,
              model_kwargs={"frequency_penalty": 0.3}
            )
            for key in GROQ_API_KEYS
        ]
        
        self.vector_store_service = vector_store_service
        logger.info(f"Initialized GroqService with {len(GROQ_API_KEYS)} API key(s) (primary-first fallback)")
        
    def _invoke_llm(
        self,
        prompt: ChatPromptTemplate,
        messages: list,
        question: str,
        key_start_index: int = 0, 
    ) -> str:
        """ 
        Call the LLM using the next key in rotation; on failure, try the next key until one succeeds.

        - Round-robin: the request uses key at index (_shared_key_index % n), then we increment
            _shared_key_index so the next request uses the next key. All instances share the same counter.
        - Fallback: if the chosen key raises (e.g. 429 rate limit), we try the next key, then the next,
            until one returns successfully or we have tried all keys.
        Returns response. content. Raises if all keys fail.
        """ 
        n = len(self.llms)
        last_exc = None
        keys_tried = []
        
        for j in range(n):
            i = (key_start_index + j) % n
            keys_tried.append(i)
            masked_key = _mask_api_key(GROQ_API_KEYS[i])
            logger.info(f"Trying API key #{i + 1}/{n}: {masked_key}")
            
            def _invoke_with_key():
                chain = prompt | self.llms[i]
                return chain.invoke({"history": messages, "question": question})

            try:
                response = with_retry(
                    _invoke_with_key,
                    max_retries=2,
                    initial_delay=0.5,
                )

                if i > 0:
                    logger.info(f"Fallback successful: API key #{i + 1}/{n} succeded: {masked_key}")
                text = response.content
                
                if _detect_repetition_loop(text):
                    logger.warning("[INVOKE] Repetition loop detected - truncating response (%d chars)", len(text))
                    text = _truncate_at_repetition(text)
                return text
            
            except Exception as e:
                last_exc = e
                if _is_rate_limit_error(e):
                    logger.warning(f"API key #{i + 1}/{n} rate limited: {masked_key}")
                else:
                    logger.warning(f"API key #{i + 1}/{n} failed: {masked_key} - {str(e)[:100]}")
                if i < n - 1:
                    logger.info("Falling back to next API key...")
                    continue
                break
        
        masked_all = ", ".join([_mask_api_key(GROQ_API_KEYS[j]) for j in keys_tried])
        logger.error(f"All {n} API key(s) failed. Tried: {masked_all}")
        raise AllGroqApisFailedError(ALL_APIS_FAILED_MESSAGE) from last_exc
    
    def _stream_llm(
        self,
        prompt: ChatPromptTemplate,
        messages: list,
        question: str,
        key_start_index: int = 0, 
    ) -> Iterator[str]:
        """ 
        Stream the LLM response token-by-token using PRIMARY-FIRST fallback.

        HOW STREAMING DIFFERS FROM BLOCKING:
            - chain.stream() returns an iterator of chunk objects instead of one response.
            - Each chunk may have a .content attribute (str) or be a dict with "content".
            - We extract the text from each chunk and yield it to the caller.
            - We only get ONE attempt per key (no with_retry) because you can't
                "retry" a partially consumed stream - the LLM has already generated
                some tokens. If the stream breaks mid-way, we fall back to the next key
                and start fresh (the caller sees a clean stream from the new key).

        WHY NO with_retry FOR STREAMING:
            In blocking mode, a failed call is atomic - nothing was sent to the client.
            In streaming mode, we may have already yielded some chunks to the caller
            (which forwarded them to the client via SSE). If we retried, the client
            would receive the beginning of the response twice. So instead, we fail
            over to the next key and start a completely fresh stream.

        TIMING INSTRUMENTATION:
            - first_chunk: Time from request start to first token received. This is
                the user-perceived latency (Time To First Token / TTFT). For Groq,
                this is typically 200-500ms.
            - groq_stream_total: Total time from start to last token. Includes all
                token generation time. For a medium response, this is typically 2-8s.

        CHUNK FORMAT:
            LangChain's streaming chunks can come in two formats depending on the
            provider and version:
                1. Object with .content attribute (most common): chunk.content = "Hello"
                2. Dict with "content" key: chunk["content"] = "Hello"
            We handle both formats for robustness.

            Args:
                prompt: The compiled LangChain prompt template.
                messages: Chat history as LangChain message objects.
                question: The user's current question.

            Yields:
                Text chunks (str) as they arrive from the LLM.

            Raises:
                AllGrogApisFailedError: If every API key fails.
        """
        n = len(self.llms)
        last_exc = None
        
        for j in range(n):
            i = (key_start_index + j) % n
            masked_key = _mask_api_key(GROQ_API_KEYS[i])
            logger.info(f"Streaming with API key #{i + 1}/{n}: {masked_key}")
            
            try:
                chain = prompt | self.llms[i]
                chunk_count = 0
                first_chunk_time = None
                stream_start = time.perf_counter()
                accumulated = ""
                last_check_len = 0
                repetition_stopped = False
                
                for chunk in chain.stream({"history": messages, "question": question}):
                    content = ""
                    if hasattr(chunk, "content"):
                        content = chunk.content or ""
                    elif isinstance(chunk, dict) and "content" in chunk:
                        content = chunk.get("content", "") or ""

                    if isinstance(content, str) and content:
                        if first_chunk_time is None:
                            first_chunk_time = time.perf_counter() - stream_start
                            _log_timing("first_chunk", first_chunk_time)
                        chunk_count += 1
                        accumulated += content
                        
                        if len(accumulated) - last_check_len >= _REPEAT_CHECK_INTERVAL:
                            last_check_len = len(accumulated)

                            if _detect_repetition_loop(accumulated):
                                logger.warning("[STREAM] Repetition loop detected after %d chars - stopping", len(accumulated))
                                repetition_stopped = True
                                break

                        yield content
                        

                total_stream = time.perf_counter() - stream_start
                _log_timing("groq_stream_total", total_stream, f"chunks: {chunk_count}")
                
                if i > 0 and chunk_count > 0:
                    logger.info(f"Fallback succesful: API key #{i + 1}/{n} streamed: {masked_key}")        
                return
            except Exception as e:
                last_exc = e
                if _is_rate_limit_error(e):
                    logger.warning(f"API key #{i + 1}/{n} failed: {masked_key}")
                else:
                    logger.warning(f"API key #{i + 1}/{n} failed: {masked_key} - {str(e)[:100]}")     
                if i < n - 1:
                    logger.info(f"Falling back to next API key for stream...")
                    continue
                break
        
        logger.error(f"All {n} API key(s) failed during stream")
        raise AllGroqApisFailedError(ALL_APIS_FAILED_MESSAGE) from last_exc
            
    def _build_prompt_and_messages(
        self,
        question: str,
        chat_history: Optional[List[tuple]] = None,
        extra_system_parts: Optional[List[str]] = None,
        mode_addendum: str = "",
    ) -> tuple:
        """ 
        Retrieve context from the vector store and assemble the full LLM prompt.

        THIS IS WHERE THE MAGIC HAPPENS. The system message is built layer by layer:

        LAYER 1 - BASE PERSONALITY (DEX_SYSTEM_PROMPT):
                    The core personality and instructions for DEX. Defines tone, behavior,
                    and capabilities. Loaded from config.py. This is the "soul" of DEX -
                    it tells the LLM who it is, how it should behave, and what it can/can't do.

        LAYER 2 - CURRENT TIME:
                    "Current time and date: Saturday, February 21, 2026, 3:45 PM IST"
                    This lets the LLM give time-aware answers ("today", "this week", etc.).
                    Without this, the LLM has no idea what "today" means - it only knows
                    its training data cutoff date.

        LAYER 3 - VECTOR STORE CONTEXT (RAG - Retrieval-Augmented Generation):
                    We query the vector store for the k=10 most similar chunks to the user's
                    question. These chunks come from:
                    - Learning data files (PDFs, text files the user uploaded)
                    - Past chat sessions (saved JSON files)
                    The chunks are concatenated and injected into the system message as
                    "Relevant context from your learning data and past conversations:
                    This is what makes DEX personalized - it answers based on YOUR data.

        WHAT IS RAG?
        RAG stands for "Retrieval-Augmented Generation". Instead of relying
        solely on the LLM's training data, we RETRIEVE relevant documents
        first, then AUGMENT the prompt with them, so the LLM can GENERATE
        answers grounded in your actual data. This dramatically reduces
        hallucination and makes the LLM "know" things it was never trained on.

        WHY k=10: More chunks = more context for the LLM, but also more tokens
        (and cost). 10 is a good balance: enough to find relevant info, not so
        many that we flood the prompt with irrelevant content or hit token limits.

        LAYER 4 - EXTRA SYSTEM PARTS (optional):
                    Used by RealtimeGroqService to inject Tavily web search results. The
                    general chat path passes None here. This is the extension point that
                    makes the inheritance design work - the subclass doesn't need to
                    duplicate prompt assembly, it just passes extra content.

        LAYER 5 - MODE ADDENDUM:
                A role-specific instruction block. For general chat, it might say
                    "Answer based on your knowledge and the provided context." For realtime
                    chat, it says "Incorporate the web search results into your answer."
                    This steers the LLM's behavior based on which mode is active.
                    
        PROMPT TEMPLATE STRUCTURE:
        The final prompt template looks like:
        [system] <everything above, concatenated>
        [history] <MessagesPlaceholder - expands to HumanMessage/AIMessage pairs>
        [human] {question} <the current user question>

        This three-part structure (system + history > question) is the standard
        pattern for chat LLMs. The system message sets the rules, the history
        provides conversation context, and the human message is the current query.

        CHAT HISTORY CONVERSION:
            The chat_history comes in as [(user_text, ai_text), ... ] tuples from
                ChatService.format_history_for_llm(). We convert each tuple into a
            HumanMessage + AIMessage pair for LangChain's MessagesPlaceholder.
            This conversion is necessary because LangChain expects its own message
            types, not plain tuples.

        Args:
            question: The user's current question.
            chat_history: List of (user_text, assistant_text) tuples.
            extra_system_parts: Optional strings to append (e.g. search results).
            mode_addendum: Role-specific instructions (general vs realtime).

        Returns:
            (prompt, messages) where:
            - prompt: A ChatPromptTemplate ready to be piped into an LLM.
            - messages: List of HumanMessage/AIMessage for the history placeholder.
        """
        context = ""
        context_sources = []
        t0 = time.perf_counter()
        
        try:
            
            retriever = self.vector_store_service.get_retriever(k=10)
            context_docs = retriever.invoke(question)
            
            if context_docs:
                context = "\n".join([doc.page_content for doc in context_docs])
                logger.info("[CONTEXT] Retrieved %d chunks from sources: %s", len(context_docs), context_sources)
            else:
                logger.info("[CONTEXT] No relevant chunks found for query")
        except Exception as retrieval_err:
            logger.warning("Vector store retrieval failed, using empty context: %s", retrieval_err)
        finally:
            _log_timing("vector_db", time.perf_counter() - t0)
            
        time_info = get_time_information()
        system_message = DEX_SYSTEM_PROMPT
        
        system_message += f"\n\nCurrent time and date: {time_info}"
        
        if context:
            system_message += f"\n\nRelevant context from your learning data and past conversation:\n{escape_curly_braces(context)}"
        
        if extra_system_parts:
            system_message += "\n\n" + "\n\n".join(extra_system_parts)
            
        if mode_addendum:
            system_message += f"\n\n{mode_addendum}"

        prompt = ChatPromptTemplate.from_messages([
            ("system", system_message),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{question}"),
        ])
        
        messages = []
        if chat_history:
            for human_msg, ai_msg in chat_history:
                messages.append(HumanMessage(content=human_msg))
                messages.append(AIMessage(content=ai_msg))

        logger.info("[PROMPT] System message length: %d chars | History pairs: %d | Question: %.100s",
                    len(system_message), len(chat_history) if chat_history else 0, question)

        return prompt, messages

# PUBLIC API
            
    def get_response(
        self,
        question: str,
        chat_history: Optional[List[tuple]] = None,
        key_start_index: int = 0,
    ) -> str:
        """ 
        Return the assistant's reply for this question (general chat, no web search).
        Retrieves context from the vector store, builds the prompt, then calls _invoke_11m
        which uses the next API key in rotation and falls back to other keys on failure.
        """
        try:

            prompt, messages = self._build_prompt_and_messages(
                question, chat_history, mode_addendum=GENERAL_CHAT_ADDENDUM,
            )
            t0 = time.perf_counter()
            result = self._invoke_llm(prompt, messages, question)
            _log_timing("groq_api", time.perf_counter() - t0)
            logger.info("[RESPONSE] General chat | Length: %d chars | Preview: %.120s", len(result), result)
            return result
        except AllGroqApisFailedError:
            raise
        except Exception as e:
            raise Exception(f"Error getting response from Groq: {str(e)}") from e
        
    def stream_response(
        self,
        question: str,
        chat_history: Optional[List[tuple]] = None,
        key_start_index: int = 0, 
    ) -> Iterator[str]:
        """ 
        Stream the assistant's reply token-by-token for general chat (no web search).

        Same as get_response but uses _stream_llm instead of _invoke_11m.
        Returns a generator that yields text chunks as the LLM produces them.

        This is used by ChatService.process_message_stream to implement
        Server-Sent Events (SSE) for real-time typing effect in the UI.

        GENERATOR DELEGATION (yield from):
        yield from self._stream_llm(...) delegates the entire generator to
        _stream_llm. Every chunk that _stream_llm yields is automatically
        yielded by this method. This is cleaner than a manual for loop:
        for chunk in self._stream_llm(...):
        yield chunk
        Both are equivalent, but yield from is the Pythonic way.
        """
        try:
            prompt, messages = self._build_prompt_and_messages(
                question, chat_history, mode_addendum=GENERAL_CHAT_ADDENDUM,
            )
            yield {"_activity": {"event": "context_retrieved", "message": "Retrieved relevant context from knowledge base"}}
            yield from self._stream_llm(prompt, messages, question, key_start_index=key_start_index)

        except AllGroqApisFailedError:
            raise

        except Exception as e:
            raise Exception(f"Error streaming response from Groq: {str(e)}") from e
                    


























