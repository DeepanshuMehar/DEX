""" 
DATA MODELS MODULE
==================

This file defines the Pydantic models used for API requests, responses, and
internal chat storage. FastAPI uses these to validate incoming JSON and to
serialize responses; the chat service uses them when saving/loading sessions.

MODELS:
    ChatRequest - Body of POST /chat and POST /chat/realtime (message + optional session id).
    ChatResponse - Body returned by both chat endpoints (response text + session id).
    ChatMessage - One message in a conversation (role + content). Used inside ChatHistory.
    ChatHistory - Full conversation: session id + list of ChatMessage. Used when saving to disk.
"""

from pydantic import BaseModel, Field
from typing import List, Optional


# =================================================================================
# MESSAGE AND REQUEST/RESPONSE MODELS
# =================================================================================

class ChatMessage(BaseModel):
    """ 
    A single message in a conversation (user or assistant).

    Stored in order inside a session. No timestamp; order defines chronology.
    """
    role: str       # Either "user" (human) or "assistant" (Dex).   
    content: str    # The message text.


class ChatRequest(BaseModel):
    """ 
    Request body for POST /chat and POST /chat/realtime.

    - message: Required. The user's question or message. Must be 1-32 000 characters
      (validated by Pydantic; empty or too long returns 422).
    - session id: Optional. If omitted, the server creates a new session and returns
      its ID. If provided, the server uses it (and loads from disk if that session exists).
    """
    #means required; min/max length prevent empty input and token overflow.
    message: str = Field(..., min_length=1, max_length=32_000)
    session_id: Optional[str] = None
    imgbase64: Optional[str] = None
    tts: bool = False


class ChatResponse(BaseModel):
    """

    Response body for POST /chat and POST /chat/realtime.

    - response: The assistant's reply text.
    - session id: The session this message belongs to; send it on the next request to continue.
    """
    response: str
    session_id: str
    
class ChatHistory(BaseModel):
    """
    Internal model for a full conversation: session id plus ordered list of messages.

    Used when saving a session to disk (chat_service serializes this to JSON).
    """
    session_id: str
    messages: List[ChatMessage]

class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)