
"""
API routes for the Multi-Agent RAG system.
Includes standard chat endpoint and SSE streaming endpoint.
"""

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, HTTPException, status

from src.models.schemas import Query, AgentResponse, EmbedRequest, EmbedResponse, MarketAskRequest, ChatSessionRequest, ChatMessageRequest
from src.core.orchestrator import GatewayOrchestrator
from src.api.streaming import create_sse_stream
from src.core.embeddings import NVIDIAEmbeddings

logger = logging.getLogger(__name__)

# Create router with versioned prefix
router = APIRouter(prefix="/v1", tags=["RAG Pipeline"])

# Global orchestrator instance (set in main.py)
_orchestrator: Optional[GatewayOrchestrator] = None

# Global embeddings client (set in main.py)
_embeddings: Optional[NVIDIAEmbeddings] = None


def set_embeddings(emb: NVIDIAEmbeddings) -> None:
    """Dependency injection: set the shared cloud embeddings client (called once at startup)."""
    global _embeddings
    _embeddings = emb


# Global Market RAG instance (set in main.py)
_market_rag = None
_smart_ask = None
_chat_store = None

# Global Uploads instances (set in main.py) - attached files in chat messages.
_upload_store = None


def set_upload_store(store) -> None:
    """Inject the uploaded-files registry (used for chat attachments)."""
    global _upload_store
    _upload_store = store


def set_chat_store(store) -> None:
    """Inject the persistent chat store (sessions, messages, user memory)."""
    global _chat_store
    _chat_store = store


def set_smart_ask(smart) -> None:
    """Inject the SmartAsk router layer (built in main.py)."""
    global _smart_ask
    _smart_ask = smart


def get_upload_store():
    """Uploads registry (None when uploads are not initialized)."""
    return _upload_store


def _auto_extract_note(attachment: dict) -> str:
    """
    Run the ATS tool's extraction for a freshly attached file (best effort).

    Returns a short note for the AI context describing what was extracted;
    empty string when the tools package is unavailable or extraction failed -
    chat must never break because of this.
    """
    try:
        from src.tools.ats.ats_tool import auto_extract_for_attachment, \
            profile_context_note

        info = auto_extract_for_attachment(attachment)
        if not info:
            return ""
        summary = (info.get("summary") or "").strip()
        if info.get("kind") == "resume" and info.get("structured"):
            note = profile_context_note(info["structured"],
                                        attachment.get("filename") or "")
            if note:
                return f"{note} Summary: {summary}" if summary else note
        return f"[Attached file processed - summary: {summary}]"
    except Exception as e:
        logger.warning("Attachment auto-extraction failed: %s", e)
        return ""


def _latest_profile_note() -> str:
    """
    Compact note with the user's latest extracted CV profile (best effort).

    Used on turns WITHOUT an attachment so follow-up questions about the CV
    ("what are my certificates?", "best job for my skills") are answered from
    the stored extraction instead of guesswork. Empty string when there is
    no stored resume or the lookup fails - chat must never break on this.
    """
    try:
        from src.tools.ats.ats_tool import profile_context_note
        from src.tools.ats.store import ExtractionStore

        row = ExtractionStore().latest_resume()
        if not row:
            return ""
        return profile_context_note(row.get("structured") or {},
                                    row.get("filename") or "")
    except Exception as e:
        logger.debug("Latest CV profile note unavailable: %s", e)
        return ""


def set_market_rag(rag) -> None:
    """Dependency injection: set the Market RAG instance (called once at startup)."""
    global _market_rag
    _market_rag = rag


def set_orchestrator(orch: GatewayOrchestrator) -> None:
    """
    Dependency injection function to set the orchestrator instance.
    Called once during application startup.

    Args:
        orch: The orchestrator instance to use.
    """
    global _orchestrator
    _orchestrator = orch


@router.post(
    "/chat",
    response_model=AgentResponse,
    status_code=status.HTTP_200_OK,
    summary="Send a query to the Multi-Agent RAG system"
)
async def chat_endpoint(query: Query) -> AgentResponse:
    """
    Standard chat endpoint.

    - Accepts a user query with user_id and session_id.
    - Processes through the entire pipeline (Retriever -> Planner -> Reasoner -> Answer).
    - Returns the final response or an error message.

    Args:
        query: The user query containing text, user_id, and session_id.

    Returns:
        AgentResponse: The final response from the system.
    """
    if _orchestrator is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Gateway orchestrator is not initialized. Please restart the server."
        )

    # Execute the pipeline
    response = await _orchestrator.run(query)

    # Return the response (success or error)
    return response


@router.post(
    "/chat/stream",
    summary="Send a query and receive streaming response via SSE"
)
async def chat_stream_endpoint(query: Query):
    """
    Streaming chat endpoint using Server-Sent Events (SSE).

    - Accepts a user query with user_id and session_id.
    - Processes through the entire pipeline.
    - Returns the response token-by-token as SSE events.

    Args:
        query: The user query containing text, user_id, and session_id.

    Returns:
        StreamingResponse: SSE stream of response chunks.
    """
    if _orchestrator is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Gateway orchestrator is not initialized. Please restart the server."
        )

    # Create streaming generator
    async def stream_generator():
        try:
            # First, run the full pipeline to get the context
            # We need to run the pipeline first to populate the shared_context
            # Then stream the answer from the Answer Agent
            response = await _orchestrator.run(query)

            if not response.success:
                yield f"\n\n⚠️ Error: {response.error}"
                return

            # Stream the response from the Answer Agent
            # The orchestrator stores the final context in memory
            # We use the orchestrator's answer agent to stream
            answer_agent = _orchestrator.answer

            # We need to pass the shared_context to the stream method
            # Since the orchestrator doesn't expose shared_context directly,
            # we need to get it from the orchestrator's internal state
            # For now, we'll use the orchestrator's answer agent directly
            async for chunk in answer_agent.stream(query, {}):
                yield chunk

        except Exception as e:
            yield f"\n\n⚠️ Error: {str(e)}"

    return create_sse_stream(stream_generator())


@router.get("/health")
async def health_check():
    """
    Health check endpoint.

    Returns:
        dict: Status of the system and orchestrator.
    """
    return {
        "status": "healthy",
        "orchestrator_initialized": _orchestrator is not None,
        "cache_enabled": _orchestrator.cache.enabled if _orchestrator else False,
    }


# ----------------------------------------------------------------------
# Embeddings (cloud model via HF Inference) - used by the web console
# ----------------------------------------------------------------------
@router.get("/embed/info")
async def embed_info():
    """Embedding model info (lightweight probe used by the web console)."""
    return {
        "ready": _embeddings is not None,
        "model": _embeddings.model_name if _embeddings else None,
        "provider": _embeddings.provider if _embeddings else None,
        "normalized": True,
    }


@router.post(
    "/embed",
    response_model=EmbedResponse,
    summary="Generate embeddings for a text or a batch of texts",
)
async def embed_endpoint(payload: EmbedRequest) -> EmbedResponse:
    """
    Generate embeddings for one text (`text`) or several (`texts`).

    Uses the shared cloud embeddings client (nvidia/nemotron-3.5-embed-8b via
    the NVIDIA API). Vectors are L2-normalized.
    """
    if _embeddings is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Embeddings client is not initialized. Please restart the server.",
        )

    texts: List[str] = []
    if payload.text is not None:
        texts.append(payload.text)
    if payload.texts:
        texts.extend(payload.texts)

    started = time.perf_counter()
    try:
        vectors = _embeddings.embed_documents(texts)
    except Exception as e:
        logger.exception("Embedding endpoint failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Embedding failed: {e}",
        )
    latency_ms = int((time.perf_counter() - started) * 1000)

    dimensions = len(vectors[0]) if vectors else 0
    return EmbedResponse(
        model=_embeddings.model_name,
        provider=_embeddings.provider,
        dimensions=dimensions,
        count=len(vectors),
        normalized=True,
        latency_ms=latency_ms,
        embeddings=vectors,
    )

# ----------------------------------------------------------------------
# Market RAG (Supabase jobs -> local index -> NVIDIA answers)
# ----------------------------------------------------------------------
@router.get("/market/status")
async def market_status():
    """Market RAG status: indexed jobs, models, readiness."""
    if _market_rag is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Market RAG is not initialized. Check the SUPABASE_* settings.",
        )
    return _market_rag.status()


@router.post("/ask",
             summary="Smart ask: think + optimize the prompt, then route to "
                     "normal / rag / database / tools")
async def smart_ask_endpoint(payload: MarketAskRequest):
    """
    The unified entry point with the thinking layer in front of every prompt:
    the Router Agent classifies the intent (normal | rag | database | tools),
    optimizes the prompt, and SmartAsk dispatches to the right action.
    """
    if _smart_ask is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Smart ask is not initialized (ROUTER_ENABLED=false or init failed). "
                   "Use /v1/market/ask instead.",
        )
    try:
        result = await asyncio.wait_for(
            asyncio.to_thread(
                _smart_ask.ask, payload.question, payload.history,
                payload.k, payload.temperature, payload.max_tokens, payload.thinking
            ),
            timeout=240,
        )
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Smart ask timed out.",
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Smart ask failed: {e}",
        )
    return result


# ----------------------------------------------------------------------
# Chat: persistent multi-conversation chats + short/long-term memory
# ----------------------------------------------------------------------
@router.get("/chat/sessions")
async def chat_list_sessions():
    """List the user's conversations (newest first)."""
    if _chat_store is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail="Chat store is not initialized.")
    try:
        return await asyncio.to_thread(_chat_store.list_sessions)
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY,
                            detail=f"Failed to list sessions: {e}")


@router.post("/chat/sessions")
async def chat_create_session(payload: Optional[ChatSessionRequest] = None):
    """Create a new conversation."""
    if _chat_store is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail="Chat store is not initialized.")
    try:
        title = payload.title if (payload and payload.title) else "New chat"
        return await asyncio.to_thread(_chat_store.create_session, title)
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY,
                            detail=f"Failed to create session: {e}")


@router.get("/chat/sessions/{session_id}/messages")
async def chat_get_messages(session_id: str):
    """Full message history of one conversation."""
    if _chat_store is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail="Chat store is not initialized.")
    try:
        return await asyncio.to_thread(_chat_store.get_messages, session_id)
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY,
                            detail=f"Failed to load messages: {e}")


@router.delete("/chat/sessions/{session_id}")
async def chat_delete_session(session_id: str):
    """Delete a conversation and all of its messages."""
    if _chat_store is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail="Chat store is not initialized.")
    try:
        await asyncio.to_thread(_chat_store.delete_session, session_id)
        return {"deleted": session_id}
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY,
                            detail=f"Failed to delete session: {e}")


@router.get("/chat/memory")
async def chat_get_memory():
    """The personal facts the assistant has learned about the user."""
    if _chat_store is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail="Chat store is not initialized.")
    try:
        return await asyncio.to_thread(_chat_store.get_user_facts)
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY,
                            detail=f"Failed to load memory: {e}")


@router.post("/chat/message",
             summary="Send a chat message (routed via the smart layer, with "
                     "short-term history + long-term user memory)")
async def chat_message_endpoint(payload: ChatMessageRequest):
    """
    Persistent chat: loads the session's recent messages (short-term memory),
    the user's personal facts (long-term memory), routes the message through
    the smart layer, saves both messages, and extracts new facts in the
    background.
    """
    if _chat_store is None or _smart_ask is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail="Chat requires both the chat store and the smart router.")
    try:
        history_rows = await asyncio.to_thread(
            _chat_store.get_messages, payload.session_id, None, 10)
        history = [{"role": r["role"], "content": r["content"]}
                   for r in history_rows]
        # Stamped facts (value + last-updated date) let the model prefer fresh
        # data over stale memories.
        facts = await asyncio.to_thread(_chat_store.get_user_facts_stamped)

        # Optional attachment: id of a file uploaded via /v1/uploads (the
        # resume picked from the chat + menu). Tell the model about it and
        # record the friendly filename on the stored user message.
        message_for_ai = payload.message
        attachment_name = None
        attachment = None
        context_note = ""  # CV/file data available to the background fact extractor
        if payload.attachment_file_id:
            if _upload_store is None:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Uploads are not initialized on the server.")
            attached = await asyncio.to_thread(
                _upload_store.get_file, payload.attachment_file_id)
            if not attached:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Attached file not found in uploads.")
            attachment_name = attached.get("filename")
            attachment = dict(attached)
            # Tools layer: extract the attached file's contents (CV profile or
            # document summary) so the AI can answer with real file info.
            extraction_note = await asyncio.to_thread(
                _auto_extract_note, attachment)
            prefix = (f"[The user attached the file: {attachment_name} "
                      f"({attached.get('mime_type') or 'file'}, "
                      f"{int(attached.get('size_bytes') or 0) // 1024} KB)]")
            if extraction_note:
                prefix += "\n" + extraction_note
                context_note = extraction_note
            message_for_ai = prefix + "\n\n" + payload.message
        else:
            # Follow-up turn without an attachment: re-inject the latest stored
            # CV profile so questions like "what are my certificates" are
            # answered from the extracted data, not from guesswork.
            profile_note = await asyncio.to_thread(_latest_profile_note)
            if profile_note:
                context_note = profile_note
                message_for_ai = profile_note + "\n\n" + payload.message

        result = await asyncio.wait_for(
            asyncio.to_thread(
                _smart_ask.ask, message_for_ai, history,
                None, None, None, None, facts, attachment
            ),
            timeout=300,
        )
        reply = result.get("answer", "")

        await asyncio.to_thread(
            _chat_store.add_message, payload.session_id, "user",
            payload.message, attachment=attachment_name)
        await asyncio.to_thread(
            _chat_store.add_message, payload.session_id, "assistant", reply)

        # Long-term memory: extract personal facts in the background. The CV
        # context note (this turn's extraction, or the stored profile) lets the
        # extractor resolve references like "the skills in my CV".
        import threading

        def _extract():
            try:
                new_facts = _smart_ask.extract_facts(
                    payload.message, reply, extra_context=context_note)
                if new_facts:
                    _chat_store.upsert_facts(new_facts)
            except Exception as ex:
                logger.warning("Chat fact extraction failed: %s", ex)

        threading.Thread(target=_extract, daemon=True).start()

        return {
            "session_id": payload.session_id,
            "reply": reply,
            "sources": result.get("sources", []),
            "intent": result.get("intent"),
            "model": result.get("model"),
            "latency_ms": result.get("latency_ms"),
            "usage": result.get("usage"),
        }
    except asyncio.TimeoutError:
        raise HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                            detail="Chat reply timed out.")
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY,
                            detail=f"Chat failed: {e}")


@router.post("/market/rebuild",
             summary="Fetch jobs from Supabase and (re)build the market index")
async def market_rebuild(payload: Optional[Dict[str, Any]] = None):
    """
    Rebuild the market vector index from the Supabase `jobs` table.

    Body (optional): {"limit": 100, "reset": false}
    Incremental by default - only new or changed jobs are re-embedded.
    """
    if _market_rag is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Market RAG is not initialized. Check the SUPABASE_* settings.",
        )
    payload = payload or {}
    limit = payload.get("limit")
    reset = bool(payload.get("reset", False))
    try:
        result = await asyncio.wait_for(
            asyncio.to_thread(_market_rag.build_index, limit, reset),
            timeout=600,
        )
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Index build timed out.",
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Index build failed: {e}",
        )
    return result


@router.post("/market/ask",
             summary="Ask the market: answer from Supabase jobs with [job_id] citations")
async def market_ask(payload: MarketAskRequest):
    """
    Answer a market question in Arabic or English from the indexed job posts.
    Always returns the sources ([job_id] + metadata) behind the answer.
    """
    if _market_rag is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Market RAG is not initialized. Check the SUPABASE_* settings.",
        )
    try:
        result = await asyncio.wait_for(
            asyncio.to_thread(
                _market_rag.ask_market, payload.question, payload.history,
                payload.k, payload.temperature, payload.max_tokens, payload.thinking
            ),
            timeout=180,
        )
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Market answer timed out.",
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Market answer failed: {e}",
        )
    return result