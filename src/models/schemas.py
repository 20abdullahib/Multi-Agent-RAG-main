# src/models/schemas.py
from typing import Optional, List, Dict, Any, Union
from datetime import datetime
from pydantic import BaseModel, Field, model_validator

# ---------- Input Layer (Phase 1) ----------
class Query(BaseModel):
    """
    Represents the incoming user query.
    This is the standard input for all agents.
    """
    user_id: str = Field(..., description="Unique identifier for the user")
    session_id: str = Field(..., description="Unique identifier for the chat session")
    text: str = Field(..., description="The actual user prompt/question")
    metadata: Optional[Dict[str, Any]] = Field(
        default_factory=dict,
        description="Extra flags or filters (e.g., top_k, language)"
    )

# ---------- Retrieval Layer (Phase 1) ----------
class Document(BaseModel):
    """
    Represents a single document retrieved from the vector database.
    """
    id: str = Field(..., description="Unique document ID")
    text: str = Field(..., description="The main content of the document")
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Source, date, author, or other metadata"
    )
    score: Optional[float] = Field(
        default=None,
        description="Similarity score (cosine or cross-encoder)"
    )

# ---------- Context Layer (Phase 1 - for Reasoner & Answer) ----------
class Context(BaseModel):
    """
    The consolidated context passed from Reasoner to Answer Agent.
    Contains the final filtered and merged documents.
    """
    documents: List[Document] = Field(
        default_factory=list,
        description="Final list of selected documents"
    )
    combined_text: str = Field(
        default="",
        description="Merged text content for the LLM prompt"
    )
    total_tokens_estimate: Optional[int] = Field(
        default=None,
        description="Approximate token count for cost management"
    )

# ---------- Memory Layer (Phase 1) ----------
class MemoryEntry(BaseModel):
    """
    Standard format for storing any type of memory (Conversation, Session, Long-term).
    """
    key: str = Field(..., description="Unique key, e.g., user_id:summary")
    value: Any = Field(..., description="The actual stored data (string, list, dict)")
    memory_type: str = Field(
        ...,
        description="Type: 'conversation', 'session', or 'long_term'"
    )
    timestamp: datetime = Field(
        default_factory=datetime.now,
        description="Creation time of this entry"
    )


# ---------- Planner Output Contract ----------
class PlanOutput(BaseModel):
    """
    Standardized output format for the Planner Agent.
    This tells the Reasoner exactly which documents to keep.

    Attributes:
        num_docs_needed: Number of top documents to pass to the Answer Agent (0 to 10)
        reasoning: Human-readable explanation for debugging and transparency
        filters: Optional metadata filters for future extensions
        decision_source: 'llm' or 'rule_based' - essential for monitoring and cost management
    """
    num_docs_needed: int = Field(
        default=3,
        ge=0,
        le=10,
        description="Optimal number of documents to keep. 0 means no docs available."
    )
    reasoning: str = Field(
        default="",
        description="Brief explanation of why this number was chosen."
    )
    filters: Optional[Dict[str, str]] = Field(
        default=None,
        description="Optional metadata filters (e.g., {'category': 'science'})."
    )
    decision_source: str = Field(
        default="rule_based",
        description="Decision method: 'llm' for AI-based, 'rule_based' for heuristics."
    )

# ---------- Output Layer (Phase 1 - Standard for ALL Agents) ----------
class AgentResponse(BaseModel):
    """
    Standard output format for EVERY agent in the pipeline.
    Each agent fills this and passes it to the next or back to the user.
    """
    agent_name: str = Field(..., description="Name of the agent that produced this response")
    success: bool = Field(..., description="Whether the agent executed successfully")
    data: Optional[Any] = Field(
        default=None,
        description="Main output data (could be list of docs, PlanOutput, or final text)"
    )
    error: Optional[str] = Field(
        default=None,
        description="Error message if success is False"
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Extra info like processing time, token usage, or decision_source"
    )


# ---------- Embedding Layer (cloud embeddings via NVIDIA API) ----------
class EmbedRequest(BaseModel):
    """
    Request body for POST /v1/embed.
    Provide either `text` (single) or `texts` (batch).
    """
    text: Optional[str] = Field(
        default=None,
        max_length=20000,
        description="A single sentence, paragraph, or document to embed."
    )
    texts: Optional[List[str]] = Field(
        default=None,
        description="Optional batch of texts to embed in one call."
    )

    @model_validator(mode="after")
    def _require_input(self) -> "EmbedRequest":
        if not self.text and not self.texts:
            raise ValueError("Provide 'text' or 'texts'.")
        if self.texts is not None:
            if len(self.texts) == 0:
                raise ValueError("'texts' must not be empty.")
            if any((not t) or (not t.strip()) for t in self.texts):
                raise ValueError("'texts' must not contain empty strings.")
        return self


class MarketAskRequest(BaseModel):
    """Request body for POST /v1/market/ask."""
    question: str = Field(..., min_length=1, max_length=2000,
                          description="Market question in Arabic or English.")
    history: Optional[List[Dict[str, str]]] = Field(
        default=None,
        description="Optional conversation history: [{role: user|assistant, content: ...}]."
    )
    k: int = Field(default=8, ge=1, le=20,
                   description="How many job posts to retrieve as context.")
    temperature: Optional[float] = Field(
        default=None, ge=0.0, le=1.5,
        description="Sampling temperature override for the answer model."
    )
    max_tokens: Optional[int] = Field(
        default=None, ge=64, le=8192,
        description="Max tokens override for the answer."
    )
    thinking: Optional[bool] = Field(
        default=None,
        description="Enable/disable model thinking (reasoning-capable models only)."
    )

class ChatSessionRequest(BaseModel):
    """Request body for POST /v1/chat/sessions (create a conversation)."""
    title: Optional[str] = Field(default="New chat", max_length=120)


class ChatMessageRequest(BaseModel):
    """Request body for POST /v1/chat/message."""
    session_id: str = Field(..., min_length=4, max_length=64)
    message: str = Field(..., min_length=1, max_length=4000)
    attachment_file_id: Optional[Union[str, int]] = Field(
        default=None,
        description=("Optional id of an uploaded file (see /v1/uploads) - "
                     "e.g. the resume selected from the chat + menu. "
                     "Accepts str or int (uploaded_files.id is bigint)."),
    )


class EmbedResponse(BaseModel):
    """Response body for POST /v1/embed."""
    model: str = Field(..., description="Cloud embedding model ID (NVIDIA API).")
    provider: str = Field(default="nvidia", description="Inference provider.")
    dimensions: int = Field(..., description="Vector dimensionality (e.g. 1024).")
    count: int = Field(..., description="Number of embeddings returned.")
    normalized: bool = Field(default=True, description="Vectors are L2-normalized.")
    latency_ms: int = Field(default=0, description="End-to-end latency in milliseconds.")
    embeddings: List[List[float]] = Field(
        default_factory=list,
        description="The embedding vectors (one per input text)."
    )

