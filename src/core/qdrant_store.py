"""
QdrantStore - cloud (online) vector database backend with the SAME public
interface as VectorStoreManager (ChromaDB).

Selected via the VECTOR_DB environment variable by create_vector_store():
    VECTOR_DB=qdrant -> this backend (Qdrant Cloud, embeddings stored online)
    VECTOR_DB=chroma -> the local ChromaDB VectorStoreManager (unchanged)

Both backends embed text with the same NVIDIAEmbeddings client, so switching
databases never changes answer quality - only where the vectors live.

Point IDs are deterministic UUID5 hashes of the document id, so re-adding a
changed document UPSERTS it (idempotent incremental indexing, matching the
manifest-based behaviour of the Chroma path).
"""

import logging
import os
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from src.core.embeddings import NVIDIAEmbeddings
from src.models.schemas import Document

logger = logging.getLogger(__name__)


class QdrantStore:
    """Qdrant Cloud vector store with the VectorStoreManager interface."""

    def __init__(
            self,
            persist_directory: str = "./data/qdrant_market",
            model_name: str = "nvidia/nemotron-3.5-embed-8b",
            collection_name: str = "market_jobs",
            reset_db: bool = False,
            embeddings: Optional[NVIDIAEmbeddings] = None,
            url: Optional[str] = None,
            api_key: Optional[str] = None,
    ):
        """
        Args:
            persist_directory: Local folder for bookkeeping only (e.g. the
                incremental-sync manifest.json). Vectors live in Qdrant Cloud.
            model_name: Cloud embedding model ID (NVIDIA API).
            collection_name: Qdrant collection name.
            reset_db: True = delete the cloud collection and start fresh.
            embeddings: Optional pre-built NVIDIAEmbeddings to share.
            url: Qdrant cluster endpoint (default: QDRANT_URL env).
            api_key: Qdrant API key (default: QDRANT_API_KEY env).
        """
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name

        self.url = url or os.getenv("QDRANT_URL", "")
        self.api_key = api_key or os.getenv("QDRANT_API_KEY", "")
        if not self.url:
            raise RuntimeError(
                "QdrantStore: QDRANT_URL is not set. Add it to .env "
                "(e.g. https://<cluster>.aws.cloud.qdrant.io)."
            )

        logger.info("QdrantStore: connecting to %s (collection: %s)...",
                    self.url, collection_name)
        self.client = QdrantClient(
            url=self.url,
            api_key=self.api_key or None,
            timeout=60,
            prefer_grpc=False,
        )

        if embeddings is None:
            embeddings = NVIDIAEmbeddings(model_name=model_name)
        self.embeddings = embeddings
        logger.info("QdrantStore: embeddings ready (%s).", self.embeddings.model_name)

        # Probe the embedding dimension once (mirrors Chroma's dimension guard).
        self._dim = len(self.embeddings.embed_query("qdrant dimension probe"))
        self.auto_rebuild = os.getenv("AUTO_REBUILD_INDEX", "true").strip().lower() \
            in ("1", "true", "yes", "on")

        if reset_db:
            logger.warning("QdrantStore: reset_db=True - deleting collection %s...",
                           collection_name)
            self.delete_collection()

        self._ensure_collection()
        logger.info("QdrantStore: ready. Current document count: %s", self.count())

    # ------------------------------------------------------------------
    # Collection management
    # ------------------------------------------------------------------
    def _collection_exists(self) -> bool:
        try:
            return self.client.collection_exists(self.collection_name)
        except Exception as e:
            logger.warning("QdrantStore: collection_exists check failed: %s", e)
            return False

    def _ensure_collection(self) -> None:
        """Create the collection if missing; guard the embedding dimension."""
        if not self._collection_exists():
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=self._dim, distance=Distance.COSINE),
            )
            logger.info("QdrantStore: created collection %s (%s dims, cosine).",
                        self.collection_name, self._dim)
            return

        # Dimension compatibility guard (like the Chroma backend).
        try:
            info = self.client.get_collection(self.collection_name)
            stored_dim = info.config.params.vectors.size
            if stored_dim and int(stored_dim) != int(self._dim):
                message = (
                    f"Embedding dimension mismatch: Qdrant collection "
                    f"'{self.collection_name}' holds {stored_dim}-dim vectors but the "
                    f"current embedding model produces {self._dim}-dim vectors."
                )
                if not self.auto_rebuild:
                    raise RuntimeError(message)
                logger.warning(
                    "%s AUTO_REBUILD_INDEX=true -> deleting and recreating the "
                    "collection (documents must be re-ingested).", message)
                self.delete_collection()
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(size=self._dim, distance=Distance.COSINE),
                )
        except RuntimeError:
            raise
        except Exception as e:
            logger.warning("QdrantStore: dimension check skipped: %s", e)

    def delete_ids(self, ids: List[str]) -> None:
        """Delete points by document id (same uuid5 mapping as add_documents)."""
        from qdrant_client.models import PointIdsList

        point_ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, str(i))) for i in ids if str(i)]
        if not point_ids:
            return
        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=PointIdsList(points=point_ids),
            )
            logger.info("QdrantStore: deleted %s point(s).", len(point_ids))
        except Exception as e:
            logger.warning("QdrantStore: delete_ids failed: %s", e)

    def delete_collection(self) -> None:
        try:
            self.client.delete_collection(self.collection_name)
            logger.info("QdrantStore: collection %s deleted.", self.collection_name)
        except Exception as e:
            logger.warning("QdrantStore: delete_collection failed: %s", e)

    # Backward-compatible property (code may expect a db path).
    @property
    def db_path(self):
        return self.persist_directory

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------
    def add_documents(self, documents: List[Dict[str, Any]]) -> None:
        """Embed (one text per NVIDIA call) and upsert documents into Qdrant."""
        if not documents:
            return
        self._ensure_collection()

        # Embed in chunks (one HTTP call per chunk instead of per text).
        texts = [str(doc.get("text", "")) for doc in documents]
        vectors: List[List[float]] = []
        chunk_size = 16
        for i in range(0, len(texts), chunk_size):
            vectors.extend(self.embeddings.embed_documents(texts[i:i + chunk_size]))

        points: List[PointStruct] = []
        for doc, vector in zip(documents, vectors):
            doc_id = str(doc.get("id") or uuid.uuid4())
            metadata = {"id": doc_id, **(doc.get("metadata") or {})}
            points.append(PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, doc_id)),
                vector=vector,
                payload={"text": str(doc.get("text", "")), "metadata": metadata},
            ))
        self._upsert(points)
        logger.info("QdrantStore: upserted %s document(s).", len(points))

    def _upsert(self, points: List[PointStruct]) -> None:
        self.client.upsert(collection_name=self.collection_name,
                           points=points, wait=True)

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------
    def search(self, query_text: str, top_k: int = 10) -> List[Document]:
        """Cosine-similarity search, returning the shared Document shape."""
        if self.count() == 0:
            logger.warning("Vector store is empty. Please add documents first.")
            return []
        vector = self.embeddings.embed_query(query_text)
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=vector,
            limit=top_k,
            with_payload=True,
        )
        retrieved: List[Document] = []
        for point in results.points:
            payload = point.payload or {}
            metadata = dict(payload.get("metadata") or {})
            doc_id = str(metadata.get("id") or point.id)
            retrieved.append(Document(
                id=doc_id,
                text=str(payload.get("text", "")),
                metadata=metadata,
                score=round(float(point.score or 0.0), 4),
            ))
        logger.info("QdrantStore: retrieved %s document(s).", len(retrieved))
        return retrieved

    def count(self) -> int:
        """Exact document count (0 when the collection does not exist yet)."""
        try:
            return int(self.client.count(
                collection_name=self.collection_name, exact=True).count)
        except Exception:
            return 0