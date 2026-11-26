
import logging
import os
import shutil
from pathlib import Path
from typing import List, Dict, Any, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings
from src.core.embeddings import NVIDIAEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document as LCDocument

from src.models.schemas import Document

logger = logging.getLogger(__name__)


class VectorStoreManager:
    """
    Manages the vector database using LangChain's Chroma wrapper.
    Uses nvidia/nemotron-3.5-embed-8b via the NVIDIA API (cloud).
    Vectors are L2-normalized client-side.

    This implementation supports PERSISTENT storage:
    - By default (reset_db=False), it reuses the existing database.
    - Setting reset_db=True deletes the old database and starts fresh.
    """

    def __init__(
            self,
            persist_directory: str = "./data/chroma_db",
            model_name: str = "nvidia/nemotron-3.5-embed-8b",
            collection_name: str = "rag_documents",
            reset_db: bool = False,
            embeddings: Optional[NVIDIAEmbeddings] = None
    ):
        """
        Initialize the vector store manager.

        Args:
            persist_directory: Directory to persist ChromaDB data (FIXED path).
            model_name: Cloud embedding model ID (NVIDIA API).
            embeddings: Optional pre-built NVIDIAEmbeddings to share.
            collection_name: Name of the Chroma collection.
            reset_db: If True, deletes the existing database on init. Default is False.
        """
        self.persist_directory = Path(persist_directory)
        self.collection_name = collection_name

        # ----- Handle Reset if requested -----
        if reset_db and self.persist_directory.exists():
            logger.warning(f"Resetting database: Deleting {self.persist_directory}...")
            shutil.rmtree(self.persist_directory)
            logger.info("Database deleted successfully.")

        # Create directory if it doesn't exist
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        logger.info(f"Using persistent database path: {self.persist_directory}")

        # ----- Load Embedding Model -----
        logger.info(f"Initializing cloud embeddings: {model_name} (NVIDIA API)...")
        if embeddings is None:
            embeddings = NVIDIAEmbeddings(model_name=model_name)
        self.embeddings = embeddings
        logger.info(f"Cloud embeddings ready: {self.embeddings.model_name}.")

        # ----- Initialize Chroma Client with Persistent Settings -----
        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=ChromaSettings(anonymized_telemetry=False)
        )

        # ----- Create or Get the Collection -----
        self.vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            client=self.client,
        )

        logger.info(f"ChromaDB initialized. Current document count: {self.count()}")

        # ----- Dimension compatibility guard (auto-rebuild on model switch) -----
        self.auto_rebuild = self._env_flag("AUTO_REBUILD_INDEX", True)
        self._check_dimension_compatibility()

    # ----- NEW: Property to maintain backward compatibility with existing code -----
    @property
    def db_path(self) -> Path:
        """
        Backward-compatible property that returns the database path.
        This allows code that expects 'db_path' to work without changes.
        """
        return self.persist_directory

    @staticmethod
    def _env_flag(name: str, default: bool) -> bool:
        """Read a boolean env var (1/true/yes/on)."""
        return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")

    def _stored_embedding_dimension(self) -> Optional[int]:
        """Dimension of the vectors already stored in the collection (None if empty)."""
        collection = self.vector_store._collection
        if collection.count() == 0:
            return None
        data = collection.get(limit=1, include=["embeddings"])
        embeddings = data.get("embeddings")
        if embeddings is None or len(embeddings) == 0:
            return None
        return int(len(embeddings[0]))

    def _check_dimension_compatibility(self) -> None:
        """
        Detect a stale index built with a different embedding model.

        Compares the dimension of the stored vectors with a fresh query
        embedding. On mismatch:
          - AUTO_REBUILD_INDEX=true  -> wipe and recreate the (empty) index;
            callers are expected to re-ingest documents (main.py auto-ingests
            the built-in sample documents when AUTO_INGEST_SAMPLE=true).
          - AUTO_REBUILD_INDEX=false -> raise a loud RuntimeError instead.
        """
        try:
            stored_dim = self._stored_embedding_dimension()
            if stored_dim is None:
                return  # empty collection - nothing to compare
            probe = self.embeddings.embed_query("dimension compatibility probe")
            current_dim = len(probe)
            if current_dim == stored_dim:
                return
            message = (
                f"Embedding dimension mismatch: index '{self.collection_name}' holds "
                f"{stored_dim}-dim vectors but the current embedding model produces "
                f"{current_dim}-dim vectors."
            )
            if not self.auto_rebuild:
                raise RuntimeError(
                    message
                    + " Set AUTO_REBUILD_INDEX=true (or delete "
                    + str(self.persist_directory)
                    + ") to rebuild the index."
                )
            logger.warning(
                "%s AUTO_REBUILD_INDEX=true -> wiping and recreating the index at %s. "
                "Documents must be re-ingested (main.py auto-ingests the sample docs).",
                message,
                self.persist_directory,
            )
            # Delete the collection through the OPEN client - rmtree would fail
            # on Windows while Chroma still holds data_level0.bin open.
            try:
                self.client.delete_collection(self.collection_name)
            except Exception as del_err:
                logger.warning("VectorStoreManager: delete_collection failed: %s", del_err)
            self.vector_store = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                client=self.client,
            )
            logger.info(
                "VectorStoreManager: index rebuilt (empty). Current document count: %s",
                self.count(),
            )
        except RuntimeError:
            raise
        except Exception as e:
            # Never crash startup because of the guard (e.g. embeddings API down)
            logger.warning("VectorStoreManager: dimension check skipped: %s", e)

    def add_documents(self, documents: List[Dict[str, Any]]) -> None:
        """
        Add documents to the vector store.
        """
        if not documents:
            return

        lc_docs = []
        for doc in documents:
            lc_docs.append(
                LCDocument(
                    page_content=doc["text"],
                    metadata={"id": doc["id"], **doc.get("metadata", {})}
                )
            )

        self.vector_store.add_documents(lc_docs)
        logger.info(f"Successfully added {len(documents)} documents.")

    def search(self, query_text: str, top_k: int = 10) -> List[Document]:
        """
        Perform semantic search using cosine similarity.
        """
        if self.count() == 0:
            logger.warning("Vector store is empty. Please add documents first.")
            return []

        results = self.vector_store.similarity_search_with_score(query_text, k=top_k)

        retrieved_docs = []
        for lc_doc, distance in results:
            similarity_score = 1 - distance
            doc_id = lc_doc.metadata.get("id", f"doc_{hash(lc_doc.page_content)}")
            retrieved_docs.append(
                Document(
                    id=doc_id,
                    text=lc_doc.page_content,
                    metadata=lc_doc.metadata,
                    score=similarity_score
                )
            )

        logger.info(f"Retrieved {len(retrieved_docs)} documents.")
        return retrieved_docs

    def count(self) -> int:
        """Return the number of documents in the vector store."""
        try:
            return self.vector_store._collection.count()
        except Exception:
            return 0

    def as_langchain_retriever(self, search_kwargs: Optional[Dict] = None):
        """Expose as LangChain retriever."""
        if search_kwargs is None:
            search_kwargs = {"k": 10}
        return self.vector_store.as_retriever(search_kwargs=search_kwargs)


# ----------------------------------------------------------------------
# Env-driven factory: pick the vector database backend from .env
#   VECTOR_DB=qdrant -> Qdrant Cloud (online embedding database)
#   VECTOR_DB=chroma -> local ChromaDB (default; class above, unchanged)
# ----------------------------------------------------------------------
def create_vector_store(
        persist_directory: str = "./data/chroma_db",
        model_name: str = "nvidia/nemotron-3.5-embed-8b",
        collection_name: str = "rag_documents",
        reset_db: bool = False,
        embeddings: Optional[NVIDIAEmbeddings] = None,
):
    """Return the vector store selected by the VECTOR_DB env variable."""
    backend = os.getenv("VECTOR_DB", "chroma").strip().lower()
    if backend in ("qdrant", "qdrant_cloud", "qdrant-cloud"):
        from src.core.qdrant_store import QdrantStore

        return QdrantStore(
            persist_directory=persist_directory,
            model_name=model_name,
            collection_name=collection_name,
            reset_db=reset_db,
            embeddings=embeddings,
        )
    return VectorStoreManager(
        persist_directory=persist_directory,
        model_name=model_name,
        collection_name=collection_name,
        reset_db=reset_db,
        embeddings=embeddings,
    )
