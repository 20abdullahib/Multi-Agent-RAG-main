import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from src.core.vector_store import VectorStoreManager
from src.data.sample_jobs import SAMPLE_DOCS


def main():
    print("Initializing Vector Store in PERSISTENT mode...")

    vector_store = VectorStoreManager(
        persist_directory="./data/chroma_db",
        reset_db=False,
    )

    if vector_store.count() > 0:
        print(f"Vector store already has {vector_store.count()} documents. Skipping ingestion.")
        print(f"Database path: {vector_store.persist_directory}")
        return

    vector_store.add_documents(SAMPLE_DOCS)

    print(f"Successfully ingested {len(SAMPLE_DOCS)} documents.")
    print(f"Total documents in DB: {vector_store.count()}")
    print(f"Database path: {vector_store.persist_directory}")


if __name__ == "__main__":
    main()
