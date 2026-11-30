
import os
import re
import sys
import logging
import uvicorn
from pathlib import Path
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv

# Force UTF-8 output so emoji log lines never crash on Windows consoles
# (cp1252 default would raise UnicodeEncodeError when output is redirected).
for _stream in (sys.stdout, sys.stderr):
    if _stream is not None and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

# Print startup message
print("🚀 Starting Freelancer Assistant App (multi-agent LLM + jobs database)...")

# Load environment variables from .env file
load_dotenv()

# ----- Configure Logging (DEBUG_MODE=true -> verbose debug logging) -----
DEBUG_MODE = os.getenv("DEBUG_MODE", "false").strip().lower() in ("1", "true", "yes", "on")
logging.basicConfig(
    level=logging.DEBUG if DEBUG_MODE else logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ----- App name (URL path of the web console, e.g. /freelancer-assisatant-app) -----
APP_NAME = re.sub(r"\s+", "-", (os.getenv("APP_NAME") or "freelancer-assisatant-app").strip().lower())
logger.info("Debug mode: %s", "ON" if DEBUG_MODE else "OFF")
logger.info("App name (console URL path): /%s", APP_NAME)

# ----- Import Core Components -----
print("📦 Importing core components...")
try:
    from src.core.vector_store import create_vector_store
    from src.core.orchestrator import GatewayOrchestrator
    from src.core.embeddings import NVIDIAEmbeddings

    print("✅ Core components imported.")
except Exception as e:
    print(f"❌ Error importing core components: {e}")
    sys.exit(1)

# ----- Import Agents -----
print("📦 Importing agents...")
try:
    from src.agents.retriever_agent import RetrieverAgent
    from src.agents.planner_agent import PlannerAgent
    from src.agents.reasoner_agent import ReasonerAgent
    from src.agents.answer_agent_nvidia import NVIDIAAnswerAgent

    print("✅ Agents imported.")
except Exception as e:
    print(f"❌ Error importing agents: {e}")
    sys.exit(1)

# ----- Import Cache & Memory -----
print("📦 Importing cache and memory...")
try:
    from src.cache.redis_client import RedisCache
    from src.memory.conversation_memory import ConversationMemory

    print("✅ Cache and memory imported.")
except Exception as e:
    print(f"❌ Error importing cache/memory: {e}")
    print("⚠️  Continuing without cache/memory...")


    # Define dummy classes if imports fail
    class RedisCache:
        def __init__(self, *args, **kwargs): self.enabled = False

        def get(self, *args, **kwargs): return None

        def set(self, *args, **kwargs): return False

        def stats(self): return {"enabled": False}

        def clear(self): return False


    class ConversationMemory:
        def __init__(self, *args, **kwargs): pass

        def add(self, *args, **kwargs): pass

        def get(self, *args, **kwargs): return []

        def get_context(self, *args, **kwargs): return ""

        def clear(self, *args, **kwargs): pass

        def stats(self): return {"total_sessions": 0, "total_messages": 0}

        @property
        def max_history(self): return 10

# ----- Import API Routes -----
print("📦 Importing API routes...")
try:
    from src.api.routes import router as rag_router, set_orchestrator, set_embeddings, set_market_rag, set_smart_ask, set_chat_store, set_upload_store

    print("✅ API routes imported.")
except Exception as e:
    print(f"❌ Error importing API routes: {e}")
    sys.exit(1)

# ----------------------------------------------------------------------
# 1. Create the FastAPI Application Instance
# ----------------------------------------------------------------------
print("🏗️  Creating FastAPI application...")
app = FastAPI(
    title="Freelancer Assistant App",
    description="Multi-agent system connecting the LLM to the jobs database (Supabase). "
                "A thinking layer routes every prompt (normal | rag | database | tools); "
                "answers come only from the database rows or registered tools.",
    version="2.0.0"
)
logger.info("✅ FastAPI application created.")

# ----------------------------------------------------------------------
# 2. Initialize the Multi-Agent Pipeline
# ----------------------------------------------------------------------
logger.info("🚀 Initializing Multi-Agent RAG Pipeline...")

# ----- Step 2.0: Cloud Embeddings (NVIDIA API) -----
logger.info("Initializing Cloud Embeddings (NVIDIA API)...")
try:
    embeddings = NVIDIAEmbeddings(
        model_name=os.getenv("EMBEDDING_MODEL", "nvidia/nemotron-3.5-embed-8b"),
        api_key=os.getenv("NVIDIA_API_KEY"),
        base_url=os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
    )
    logger.info(f"Cloud embeddings ready: {embeddings.model_name}")
    logger.info("NOTE: If data/chroma_db was built with a different embedding model (e.g. BGE-M3), delete it and re-run scripts/ingest_data.py.")
except Exception as e:
    logger.error(f"Failed to initialize cloud embeddings: {e}")
    logger.error("Set NVIDIA_API_KEY in your .env and verify network access to integrate.api.nvidia.com.")
    sys.exit(1)

# ----- Step 2.1: Vector Store (Persistent) -----
logger.info("📂 Initializing Vector Store...")
try:
    vector_store = create_vector_store(
        persist_directory="./data/chroma_db",
        embeddings=embeddings,
        model_name=os.getenv("EMBEDDING_MODEL", "nvidia/nemotron-3.5-embed-8b"),
        reset_db=False
    )
    logger.info(f"✅ Vector Store initialized at: {vector_store.persist_directory}")
    logger.info(f"📊 Total documents: {vector_store.count()}")
except Exception as e:
    logger.error(f"❌ Failed to initialize Vector Store: {e}")
    sys.exit(1)

# ----- Step 2.1b: Auto-ingest sample documents when the chat index is empty -----
auto_ingest = os.getenv("AUTO_INGEST_SAMPLE", "true").strip().lower() in ("1", "true", "yes", "on")
if auto_ingest and vector_store.count() == 0:
    try:
        from src.data.sample_jobs import SAMPLE_DOCS
        vector_store.add_documents(SAMPLE_DOCS)
        logger.info("Auto-ingested %s sample document(s) into the vector store.", len(SAMPLE_DOCS))
    except Exception as e:
        logger.warning("Auto-ingest of sample documents failed: %s. Chat may return empty results.", e)

# ----- Step 2.2: Instantiate Agents -----
logger.info("🤖 Initializing Agents...")

# Retriever: REAL (semantic search over the cloud-embedded ChromaDB store)
try:
    retriever = RetrieverAgent(
        name="Retriever_Cloud",
        vector_store=vector_store,
        default_top_k=10
    )
    logger.info("Retriever Agent initialized (Cloud embeddings + ChromaDB).")
except Exception as e:
    logger.error(f"❌ Failed to initialize Retriever: {e}")
    sys.exit(1)

# Planner: REAL (Mistral Large 4 via NVIDIA API)
try:
    planner = PlannerAgent(
        name="Planner_NVIDIA",
        api_key=os.getenv("NVIDIA_LLM_API_KEY"),
        base_url=os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
        model_name=os.getenv("PLANNER_MODEL", "mistralai/mistral-large-4-1t-a52b")
    )
    logger.info("✅ Planner Agent initialized (Mistral Large 4 via NVIDIA API).")
except Exception as e:
    logger.error(f"❌ Failed to initialize Planner: {e}")
    sys.exit(1)

# Reasoner: REAL (Cloud embeddings for dedup + Cross-Encoder for rerank)
try:
    reasoner = ReasonerAgent(
        name="Reasoner_Cloud_CrossEncoder",
        embeddings=embeddings,
        cross_encoder_model_name=os.getenv("CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
        similarity_threshold=0.85
    )
    logger.info("Reasoner Agent initialized (Cloud embeddings + Cross-Encoder).")
except Exception as e:
    logger.error(f"❌ Failed to initialize Reasoner: {e}")
    sys.exit(1)

# Answer: REAL (Mistral Large 4 via NVIDIA API - cloud, no local model downloads)
try:
    answer = NVIDIAAnswerAgent(
        name="Answer_NVIDIA_Mistral",
        model_name=os.getenv("ANSWER_MODEL", "mistralai/mistral-large-4-1t-a52b"),
        api_key=os.getenv("NVIDIA_LLM_API_KEY"),
        base_url=os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
        temperature=float(os.getenv("TEMPERATURE", "0.5")),
        max_tokens=int(os.getenv("MAX_TOKENS", "4096")),
        reasoning_effort=os.getenv("REASONING_EFFORT", "high")
    )

# ----- Local Gemma layer (DISABLED - kept documented for later re-enable) -----
# If the NVIDIA cloud ever has problems, re-enable the local fallback layer:
#   1) from src.agents.answer_agent_local import LocalAnswerAgent
#   2) answer = LocalAnswerAgent(
#          name="Answer_Gemma2_Local",
#          model_name=os.getenv("ANSWER_MODEL", "google/gemma-2-2b-it"),
#          device=os.getenv("DEVICE", "cpu"),
#          temperature=float(os.getenv("TEMPERATURE", "0.3")),
#          max_new_tokens=int(os.getenv("MAX_TOKENS", "512")),
#          use_4bit_quantization=os.getenv("USE_4BIT", "True").lower() == "true"
#      )
#   3) restore .env keys: ANSWER_MODEL=google/gemma-2-2b-it, DEVICE=cpu, USE_4BIT=True
#   (needs a one-time ~1.5 GB gated Gemma download + HuggingFace license acceptance)
    logger.info("✅ Answer Agent initialized (Mistral Large 4 via NVIDIA API - CLOUD).")
except Exception as e:
    logger.error(f"❌ Failed to initialize Answer Agent: {e}")
    sys.exit(1)

# ----- Step 2.3: Initialize Cache and Memory -----
logger.info("💾 Initializing Cache and Memory...")

# Redis Cache
cache_enabled = os.getenv("CACHE_ENABLED", "True").lower() == "true"
try:
    cache = RedisCache(
        redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
        default_ttl=int(os.getenv("CACHE_TTL", "3600")),
        enabled=cache_enabled
    )
    logger.info(f"✅ Redis Cache initialized (enabled: {cache.enabled}).")
except Exception as e:
    logger.warning(f"⚠️ Redis Cache initialization failed: {e}. Cache disabled.")
    cache = RedisCache(enabled=False)

# Conversation Memory
try:
    memory = ConversationMemory(
        max_history=int(os.getenv("MAX_HISTORY", "10"))
    )
    logger.info(f"✅ Conversation Memory initialized (max_history: {memory.max_history}).")
except Exception as e:
    logger.warning(f"⚠️ Memory initialization failed: {e}. Using default.")
    memory = ConversationMemory()

# ----- Step 2.4: Build the Orchestrator (Gateway) -----
logger.info("🔧 Building Gateway Orchestrator...")
try:
    orchestrator = GatewayOrchestrator(
        retriever_agent=retriever,
        planner_agent=planner,
        reasoner_agent=reasoner,
        answer_agent=answer,
        cache=cache,
        memory=memory
    )
    logger.info("✅ Gateway Orchestrator built successfully.")
except Exception as e:
    logger.error(f"❌ Failed to build Orchestrator: {e}")
    sys.exit(1)

# ----- Step 2.5: Inject the orchestrator into the API routes -----
try:
    set_orchestrator(orchestrator)
    logger.info("✅ Orchestrator injected into API routes.")
except Exception as e:
    logger.error(f"❌ Failed to inject orchestrator: {e}")
    sys.exit(1)

# ----- Step 2.6: Inject the embeddings client into the API routes -----
try:
    set_embeddings(embeddings)
    logger.info("Embeddings client injected into API routes.")
except Exception as e:
    logger.error(f"Failed to inject embeddings: {e}")
    sys.exit(1)

# ----- Step 2.7: Market RAG (Supabase jobs -> local index -> NVIDIA answers) -----
try:
    from src.data.supabase_jobs import SupabaseJobsClient
    from src.rag.market_rag import MarketRAG

    jobs_client = SupabaseJobsClient()
    market_rag = MarketRAG(jobs_client=jobs_client, embeddings=embeddings,
                           llm_timeout=180.0)
    set_market_rag(market_rag)
    logger.info("Market RAG initialized (index builds lazily on first ask, or via /v1/market/rebuild).")

    # ----- Smart Router layer (think + optimize prompt + route) -----
    if os.getenv("ROUTER_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on"):
        try:
            from src.agents.router_agent import RouterAgent
            from src.core.smart_ask import SmartAsk

            router_agent = RouterAgent()
            smart_ask = SmartAsk(
                router=router_agent,
                market_rag=market_rag,
                jobs_client=jobs_client,
                llm_timeout=180.0,
            )
            set_smart_ask(smart_ask)
            logger.info("Smart Router initialized (/v1/ask routes normal | rag | database | tools).")
        except Exception as e:
            logger.warning("Smart Router not initialized: %s. /v1/ask will return 503.", e)
    else:
        logger.info("Smart Router disabled (ROUTER_ENABLED=false) - /v1/market/ask stays available.")

    # ----- Chat persistence (sessions + messages + long-term user memory) -----
    try:
        from src.memory.chat_store import ChatStore

        chat_store = ChatStore()
        if chat_store.ensure_tables():
            set_chat_store(chat_store)
            logger.info("Chat store ready (chat_sessions, chat_messages, user_memory).")
        else:
            logger.warning("Chat store tables unavailable - /v1/chat/* will return 503.")
    except Exception as e:
        logger.warning("Chat store not initialized: %s. /v1/chat/* will return 503.", e)
except Exception as e:
    logger.warning("Market RAG not initialized: %s. /v1/market/* endpoints will return 503.", e)

# ----- Step 2.8: File uploads (CV / resume -> Supabase Storage + uploaded_files) -----
try:
    from src.uploads.storage import UploadStorage
    from src.uploads.store import UploadStore
    from src.uploads.router import (router as uploads_router, set_upload_storage,
                                    set_upload_store as set_upload_store_api)

    upload_storage = UploadStorage()
    upload_store = UploadStore()
    if upload_store.ensure_tables():
        if not upload_storage.ensure_bucket():
            logger.warning("Uploads bucket not ensured - first upload will retry creation.")
        set_upload_storage(upload_storage)
        set_upload_store_api(upload_store)   # uploads endpoints (/v1/uploads)
        set_upload_store(upload_store)       # chat attachments (src/api/routes.py)
        app.include_router(uploads_router)
        logger.info("Uploads ready (bucket: %s, table: uploaded_files, endpoints: /v1/uploads).",
                    upload_storage.bucket)
    else:
        logger.warning("Uploads store unavailable - /v1/uploads/* will return 503.")
except Exception as e:
    logger.warning("Uploads not initialized: %s. /v1/uploads/* will return 503.", e)

# ----- Step 2.9: Tools (registry table + built-in tools; first tool: ATS) -----
try:
    from src.tools import register_builtin_tools
    from src.tools.api import router as tools_api_router

    # file_extractions table for the ATS tool (best-effort; the ATS
    # endpoints re-run ensure_table on demand when this fails).
    try:
        from src.tools.ats.store import ExtractionStore

        ExtractionStore().ensure_table()
        logger.info("Tools: file_extractions table ready.")
    except Exception as e:
        logger.warning("Tools: file_extractions table not ready: %s", e)

    tools_status = register_builtin_tools()
    app.include_router(tools_api_router)
    if tools_status.get("registered"):
        from src.tools.ats.router import router as ats_tools_router
        app.include_router(ats_tools_router)
        logger.info("Tools ready: registry=%s, seeded=%s, tools=%s "
                    "(endpoints: /v1/tools, /v1/tools/ats/*)",
                    tools_status.get("registry"), tools_status.get("seeded"),
                    tools_status.get("registered"))
    else:
        logger.warning("Tools: no built-in tools registered - /v1/tools/* "
                       "will be empty.")
except Exception as e:
    logger.warning("Tools not initialized: %s. /v1/tools/* will return 503.", e)

# ----------------------------------------------------------------------
# 3. Register API Routes
# ----------------------------------------------------------------------
try:
    app.include_router(rag_router)
    logger.info("✅ API routes registered (prefix: /v1).")
except Exception as e:
    logger.error(f"❌ Failed to register routes: {e}")
    sys.exit(1)


# ----------------------------------------------------------------------
# 4. Health Check Endpoint
# ----------------------------------------------------------------------
@app.get("/health")
async def health_check():
    """
    Health check endpoint to verify the service is running.
    Returns comprehensive system status including cache and memory.
    """
    return {
        "status": "healthy",
        "version": "1.0.0",
        "message": "Freelancer Assistant App is ready! (All features complete)",
        "vector_db_path": str(vector_store.persist_directory),
        "vector_db_documents": vector_store.count(),
        "answer_model": answer.model_name,
        "device": answer.device,
        "cache_enabled": cache.enabled if hasattr(cache, 'enabled') else False,
        "cache_stats": cache.stats() if hasattr(cache, 'stats') and cache.enabled else {"enabled": False},
        "memory_stats": memory.stats() if hasattr(memory, 'stats') else {},
        "agents": {
            "retriever": retriever.name,
            "planner": planner.name,
            "reasoner": reasoner.name,
            "answer": answer.name
        }
    }


# ----------------------------------------------------------------------
# 5. Frontend (static web console served at /{APP_NAME})
# ----------------------------------------------------------------------
logger.info("Mounting frontend web console...")
try:
    _frontend_dir = Path(__file__).parent / "frontend"
    if _frontend_dir.exists():
        from fastapi.responses import FileResponse, RedirectResponse

        # SPA catch-all: real files are served as-is; any other path under the
        # app (e.g. /{APP_NAME}/{session_id}) returns the console so deep links
        # to a conversation survive a page refresh.
        _index_file = _frontend_dir / "index.html"
        _frontend_root = str(_frontend_dir.resolve())

        @app.get("/" + APP_NAME + "/{rest:path}", include_in_schema=False)
        async def _spa_console(rest: str = ""):
            if rest:
                candidate = (_frontend_dir / rest).resolve()
                if str(candidate).startswith(_frontend_root) and candidate.is_file():
                    return FileResponse(candidate)
            return FileResponse(_index_file)

        app.mount(f"/{APP_NAME}", StaticFiles(directory=str(_frontend_dir), html=True),
                  name="frontend")

        def _app_redirect():
            return RedirectResponse(url=f"/{APP_NAME}/", status_code=307)

        # Root and every separator variant of the app name open the same app:
        # freelancer-assisatant-app | freelancerassisatantapp | freelancer_assisatant_app
        app.get("/", include_in_schema=False)(_app_redirect)
        _variants = sorted({APP_NAME, APP_NAME.replace("-", ""),
                            APP_NAME.replace("-", "_"), APP_NAME.replace("-", " ")})
        for _v in _variants:
            if _v == APP_NAME:
                continue
            app.get("/" + _v, include_in_schema=False)(_app_redirect)
            app.get("/" + _v + "/", include_in_schema=False)(_app_redirect)
        logger.info(f"Frontend mounted at /{APP_NAME} (dir: {_frontend_dir}); "
                    f"aliases: / and {[_v for _v in _variants if _v != APP_NAME]}")
    else:
        logger.warning(f"Frontend folder not found: {_frontend_dir} - skipping mount")
except Exception as e:
    logger.error(f"Failed to mount frontend: {e}")


# ----------------------------------------------------------------------
# 6. Entry point for running directly with Uvicorn
# ----------------------------------------------------------------------
if __name__ == "__main__":
    logger.info(f"🔥 Starting Uvicorn server on http://0.0.0.0:8000 (app: /{APP_NAME})")
    logger.info(f"📱 Web console: http://localhost:8000/{APP_NAME}")
    logger.info("📚 API Documentation available at http://0.0.0.0:8000/docs")
    logger.info("🏥 Health Check available at http://0.0.0.0:8000/health")
    try:
        uvicorn.run(
            "main:app",
            host="0.0.0.0",
            port=8000,
            reload=False,  # Disable reload to avoid issues
            log_level="debug" if DEBUG_MODE else "info"
        )
    except KeyboardInterrupt:
        logger.info("🛑 Server stopped by user.")
    except Exception as e:
        logger.error(f"❌ Server error: {e}")
        sys.exit(1)
