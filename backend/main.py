import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.routes import router
from src.config import configure_langsmith, get_settings
from src.embeddings import get_embedding_model
from src.rag_chain import get_llm, load_general_prompt, load_rag_prompt
from src.router import get_router_llm, load_router_prompt
from src.vectorstore import (
    invalidate_vector_store_cache,
    load_vector_store,
    vector_store_exists,
)


class _IngestStatusLogFilter(logging.Filter):
    """Suppress noisy Uvicorn access log entries for /ingest/status polling."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "/ingest/status" not in record.getMessage()


def _install_access_log_filter() -> None:
    access_logger = logging.getLogger("uvicorn.access")
    if not any(isinstance(f, _IngestStatusLogFilter) for f in access_logger.filters):
        access_logger.addFilter(_IngestStatusLogFilter())


@asynccontextmanager
async def lifespan(app: FastAPI):
    _install_access_log_filter()
    settings = get_settings()
    settings.sessions_dir.mkdir(parents=True, exist_ok=True)
    if configure_langsmith(settings):
        print(
            f"Startup: LangSmith tracing enabled (project={settings.langsmith_project})."
        )

    # Startup: preload local heavy objects when configured locally.
    try:
        if settings.embedding_provider == "huggingface":
            get_embedding_model()
        if vector_store_exists():
            load_vector_store()
        print("Startup: ready.")
    except Exception as exc:
        print(f"Startup preload failed: {exc}")

    yield

    # Shutdown: drop references.
    invalidate_vector_store_cache()
    get_embedding_model.cache_clear()
    get_llm.cache_clear()
    get_router_llm.cache_clear()
    load_rag_prompt.cache_clear()
    load_general_prompt.cache_clear()
    load_router_prompt.cache_clear()


app = FastAPI(title="RAG API", version="0.1.0", lifespan=lifespan)

# The frontend is now served by this same server, so CORS is only needed
# if you call the API from another origin. Keep it restricted.
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins_list,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1) API routes first
app.include_router(router)

# 2) Static frontend LAST: it matches every path not handled above
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")