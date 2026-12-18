import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM (Ollama)
    llm_model: str = "qwen3.5:4b"
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_num_ctx: int = Field(default=8192, ge=512)
    llm_reasoning: bool = False
    ollama_base_url: str = ""

    # Embeddings
    embedding_model: str = "BAAI/bge-m3"
    embedding_device: str = "cpu"
    embedding_batch_size: int = Field(default=8, ge=1)

    # Chunking
    chunk_max_tokens: int = Field(default=512, ge=64)

    # Retrieval
    retriever_k: int = Field(default=6, ge=1, le=20)
    retriever_fetch_k: int = Field(default=20, ge=1)
    retriever_lambda_mult: float = Field(default=0.7, ge=0.0, le=1.0)
    retriever_score_threshold: float = Field(default=0.2, ge=0.0, le=1.0)

    # Storage & Prompts
    documents_dir: Path = Path("data/documents")
    vectorstore_dir: Path = Path("data/vectorstore")
    prompt_path: Path = Path("prompts/rag_prompt.txt")

    # Backend API
    max_upload_mb: int = Field(default=20, ge=1)
    cors_origins: str = "http://localhost:8000,http://127.0.0.1:8000"

    # Observability (LangSmith)
    langsmith_tracing: bool = False
    langsmith_api_key: str = ""
    langsmith_project: str = "local-knowledge-rag"
    langsmith_endpoint: str = "https://api.smith.langchain.com"

    @property
    def cors_origins_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()


def configure_langsmith(settings: Settings | None = None) -> bool:
    """Sync LangSmith settings from `.env` into process environment variables.

    Returns True when LangSmith tracing is active, False otherwise.
    """
    cfg = settings or get_settings()
    if cfg.langsmith_tracing and cfg.langsmith_api_key.strip():
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_API_KEY"] = cfg.langsmith_api_key.strip()
        os.environ["LANGSMITH_PROJECT"] = cfg.langsmith_project.strip() or "local-knowledge-rag"
        os.environ["LANGSMITH_ENDPOINT"] = (
            cfg.langsmith_endpoint.strip() or "https://api.smith.langchain.com"
        )
        return True

    if cfg.langsmith_tracing and not cfg.langsmith_api_key.strip():
        print(
            "Startup warning: LANGSMITH_TRACING=true but LANGSMITH_API_KEY is empty. "
            "LangSmith tracing disabled."
        )

    os.environ["LANGSMITH_TRACING"] = "false"
    return False
