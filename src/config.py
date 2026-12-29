import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM (Ollama or OpenAI-compatible: Groq, xAI Grok, OpenAI, OpenRouter)
    llm_provider: Literal["ollama", "openai"] = "ollama"
    llm_model: str = "qwen3.5:4b"
    llm_api_key: str = ""
    llm_base_url: str = ""
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_num_ctx: int = Field(default=8192, ge=512)
    llm_reasoning: bool = False
    ollama_base_url: str = ""

    # Embeddings (local HuggingFace, Google Gemini, or OpenAI-compatible)
    embedding_provider: Literal["huggingface", "google_genai", "openai"] = "huggingface"
    embedding_model: str = "BAAI/bge-m3"
    embedding_api_key: str = ""
    embedding_base_url: str = ""
    embedding_device: str = "cpu"
    embedding_batch_size: int = Field(default=8, ge=1)

    # Document Parsing & Chunking
    parser_mode: Literal["auto", "docling", "lightweight"] = "auto"
    chunk_max_tokens: int = Field(default=512, ge=64)

    # Retrieval
    retriever_k: int = Field(default=6, ge=1, le=20)
    retriever_fetch_k: int = Field(default=20, ge=1)
    retriever_lambda_mult: float = Field(default=0.7, ge=0.0, le=1.0)
    retriever_score_threshold: float = Field(default=0.2, ge=0.0, le=1.0)

    # Storage & Prompts
    documents_dir: Path = Path("data/documents")
    vectorstore_dir: Path = Path("data/vectorstore")
    sessions_dir: Path = Path("data/sessions")
    prompt_path: Path = Path("prompts/rag_prompt.txt")
    general_prompt_path: Path = Path("prompts/general_prompt.txt")
    router_prompt_path: Path = Path("prompts/router_prompt.txt")

    # Query Router
    router_enabled: bool = True
    router_default_route: str = "rag_query"
    router_model: str = ""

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

    @property
    def resolved_llm_api_key(self) -> str:
        if self.llm_api_key.strip():
            return self.llm_api_key.strip()
        base = self.llm_base_url.lower()
        if "groq.com" in base and os.getenv("GROQ_API_KEY"):
            return os.environ["GROQ_API_KEY"].strip()
        if "x.ai" in base and os.getenv("XAI_API_KEY"):
            return os.environ["XAI_API_KEY"].strip()
        for env_name in ("OPENAI_API_KEY", "GROQ_API_KEY", "XAI_API_KEY"):
            val = os.getenv(env_name, "").strip()
            if val:
                return val
        return ""

    @property
    def resolved_embedding_api_key(self) -> str:
        if self.embedding_api_key.strip():
            return self.embedding_api_key.strip()
        if self.embedding_provider == "google_genai":
            for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
                val = os.getenv(env_name, "").strip()
                if val:
                    return val
        elif self.embedding_provider == "openai":
            val = os.getenv("OPENAI_API_KEY", "").strip()
            if val:
                return val
        return ""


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
