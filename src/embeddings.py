from functools import lru_cache
from typing import Any

from langchain_core.embeddings import Embeddings

from src.config import get_settings

_settings = get_settings()
EMBEDDING_MODEL = _settings.embedding_model
DEVICE = _settings.embedding_device
BATCH_SIZE = _settings.embedding_batch_size


def get_embedding_display_name() -> str:
    """Return a human-readable embedding provider/model label."""
    settings = get_settings()
    provider_labels = {
        "huggingface": "HuggingFace",
        "google_genai": "Gemini",
        "openai": "OpenAI",
    }
    label = provider_labels.get(settings.embedding_provider, settings.embedding_provider)
    return f"{label} / {settings.embedding_model}"


@lru_cache(maxsize=1)
def get_embedding_model() -> Embeddings:
    """Load the configured embedding provider once per process."""
    settings = get_settings()
    provider = settings.embedding_provider

    if provider == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={"device": settings.embedding_device},
            encode_kwargs={
                "normalize_embeddings": True,
                "batch_size": settings.embedding_batch_size,
            },
        )

    if provider == "google_genai":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        api_key = settings.resolved_embedding_api_key
        if not api_key:
            raise RuntimeError(
                "EMBEDDING_API_KEY (or GEMINI_API_KEY / GOOGLE_API_KEY) is required "
                "when EMBEDDING_PROVIDER=google_genai."
            )
        return GoogleGenerativeAIEmbeddings(
            model=settings.embedding_model,
            google_api_key=api_key,
        )

    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        api_key = settings.resolved_embedding_api_key
        if not api_key:
            raise RuntimeError(
                "EMBEDDING_API_KEY (or OPENAI_API_KEY) is required "
                "when EMBEDDING_PROVIDER=openai."
            )
        kwargs: dict[str, Any] = {
            "model": settings.embedding_model,
            "api_key": api_key,
        }
        if settings.embedding_base_url.strip():
            kwargs["base_url"] = settings.embedding_base_url.strip()
        return OpenAIEmbeddings(**kwargs)

    raise ValueError(f"Unsupported EMBEDDING_PROVIDER: {provider}")

