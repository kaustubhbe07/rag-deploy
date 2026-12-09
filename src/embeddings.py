from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings

from src.config import get_settings

_settings = get_settings()
EMBEDDING_MODEL = _settings.embedding_model
DEVICE = _settings.embedding_device
BATCH_SIZE = _settings.embedding_batch_size


@lru_cache(maxsize=1)
def get_embedding_model() -> HuggingFaceEmbeddings:
    """Load bge-m3 once per process and reuse it on every later call."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": DEVICE},
        encode_kwargs={
            "normalize_embeddings": True,
            "batch_size": BATCH_SIZE,
        },
    )

