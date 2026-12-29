import shutil
import threading
from collections.abc import Callable
from pathlib import Path
from src.config import get_settings
from src.loaders import load_documents
from src.chunking import chunk_documents
from src.embeddings import get_embedding_model
from langchain_community.vectorstores import FAISS

_settings = get_settings()
DEFAULT_VECTORSTORE_DIR = _settings.vectorstore_dir
DEFAULT_DOCUMENTS_DIR = _settings.documents_dir
INDEX_NAME = "index"

def vector_store_exists(persist_directory:str|Path=DEFAULT_VECTORSTORE_DIR):
    folder=Path(persist_directory)
    # FAISS.save_local writes files such as index.faiss and index.pkl.
    return (folder/f"{INDEX_NAME}.faiss").exists() and (folder/f"{INDEX_NAME}.pkl").exists()


def create_vector_store(
        documents_directory:str|Path= DEFAULT_DOCUMENTS_DIR,
        persists_directory: str|Path= DEFAULT_VECTORSTORE_DIR,
        on_progress: Callable[[str], None] | None = None,
)->tuple[FAISS,int,int]:

    #1) Load raw documents
    if on_progress:
        on_progress("Loading and parsing documents...")
    documents=load_documents(str(documents_directory))
    num_files=len(documents)

    #2) Split into chunks
    if on_progress:
        on_progress(f"Chunking {num_files} document(s)...")
    chunks=chunk_documents(documents=documents)

    try:
        #3) Create Embeddings and store in FAISS
        if on_progress:
            on_progress(f"Generating embeddings for {len(chunks)} chunks...")
        emb_model=get_embedding_model()
        vector_store=FAISS.from_documents(
            documents=chunks,
            embedding=emb_model
        )
    except Exception as exc:
        raise RuntimeError(
            "Failed to create embeddings or build the FAISS index. "
        ) from exc

    # 4) Persist the index so we can reload it later without rebuilding.
    if on_progress:
        on_progress("Saving vector store...")
    persist_path = Path(persists_directory)
    persist_path.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(persist_path), index_name=INDEX_NAME)

    invalidate_vector_store_cache(persist_path)

    return vector_store, num_files, len(chunks)

_store_cache: dict[str, FAISS] = {}
_store_lock = threading.Lock()


def _cache_key(persist_directory: str | Path) -> str:
    return str(Path(persist_directory).resolve())


def invalidate_vector_store_cache(persist_directory: str | Path | None = None) -> None:
    """Drop one (or all) in-memory indexes so the next load reads from disk."""
    with _store_lock:
        if persist_directory is None:
            _store_cache.clear()
        else:
            _store_cache.pop(_cache_key(persist_directory), None)

def load_vector_store(persist_directory: str | Path = DEFAULT_VECTORSTORE_DIR) -> FAISS:
    key = _cache_key(persist_directory)

    with _store_lock:
        cached = _store_cache.get(key)
        if cached is not None:
            return cached

        try:
            vectorstore = FAISS.load_local(
                folder_path=str(persist_directory),
                embeddings=get_embedding_model(),
                index_name=INDEX_NAME,
                allow_dangerous_deserialization=True,
            )
        except FileNotFoundError:
            raise
        except Exception as exc:
            raise RuntimeError(
                "Failed to load the FAISS knowledge base. "
                "Try rebuilding the knowledge base."
            ) from exc

        _store_cache[key] = vectorstore
        return vectorstore        




def rebuild_vector_store(
    documents_dir: str | Path = DEFAULT_DOCUMENTS_DIR,
    persist_directory: str | Path = DEFAULT_VECTORSTORE_DIR,
    on_progress: Callable[[str], None] | None = None,
) -> tuple[FAISS, int, int]:
    if on_progress:
        on_progress("Clearing previous index...")
    clear_vector_store(persist_directory)
    return create_vector_store(documents_dir, persist_directory, on_progress=on_progress)


def clear_vector_store(persist_directory: str | Path = DEFAULT_VECTORSTORE_DIR) -> None:
    invalidate_vector_store_cache(persist_directory)
    folder = Path(persist_directory)
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True, exist_ok=True)

