import itertools
import json
from pathlib import Path
import re
import threading
from collections.abc import Iterator
from fastapi import APIRouter, BackgroundTasks, File, Header, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from backend.api_schemas import (
    DeleteResponse,
    DocumentInfo,
    DocumentListResponse,
    ErrorResponse,
    HealthResponse,
    IngestRequest,
    IngestStatus,
    QueryRequest,
    QueryResponse,
    SourceCitationOut,
    UploadResponse,
)
from src.config import get_settings
from src.embeddings import get_embedding_display_name
from src.loaders import SUPPORTED_EXTENSIONS
from src.rag_chain import ask_question, ask_question_stream, build_index, get_llm_display_name
from src.vectorstore import vector_store_exists

MAX_UPLOAD_BYTES = get_settings().max_upload_bytes
CHUNK_SIZE = 1024 * 1024  # 1 MB
_SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{8,64}$")

router = APIRouter()


def _resolve_workspace(x_session_id: str | None) -> tuple[str, Path, Path]:
    """Resolve isolated document and vectorstore directories for a session."""
    settings = get_settings()
    if x_session_id is None or not x_session_id.strip():
        return "default", settings.documents_dir, settings.vectorstore_dir

    session_id = x_session_id.strip()
    if not _SESSION_ID_PATTERN.match(session_id):
        raise HTTPException(
            status_code=400,
            detail="Invalid X-Session-Id header. Use 8-64 alphanumeric, '-' or '_' characters.",
        )

    session_root = settings.sessions_dir / session_id
    return session_id, session_root / "documents", session_root / "vectorstore"


def count_documents(folder: Path | None = None) -> int:
    """Count supported files in the documents folder (0 if it doesn't exist)."""
    target_folder = folder if folder is not None else get_settings().documents_dir
    if not target_folder.is_dir():
        return 0
    return sum(
        1
        for p in target_folder.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


@router.get("/health", response_model=HealthResponse)
def health(
    x_session_id: str | None = Header(default=None, alias="X-Session-Id"),
) -> HealthResponse:
    _, docs_dir, store_dir = _resolve_workspace(x_session_id)
    return HealthResponse(
        index_exists=vector_store_exists(store_dir),
        document_count=count_documents(docs_dir),
        llm_model=get_llm_display_name(),
        embedding_model=get_embedding_display_name(),
    )


@router.post(
    "/query",
    response_model=QueryResponse,
    responses={
        400: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
def query(
    req: QueryRequest,
    x_session_id: str | None = Header(default=None, alias="X-Session-Id"),
) -> QueryResponse:
    _, _, store_dir = _resolve_workspace(x_session_id)
    try:
        result = ask_question(
            req.question,
            chat_history=[m.model_dump() for m in req.chat_history],
            k=req.k,
            route=req.route,
            vectorstore_dir=store_dir,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    return QueryResponse.model_validate(result)


def _format_sse(event_type: str, payload: dict) -> str:
    return f"event: {event_type}\ndata: {json.dumps(payload)}\n\n"


@router.post(
    "/query/stream",
    responses={
        400: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
def query_stream(
    req: QueryRequest,
    x_session_id: str | None = Header(default=None, alias="X-Session-Id"),
) -> StreamingResponse:
    _, _, store_dir = _resolve_workspace(x_session_id)
    stream = ask_question_stream(
        req.question,
        chat_history=[m.model_dump() for m in req.chat_history],
        k=req.k,
        route=req.route,
        vectorstore_dir=store_dir,
    )

    try:
        # Run validation and retrieval before starting the SSE stream.
        first_event = next(stream)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    def event_generator() -> Iterator[str]:
        for event in itertools.chain([first_event], stream):
            event_type = event["type"]
            if event_type == "sources":
                payload = {
                    "sources": [
                        SourceCitationOut.model_validate(s).model_dump()
                        for s in event.get("sources", [])
                    ],
                    "num_chunks": event.get("num_chunks", 0),
                    "route": event.get("route"),
                }
            else:
                payload = {k: v for k, v in event.items() if k != "type"}
            yield _format_sse(event_type, payload)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )




def _safe_name(filename: str | None) -> str | None:
    """Return a bare, supported filename, or None if it isn't acceptable."""
    name = Path(filename or "").name
    if not name or Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
        return None
    return name


@router.get("/documents", response_model=DocumentListResponse)
def list_documents(
    x_session_id: str | None = Header(default=None, alias="X-Session-Id"),
) -> DocumentListResponse:
    _, folder, _ = _resolve_workspace(x_session_id)
    if not folder.is_dir():
        return DocumentListResponse(documents=[])

    docs = [
        DocumentInfo(filename=p.name, size_bytes=p.stat().st_size)
        for p in sorted(folder.iterdir())
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return DocumentListResponse(documents=docs)


@router.post(
    "/documents",
    response_model=UploadResponse,
    responses={400: {"model": ErrorResponse}},
)
def upload_documents(
    files: list[UploadFile] = File(...),
    x_session_id: str | None = Header(default=None, alias="X-Session-Id"),
) -> UploadResponse:
    _, docs_dir, _ = _resolve_workspace(x_session_id)
    docs_dir.mkdir(parents=True, exist_ok=True)

    saved: list[str] = []
    rejected: list[str] = []

    for upload in files:
        name = _safe_name(upload.filename)
        if name is None:
            rejected.append(upload.filename or "unnamed")
            continue

        target = docs_dir / name
        size = 0
        too_large = False

        with open(target, "wb") as out:
            while chunk := upload.file.read(CHUNK_SIZE):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    too_large = True
                    break
                out.write(chunk)

        if too_large:
            target.unlink(missing_ok=True)
            rejected.append(name)
        else:
            saved.append(name)

    if not saved:
        raise HTTPException(
            status_code=400,
            detail="No files saved. Only PDF and DOCX files up to 20 MB are accepted.",
        )

    return UploadResponse(saved=saved, rejected=rejected)


@router.delete(
    "/documents/{filename}",
    response_model=DeleteResponse,
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
)
def delete_document(
    filename: str,
    x_session_id: str | None = Header(default=None, alias="X-Session-Id"),
) -> DeleteResponse:
    _, docs_dir, _ = _resolve_workspace(x_session_id)
    name = _safe_name(filename)
    if name is None or name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    target = docs_dir / name
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"Document not found: {name}")

    target.unlink()
    return DeleteResponse(deleted=name)


_ingest_lock = threading.Lock()
_ingest_statuses: dict[str, IngestStatus] = {}


def _set_ingest_message(session_key: str, message: str) -> None:
    """Update the in-flight status message while an ingest build is running."""
    print(f"[Ingest:{session_key}] {message}", flush=True)
    with _ingest_lock:
        current = _ingest_statuses.get(session_key)
        if current and current.state == "running":
            _ingest_statuses[session_key] = IngestStatus(state="running", message=message)


def _run_ingest(
    session_key: str,
    docs_dir: Path,
    store_dir: Path,
    rebuild: bool,
) -> None:
    """Background task: build the index for a session and record the outcome."""
    try:
        summary = build_index(
            rebuild=rebuild,
            on_progress=lambda msg: _set_ingest_message(session_key, msg),
            documents_dir=docs_dir,
            vectorstore_dir=store_dir,
        )
        if summary["status"] == "skipped":
            result = IngestStatus(
                state="done",
                message="Index already exists. Use rebuild to force a new one.",
            )
        else:
            result = IngestStatus(
                state="done",
                message="Knowledge base built.",
                num_files=summary["num_files"],
                num_chunks=summary["num_chunks"],
            )
        print(
            f"[Ingest:{session_key}] {result.message} "
            f"(files={result.num_files}, chunks={result.num_chunks})",
            flush=True,
        )
    except Exception as exc:
        result = IngestStatus(state="failed", message="Build failed.", error=str(exc))
        print(f"[Ingest:{session_key}] Build failed: {exc}", flush=True)

    with _ingest_lock:
        _ingest_statuses[session_key] = result


@router.post(
    "/ingest",
    response_model=IngestStatus,
    status_code=202,
    responses={409: {"model": ErrorResponse}},
)
def start_ingest(
    background_tasks: BackgroundTasks,
    req: IngestRequest = IngestRequest(),
    x_session_id: str | None = Header(default=None, alias="X-Session-Id"),
) -> IngestStatus:
    session_key, docs_dir, store_dir = _resolve_workspace(x_session_id)
    with _ingest_lock:
        existing = _ingest_statuses.get(session_key)
        if existing and existing.state == "running":
            raise HTTPException(status_code=409, detail="A build is already running.")
        current = IngestStatus(state="running", message="Building knowledge base...")
        _ingest_statuses[session_key] = current

    background_tasks.add_task(_run_ingest, session_key, docs_dir, store_dir, req.rebuild)
    return current


@router.get("/ingest/status", response_model=IngestStatus)
def ingest_status(
    x_session_id: str | None = Header(default=None, alias="X-Session-Id"),
) -> IngestStatus:
    session_key, _, _ = _resolve_workspace(x_session_id)
    with _ingest_lock:
        return _ingest_statuses.get(session_key, IngestStatus())
