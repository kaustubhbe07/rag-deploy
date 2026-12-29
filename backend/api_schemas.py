from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


# ---------- /query ----------

class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=4000)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    chat_history: list[ChatMessage] = Field(default_factory=list, max_length=20)
    k: int | None = Field(default=None, ge=1, le=20)
    route: str | None = Field(default=None, max_length=64)


class SourceCitationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    filename: str
    page: int | None = None
    section: list[str] = Field(default_factory=list)
    preview: str = ""


class QueryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    answer: str
    sources: list[SourceCitationOut] = Field(default_factory=list)
    num_chunks: int = 0
    route: str | None = None


# ---------- /health ----------

class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    index_exists: bool
    document_count: int
    llm_model: str
    embedding_model: str


# ---------- /documents ----------

class DocumentInfo(BaseModel):
    filename: str
    size_bytes: int


class DocumentListResponse(BaseModel):
    documents: list[DocumentInfo]


class UploadResponse(BaseModel):
    saved: list[str]
    rejected: list[str] = Field(default_factory=list)  # unsupported type or too large


class DeleteResponse(BaseModel):
    deleted: str


# ---------- /ingest ----------

class IngestRequest(BaseModel):
    rebuild: bool = False


class IngestStatus(BaseModel):
    state: Literal["idle", "running", "done", "failed"] = "idle"
    message: str = ""
    num_files: int | None = None
    num_chunks: int | None = None
    error: str | None = None


# ---------- errors ----------

class ErrorResponse(BaseModel):
    detail: str