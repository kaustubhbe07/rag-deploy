from collections.abc import Callable, Iterator
from functools import lru_cache
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from langsmith import traceable

from src.config import configure_langsmith, get_settings
from src.schemas import RAGResponse, SourceCitation
from src.vectorstore import load_vector_store, vector_store_exists, create_vector_store, rebuild_vector_store
from src.retriever import format_retrieve_documents, retrieve_documents

_settings = get_settings()
configure_langsmith(_settings)
DEFAULT_PROMPT_PATH = _settings.prompt_path
DEFAULT_CHAT_MODEL = _settings.llm_model


@lru_cache(maxsize=4)
def load_rag_prompt(prompt_path: str | Path = DEFAULT_PROMPT_PATH) -> PromptTemplate:
    path = Path(prompt_path)
    if not path.exists():
        raise FileNotFoundError(f"RAG prompt file not found: {path}")

    template_text = path.read_text(encoding="utf-8")
    return PromptTemplate(
        template=template_text,
        input_variables=["context", "chat_history", "question"],
    )


@lru_cache(maxsize=1)
def get_llm() -> ChatOllama:
    settings = get_settings()
    kwargs: dict = {
        "model": DEFAULT_CHAT_MODEL,
        "temperature": settings.llm_temperature,
        "reasoning": settings.llm_reasoning,  # tells Ollama think=False so qwen3.5:4b answers directly in content
        "num_ctx": settings.llm_num_ctx,      # prevents chunks + history from filling Ollama's smaller default ctx
    }
    if settings.ollama_base_url:
        kwargs["base_url"] = settings.ollama_base_url
    return ChatOllama(**kwargs)


def get_llm_display_name() -> str:
    model_name=DEFAULT_CHAT_MODEL
    return f"Ollama / {model_name}"

def format_chat_history(messages: list[dict])->str:

    if not messages:
        return "No previous conversation"

    lines=[]
    for message in messages:
        role=message.get("role","user")
        content=message.get("content","").strip()
        if not content:
            continue
        label="User" if role=="user" else "Assistant"
        lines.append(f"{label}: {content}")
    return "\n".join(lines) if lines else "No previous conversation."   

def extract_sources(docs: list[Document]) -> list[SourceCitation]:
   
    citations: list[SourceCitation] = []
    seen: set[tuple[str, int | None]] = set()

    for doc in docs:
        filename = doc.metadata.get("filename") or doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        key = (str(filename), page)
        if key in seen:
            continue
        seen.add(key)

        preview = doc.page_content.strip().replace("\n", " ")
        if len(preview) > 160:
            preview = preview[:157] + "..."

        section=doc.metadata.get("headings")

        citations.append(
            SourceCitation(
                filename=str(filename),
                page=page,
                preview=preview,
                section=section
            )
        )

    return citations



def _prepare_rag_call(
    question: str,
    chat_history: list[dict] | None = None,
    k: int | None = None,
) -> tuple[str, list[SourceCitation], int]:
    """Validate input, retrieve matching chunks, and build the final prompt."""
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        raise ValueError("Please enter a question.")

    history = chat_history or []

    if not vector_store_exists():
        raise FileNotFoundError(
            "No knowledge base found. Build the index first...."
        )

    vectorstore = load_vector_store()

    try:
        retrieved_docs = retrieve_documents(vectorstore, cleaned_question, k=k)
    except Exception as exc:
        raise RuntimeError(
            "Retrieval failed. Try rebuilding the knowledge base."
        ) from exc

    context = format_retrieve_documents(retrieved_docs)
    history_text = format_chat_history(history)
    prompt = load_rag_prompt()

    final_prompt = prompt.format(
        context=context,
        chat_history=history_text,
        question=cleaned_question,
    )
    return final_prompt, extract_sources(retrieved_docs), len(retrieved_docs)


def _reduce_stream_events(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Combine streamed events into a single summary output for LangSmith."""
    tokens: list[str] = []
    sources: list[SourceCitation] = []
    num_chunks = 0
    error: str | None = None

    for event in events:
        kind = event.get("type")
        if kind == "sources":
            sources = event.get("sources", [])
            num_chunks = event.get("num_chunks", 0)
        elif kind == "token":
            tokens.append(event.get("content", ""))
        elif kind == "error":
            error = event.get("detail")

    result: dict[str, Any] = {
        "answer": "".join(tokens).strip(),
        "sources": sources,
        "num_chunks": num_chunks,
    }
    if error:
        result["error"] = error
    return result


@traceable(name="rag_ask_question", run_type="chain")
def ask_question(
    question: str,
    chat_history: list[dict] | None = None,
    k: int | None = None,
) -> RAGResponse:
    final_prompt, sources, num_chunks = _prepare_rag_call(
        question, chat_history=chat_history, k=k
    )
    llm = get_llm()

    try:
        result = llm.invoke(final_prompt)
        answer = result.content if hasattr(result, "content") else str(result)
    except Exception as exc:
        raise RuntimeError(
            "The LLM failed to generate an answer. "
        ) from exc

    cleaned_answer = str(answer).strip()
    if not cleaned_answer:
        raise RuntimeError(
            "The LLM returned an empty response. Please try again."
        )

    return RAGResponse(
        answer=cleaned_answer,
        sources=sources,
        num_chunks=num_chunks,
    )


@traceable(
    name="rag_ask_question_stream",
    run_type="chain",
    reduce_fn=_reduce_stream_events,
)
def ask_question_stream(
    question: str,
    chat_history: list[dict] | None = None,
    k: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream RAG answer tokens after validating input and retrieving sources.

    Yields event dicts with `type` in {"sources", "token", "done", "error"}.
    Validation and retrieval errors raise before the first yield so HTTP handlers
    can return proper 4xx/5xx status codes prior to opening the SSE stream.
    """
    final_prompt, sources, num_chunks = _prepare_rag_call(
        question, chat_history=chat_history, k=k
    )
    yield {"type": "sources", "sources": sources, "num_chunks": num_chunks}

    llm = get_llm()
    full_parts: list[str] = []

    try:
        for chunk in llm.stream(final_prompt):
            text = chunk.content if hasattr(chunk, "content") else str(chunk)
            if text and (full_parts or text.strip()):
                full_parts.append(text)
                yield {"type": "token", "content": text}
    except Exception:
        yield {"type": "error", "detail": "The LLM failed to generate an answer."}
        return

    cleaned_answer = "".join(full_parts).strip()
    if not cleaned_answer:
        yield {
            "type": "error",
            "detail": "The LLM returned an empty response. Please try again.",
        }
        return

    yield {"type": "done", "answer": cleaned_answer, "num_chunks": num_chunks}


@traceable(
    name="build_vectorstore_index",
    run_type="chain",
    process_inputs=lambda inputs: {"rebuild": inputs.get("rebuild", False)},
)
def build_index(
    rebuild: bool = False,
    on_progress: Callable[[str], None] | None = None,
) -> dict:
    if vector_store_exists() and not rebuild:
        return {"status": "skipped", "num_files": None, "num_chunks": None}

    if rebuild:
        _, num_files, num_chunks = rebuild_vector_store(on_progress=on_progress)
    else:
        _, num_files, num_chunks = create_vector_store(on_progress=on_progress)

    return {"status": "built", "num_files": num_files, "num_chunks": num_chunks}

