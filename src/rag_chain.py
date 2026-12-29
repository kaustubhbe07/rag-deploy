from collections.abc import Callable, Iterator
from functools import lru_cache
import inspect
import logging
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import PromptTemplate
from langsmith import traceable

from src.config import configure_langsmith, get_settings
from src.router import bind_route_handler, classify_route, get_route
from src.schemas import RAGResponse, SourceCitation
from src.vectorstore import load_vector_store, vector_store_exists, create_vector_store, rebuild_vector_store
from src.retriever import format_retrieve_documents, retrieve_documents

_settings = get_settings()
configure_langsmith(_settings)
logger = logging.getLogger(__name__)
DEFAULT_PROMPT_PATH = _settings.prompt_path
DEFAULT_GENERAL_PROMPT_PATH = _settings.general_prompt_path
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


@lru_cache(maxsize=4)
def load_general_prompt(prompt_path: str | Path = DEFAULT_GENERAL_PROMPT_PATH) -> PromptTemplate:
    """Load and cache the prompt template used for non-RAG general queries."""
    path = Path(prompt_path)
    if not path.exists():
        raise FileNotFoundError(f"General prompt file not found: {path}")

    template_text = path.read_text(encoding="utf-8")
    return PromptTemplate(
        template=template_text,
        input_variables=["chat_history", "question"],
    )


@lru_cache(maxsize=1)
def get_llm() -> BaseChatModel:
    settings = get_settings()

    if settings.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        api_key = settings.resolved_llm_api_key
        if not api_key:
            raise RuntimeError(
                "LLM_API_KEY (or GROQ_API_KEY / XAI_API_KEY / OPENAI_API_KEY) "
                "is required when LLM_PROVIDER=openai."
            )
        openai_kwargs: dict[str, Any] = {
            "model": settings.llm_model,
            "temperature": settings.llm_temperature,
            "api_key": api_key,
            "streaming": True,
        }
        if settings.llm_base_url.strip():
            openai_kwargs["base_url"] = settings.llm_base_url.strip()
        return ChatOpenAI(**openai_kwargs)

    from langchain_ollama import ChatOllama

    kwargs: dict = {
        "model": settings.llm_model,
        "temperature": settings.llm_temperature,
        "reasoning": settings.llm_reasoning,  # tells Ollama think=False so qwen3.5:4b answers directly in content
        "num_ctx": settings.llm_num_ctx,      # prevents chunks + history from filling Ollama's smaller default ctx
    }
    if settings.ollama_base_url:
        kwargs["base_url"] = settings.ollama_base_url
    return ChatOllama(**kwargs)


def get_llm_display_name() -> str:
    settings = get_settings()
    model_name = settings.llm_model
    if settings.llm_provider == "openai":
        base = settings.llm_base_url.lower()
        if "groq.com" in base:
            provider = "Groq"
        elif "x.ai" in base:
            provider = "xAI Grok"
        elif "openrouter.ai" in base:
            provider = "OpenRouter"
        else:
            provider = "OpenAI"
        return f"{provider} / {model_name}"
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
    vectorstore_dir: str | Path | None = None,
) -> tuple[str, list[SourceCitation], int]:
    """Validate input, retrieve matching chunks, and build the final prompt."""
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        raise ValueError("Please enter a question.")

    history = chat_history or []

    store_dir = vectorstore_dir if vectorstore_dir is not None else get_settings().vectorstore_dir
    if not vector_store_exists(store_dir):
        raise FileNotFoundError(
            "No knowledge base found. Upload documents and build the index first."
        )

    vectorstore = load_vector_store(store_dir)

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


def _prepare_general_call(
    question: str,
    chat_history: list[dict] | None = None,
    k: int | None = None,
) -> tuple[str, list[SourceCitation], int]:
    """Validate input and build a general conversational prompt without retrieval."""
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        raise ValueError("Please enter a question.")

    history_text = format_chat_history(chat_history or [])
    prompt = load_general_prompt()
    final_prompt = prompt.format(
        chat_history=history_text,
        question=cleaned_question,
    )
    return final_prompt, [], 0


_BUILTIN_ROUTE_HANDLERS = {
    "general_query": _prepare_general_call,
    "rag_query": _prepare_rag_call,
}


def register_default_route_handlers() -> None:
    """Bind built-in prepare handlers to any unbound default routes."""
    for route_name, handler in _BUILTIN_ROUTE_HANDLERS.items():
        route_cfg = get_route(route_name)
        if route_cfg is not None and route_cfg.prepare_fn is None:
            bind_route_handler(route_name, handler)


register_default_route_handlers()


def _prepare_query_call(
    question: str,
    chat_history: list[dict] | None = None,
    k: int | None = None,
    route_override: str | None = None,
    vectorstore_dir: str | Path | None = None,
) -> tuple[str, list[SourceCitation], int, str]:
    """Route the query and prepare the prompt/context for the chosen route."""
    register_default_route_handlers()
    decision = classify_route(
        question,
        chat_history=chat_history,
        route_override=route_override,
    )
    route_cfg = get_route(decision.route)
    if route_cfg is None or route_cfg.prepare_fn is None:
        raise RuntimeError(f"Route '{decision.route}' has no handler configured.")

    handler_kwargs: dict[str, Any] = {
        "chat_history": chat_history,
        "k": k,
    }
    params = inspect.signature(route_cfg.prepare_fn).parameters
    if "vectorstore_dir" in params:
        handler_kwargs["vectorstore_dir"] = vectorstore_dir

    final_prompt, sources, num_chunks = route_cfg.prepare_fn(
        question,
        **handler_kwargs,
    )
    return final_prompt, sources, num_chunks, decision.route


def _reduce_stream_events(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Combine streamed events into a single summary output for LangSmith."""
    tokens: list[str] = []
    sources: list[SourceCitation] = []
    num_chunks = 0
    route: str | None = None
    error: str | None = None

    for event in events:
        kind = event.get("type")
        if kind == "sources":
            sources = event.get("sources", [])
            num_chunks = event.get("num_chunks", 0)
            route = event.get("route") or route
        elif kind == "token":
            tokens.append(event.get("content", ""))
        elif kind == "done":
            route = event.get("route") or route
        elif kind == "error":
            error = event.get("detail")

    result: dict[str, Any] = {
        "answer": "".join(tokens).strip(),
        "sources": sources,
        "num_chunks": num_chunks,
        "route": route,
    }
    if error:
        result["error"] = error
    return result


def _extract_chunk_text(chunk: Any) -> str:
    """Normalize text from a streamed or invoked LangChain message chunk."""
    content = chunk.content if hasattr(chunk, "content") else chunk
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return str(content)


def _format_llm_error(exc: Exception) -> str:
    """Return a safe, actionable error message while hiding raw credentials."""
    status_code = getattr(exc, "status_code", None)
    if status_code in (401, 403):
        return (
            f"The LLM request was rejected ({status_code}). "
            "Check LLM_API_KEY and provider permissions."
        )
    if status_code == 404:
        return (
            "The configured LLM model or endpoint was not found (404). "
            "Check LLM_MODEL and LLM_BASE_URL."
        )
    if status_code == 429:
        return (
            "The LLM provider rate-limited or exceeded quota (429). "
            "Please wait and try again or check your API quota."
        )

    err_type = type(exc).__name__
    err_lower = f"{err_type} {exc}".lower()
    if "connect" in err_lower or "timeout" in err_lower:
        return (
            "Could not connect to the LLM service. "
            "Check LLM_PROVIDER, LLM_BASE_URL / OLLAMA_BASE_URL, and network access."
        )

    return f"The LLM failed to generate an answer ({err_type}). Check server logs for details."


@traceable(name="rag_ask_question", run_type="chain")
def ask_question(
    question: str,
    chat_history: list[dict] | None = None,
    k: int | None = None,
    route: str | None = None,
    vectorstore_dir: str | Path | None = None,
) -> RAGResponse:
    final_prompt, sources, num_chunks, selected_route = _prepare_query_call(
        question,
        chat_history=chat_history,
        k=k,
        route_override=route,
        vectorstore_dir=vectorstore_dir,
    )
    llm = get_llm()

    try:
        result = llm.invoke(final_prompt)
        answer = _extract_chunk_text(result)
    except Exception as exc:
        logger.exception("LLM invoke failed")
        print(f"[LLM Error] {type(exc).__name__}: {exc}", flush=True)
        raise RuntimeError(_format_llm_error(exc)) from exc

    cleaned_answer = answer.strip()
    if not cleaned_answer:
        raise RuntimeError(
            "The LLM returned an empty response. Please try again."
        )

    return RAGResponse(
        answer=cleaned_answer,
        sources=sources,
        num_chunks=num_chunks,
        route=selected_route,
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
    route: str | None = None,
    vectorstore_dir: str | Path | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream answer tokens after routing, validating input, and preparing context.

    Yields event dicts with `type` in {"sources", "token", "done", "error"}.
    Validation and retrieval errors raise before the first yield so HTTP handlers
    can return proper 4xx/5xx status codes prior to opening the SSE stream.
    """
    final_prompt, sources, num_chunks, selected_route = _prepare_query_call(
        question,
        chat_history=chat_history,
        k=k,
        route_override=route,
        vectorstore_dir=vectorstore_dir,
    )
    llm = get_llm()

    yield {
        "type": "sources",
        "sources": sources,
        "num_chunks": num_chunks,
        "route": selected_route,
    }

    full_parts: list[str] = []

    try:
        for chunk in llm.stream(final_prompt):
            text = _extract_chunk_text(chunk)
            if text and (full_parts or text.strip()):
                full_parts.append(text)
                yield {"type": "token", "content": text}
    except Exception as exc:
        logger.exception("LLM stream failed")
        print(f"[LLM Error] {type(exc).__name__}: {exc}", flush=True)
        yield {"type": "error", "detail": _format_llm_error(exc)}
        return

    cleaned_answer = "".join(full_parts).strip()
    if not cleaned_answer:
        yield {
            "type": "error",
            "detail": "The LLM returned an empty response. Please try again.",
        }
        return

    yield {
        "type": "done",
        "answer": cleaned_answer,
        "num_chunks": num_chunks,
        "route": selected_route,
    }


@traceable(
    name="build_vectorstore_index",
    run_type="chain",
    process_inputs=lambda inputs: {"rebuild": inputs.get("rebuild", False)},
)
def build_index(
    rebuild: bool = False,
    on_progress: Callable[[str], None] | None = None,
    documents_dir: str | Path | None = None,
    vectorstore_dir: str | Path | None = None,
) -> dict:
    settings = get_settings()
    docs_dir = documents_dir if documents_dir is not None else settings.documents_dir
    store_dir = vectorstore_dir if vectorstore_dir is not None else settings.vectorstore_dir

    if vector_store_exists(store_dir) and not rebuild:
        return {"status": "skipped", "num_files": None, "num_chunks": None}

    if rebuild:
        _, num_files, num_chunks = rebuild_vector_store(
            documents_dir=docs_dir,
            persist_directory=store_dir,
            on_progress=on_progress,
        )
    else:
        _, num_files, num_chunks = create_vector_store(
            documents_directory=docs_dir,
            persists_directory=store_dir,
            on_progress=on_progress,
        )

    return {"status": "built", "num_files": num_files, "num_chunks": num_chunks}

