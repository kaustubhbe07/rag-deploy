from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

from src.config import get_settings
from src.schemas import RAGResponse, SourceCitation
from src.vectorstore import load_vector_store, vector_store_exists, create_vector_store, rebuild_vector_store
from src.retriever import format_retrieve_documents, retrieve_documents

_settings = get_settings()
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



def ask_question(
    question: str,
    chat_history: list[dict] | None = None,
    k: int | None = None,
) -> RAGResponse:
    
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        raise ValueError("Please enter a question.")

    history = chat_history or []

    if not vector_store_exists():
        raise FileNotFoundError(
            "No knowledge base found. Build the index first...."
        )

    # Load knowledge base and retrieve relevant chunks for this question.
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
    llm = get_llm()

    
    final_prompt = prompt.format(
        context=context,
        chat_history=history_text,
        question=cleaned_question,
    )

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
        sources=extract_sources(retrieved_docs),
        num_chunks=len(retrieved_docs),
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

