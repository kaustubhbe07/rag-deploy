from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_core.vectorstores import VectorStoreRetriever
from langsmith import traceable

from src.config import get_settings

_settings = get_settings()
DEFAULT_K = _settings.retriever_k
DEFAULT_FETCH_K = _settings.retriever_fetch_k
DEFAULT_LAMBDA_MULT = _settings.retriever_lambda_mult
DEFAULT_SCORE_THRESHOLD = _settings.retriever_score_threshold


def create_retriever(
    vector_store: FAISS,
    k: int | None = None,
    fetch_k: int | None = None,
    lambda_mult: float | None = None,
) -> VectorStoreRetriever:
    k = k or DEFAULT_K
    fetch_k = max(fetch_k or DEFAULT_FETCH_K, k * 3)
    lambda_mult = DEFAULT_LAMBDA_MULT if lambda_mult is None else lambda_mult
    return vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": k,
            "fetch_k": fetch_k,
            "lambda_mult": lambda_mult,
        },
    )


@traceable(
    name="faiss_mmr_retrieve",
    run_type="retriever",
    process_inputs=lambda inputs: {k: v for k, v in inputs.items() if k != "vector_store"},
)
def retrieve_documents(
    vector_store: FAISS,
    query: str,
    k: int | None = None,
    fetch_k: int | None = None,
    lambda_mult: float | None = None,
    score_threshold: float | None = None,
) -> list[Document]:
    """Retrieve diverse chunks via MMR and filter out low-relevance matches."""
    k = k or DEFAULT_K
    fetch_k = max(fetch_k or DEFAULT_FETCH_K, k * 3)
    lambda_mult = DEFAULT_LAMBDA_MULT if lambda_mult is None else lambda_mult
    threshold = DEFAULT_SCORE_THRESHOLD if score_threshold is None else score_threshold

    if vector_store.embeddings is None:
        return create_retriever(
            vector_store, k=k, fetch_k=fetch_k, lambda_mult=lambda_mult
        ).invoke(query)

    query_embedding = vector_store.embeddings.embed_query(query)
    docs_and_distances = vector_store.max_marginal_relevance_search_with_score_by_vector(
        query_embedding,
        k=k,
        fetch_k=fetch_k,
        lambda_mult=lambda_mult,
    )

    relevance_fn = vector_store._select_relevance_score_fn()
    return [
        doc
        for doc, distance in docs_and_distances
        if relevance_fn(float(distance)) >= threshold
    ]

def format_page_label(pages: list[int]) -> str:
  if not pages:
    return "Page: N/A"
  if len(pages) == 1:
    return f"Page: {pages[0]}"
  # Check if pages are consecutive (e.g., [3, 4] or)
  if pages == list(range(pages[0], pages[-1] + 1)):
    return f"Pages: {pages[0]}-{pages[-1]}"
  return f"Pages: {', '.join(map(str, pages))}"

def format_retrieve_documents(docs:list[Document])->str:

    if not docs:
        return "No relevant context was retrieved"

    formatted_chunks = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "Unknown")
        pages = doc.metadata.get("pages", [])
        headings = " > ".join(doc.metadata.get("headings", []))

        page_str = format_page_label(pages)
        section_str = f" | Section: {headings}" if headings else ""

        header = f"[Chunk {i} | Source: {source} | {page_str}{section_str}]"
        formatted_chunks.append(f"{header}\n{doc.page_content.strip()}")

    return "\n\n---\n\n".join(formatted_chunks)
