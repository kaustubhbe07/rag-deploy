from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import get_settings
from src.loaders import LoadedDocument

_settings = get_settings()
CHUNK_MAX_TOKENS = _settings.chunk_max_tokens
EMBEDDING_MODEL = _settings.embedding_model


def create_chunker() -> Any:
    from docling.chunking import HybridChunker
    from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer

    settings = get_settings()
    tokenizer_model = (
        settings.embedding_model
        if settings.embedding_provider == "huggingface"
        else "BAAI/bge-m3"
    )
    tokenizer = HuggingFaceTokenizer.from_pretrained(
        model_name=tokenizer_model,
        max_tokens=settings.chunk_max_tokens,
    )
    return HybridChunker(
        tokenizer=tokenizer,
        merge_peers=True,
    )


def _chunk_lightweight(doc: LoadedDocument, max_tokens: int) -> list[Document]:
    """Split extracted page texts using RecursiveCharacterTextSplitter."""
    chunk_chars = max(400, max_tokens * 4)
    overlap_chars = min(200, chunk_chars // 5)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_chars,
        chunk_overlap=overlap_chars,
    )

    chunks: list[Document] = []
    chunk_idx = 0
    for page_no, page_text in doc.pages_text:
        for piece in splitter.split_text(page_text):
            cleaned = piece.strip()
            if not cleaned:
                continue
            metadata = doc.metadata.copy()
            metadata["chunk_id"] = chunk_idx
            metadata["headings"] = []
            metadata["pages"] = [page_no] if page_no is not None else []
            metadata["page"] = page_no
            chunks.append(Document(page_content=cleaned, metadata=metadata))
            chunk_idx += 1
    return chunks


def chunk_documents(documents: list[LoadedDocument]) -> list[Document]:
    if not documents:
        raise ValueError("No documents loaded")

    settings = get_settings()
    needs_docling = any(doc.docling_document is not None for doc in documents)
    chunker = create_chunker() if needs_docling else None

    all_chunks: list[Document] = []

    for doc in documents:
        if doc.docling_document is None:
            all_chunks.extend(_chunk_lightweight(doc, settings.chunk_max_tokens))
            continue

        chunks = chunker.chunk(dl_doc=doc.docling_document)

        for idx, chunk in enumerate(chunks):
            chunk_text = chunker.contextualize(chunk)

            if not chunk_text or not chunk_text.strip():
                continue

            metadata = doc.metadata.copy()
            metadata["chunk_id"] = idx
            metadata["headings"] = chunk.meta.headings or []

            doc_items = getattr(chunk.meta, "doc_items", None) or []
            pages = sorted({
                prov.page_no
                for item in doc_items
                for prov in (getattr(item, "prov", None) or [])
                if getattr(prov, "page_no", None) is not None
            })

            metadata["pages"] = pages
            metadata["page"] = pages[0] if pages else None

            all_chunks.append(
                Document(
                    page_content=chunk_text,
                    metadata=metadata,
                )
            )

    if not all_chunks:
        raise ValueError("Chunking produced no usable chunks.")

    return all_chunks






