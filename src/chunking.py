from src.config import get_settings
from src.loaders import load_documents, LoadedDocument
from langchain_core.documents import Document

from docling.chunking import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer

_settings = get_settings()
CHUNK_MAX_TOKENS = _settings.chunk_max_tokens
EMBEDDING_MODEL = _settings.embedding_model


def create_chunker() -> HybridChunker:

    tokenizer=HuggingFaceTokenizer.from_pretrained(
        model_name=EMBEDDING_MODEL,
        max_tokens=CHUNK_MAX_TOKENS
    )

    chunker=HybridChunker(
        tokenizer=tokenizer,
        merge_peers=True
    )

    return chunker


def chunk_documents(documents: list[LoadedDocument]) -> list[Document]:

    if not documents:
        raise ValueError("No documents loaded")

    chunker=create_chunker()

    all_chunks : list[Document]=[]

    for doc in documents:
        chunks=chunker.chunk(
            dl_doc=doc.docling_document
        )

        for idx,chunk in enumerate(chunks):
            chunk_text=chunker.contextualize(chunk)

            if not chunk_text or not chunk_text.strip():
                continue

            metadata=doc.metadata.copy()

            metadata["chunk_id"] = idx

            metadata["headings"] = (
                chunk.meta.headings or []
            )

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






