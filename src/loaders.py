from dataclasses import dataclass, field
from functools import lru_cache
import importlib.util
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium

from src.config import get_settings

SUPPORTED_EXTENSIONS = {".pdf", ".docx"}


@dataclass
class LoadedDocument:
    """Holds either a Docling document or lightweight extracted page texts."""

    metadata: dict[str, str]
    docling_document: Any | None = None
    pages_text: list[tuple[int | None, str]] = field(default_factory=list)


def resolve_parser_mode() -> str:
    """Choose 'docling' or 'lightweight' based on settings and installed packages."""
    settings = get_settings()
    if settings.parser_mode == "lightweight":
        return "lightweight"
    if settings.parser_mode == "docling":
        return "docling"

    has_docling = (
        importlib.util.find_spec("docling") is not None
        and importlib.util.find_spec("docling_core") is not None
    )
    if has_docling and settings.embedding_provider == "huggingface":
        return "docling"
    return "lightweight"


@lru_cache(maxsize=2)
def get_converter(do_ocr: bool) -> Any:
    """Lazily build and cache a Docling DocumentConverter with OCR toggled."""
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions(do_ocr=do_ocr, do_table_structure=True)
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )


def is_born_digital(
    pdf_path: str | Path, sample_pages: int = 3, min_chars: int = 50
) -> bool:
    """Return True if the PDF has a selectable text layer; False if scanned or unreadable."""
    pdf = None
    try:
        pdf = pdfium.PdfDocument(pdf_path)
        chars = 0
        for i in range(min(len(pdf), sample_pages)):
            page = pdf[i]
            textpage = page.get_textpage()
            chars += len(textpage.get_text_range().strip())
            textpage.close()
            page.close()
        return chars >= min_chars
    except Exception:
        # Let _load_single_document handle corrupted files uniformly
        return False
    finally:
        if pdf is not None:
            pdf.close()


def _extract_pdf_pages_lightweight(file_path: Path) -> list[tuple[int | None, str]]:
    """Extract text page-by-page using pypdfium2 without loading Docling/Torch."""
    pdf = None
    pages: list[tuple[int | None, str]] = []
    try:
        pdf = pdfium.PdfDocument(file_path)
        for idx in range(len(pdf)):
            page = pdf[idx]
            textpage = page.get_textpage()
            text = textpage.get_text_range().strip()
            textpage.close()
            page.close()
            if text:
                pages.append((idx + 1, text))
    finally:
        if pdf is not None:
            pdf.close()
    return pages


def _extract_docx_lightweight(file_path: Path) -> list[tuple[int | None, str]]:
    """Extract paragraphs and tables from a DOCX file using python-docx."""
    from docx import Document as DocxDocument

    doc = DocxDocument(str(file_path))
    parts: list[str] = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text and cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    full_text = "\n\n".join(parts).strip()
    return [(None, full_text)] if full_text else []


def load_documents(folder_path: str) -> list[LoadedDocument]:
    folder = Path(folder_path)

    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(
            f"Document folder not found: {folder_path}"
        )

    files = [
        path
        for path in sorted(folder.iterdir())
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    if not files:
        raise ValueError(
            "No supported documents found. Please upload PDF or DOCX files."
        )

    mode = resolve_parser_mode()
    documents: list[LoadedDocument] = []

    for file_path in files:
        if mode == "docling":
            if file_path.suffix.lower() == ".pdf":
                converter = get_converter(do_ocr=not is_born_digital(file_path))
            else:
                converter = get_converter(do_ocr=False)
            loaded = _load_single_document(file_path, converter)
        else:
            loaded = _load_single_document_lightweight(file_path)

        if loaded is not None:
            documents.append(loaded)

    if not documents:
        raise ValueError(
            "Documents were found, but they appear to be empty or unreadable."
        )

    return documents


def _build_metadata(file_path: Path) -> dict[str, str]:
    return {
        "source": file_path.name,
        "filename": file_path.name,
        "file_path": str(file_path.resolve()),
        "file_type": file_path.suffix.lower().lstrip("."),
    }


def _load_single_document_lightweight(file_path: Path) -> LoadedDocument | None:
    """Convert one PDF or DOCX file using lightweight text extractors."""
    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {file_path.name}")

    try:
        if suffix == ".pdf":
            pages_text = _extract_pdf_pages_lightweight(file_path)
        else:
            pages_text = _extract_docx_lightweight(file_path)

        if not pages_text:
            return None

        return LoadedDocument(
            metadata=_build_metadata(file_path),
            pages_text=pages_text,
        )
    except Exception as exc:
        raise ValueError(
            f"Could not process '{file_path.name}'. "
            "The file may be invalid or corrupted."
        ) from exc


def _load_single_document(
    file_path: Path,
    converter: Any,
) -> LoadedDocument | None:
    """Convert one PDF or DOCX file using Docling."""
    suffix = file_path.suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type: {file_path.name}"
        )

    try:
        result = converter.convert(file_path)
        docling_doc = result.document
        markdown_text = docling_doc.export_to_markdown()

        if not markdown_text or not markdown_text.strip():
            return None

        return LoadedDocument(
            docling_document=docling_doc,
            metadata=_build_metadata(file_path),
        )
    except Exception as e:
        raise ValueError(
            f"Could not process '{file_path.name}'. "
            "The file may be invalid or corrupted."
        ) from e

