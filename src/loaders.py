from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pypdfium2 as pdfium
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import DoclingDocument

SUPPORTED_EXTENSIONS = {".pdf", ".docx"}


@dataclass
class LoadedDocument:
    """Holds a Docling document and its source metadata."""

    docling_document: DoclingDocument
    metadata: dict[str, str]

@lru_cache(maxsize=2)
def get_converter(do_ocr: bool) -> DocumentConverter:
    """Lazily build and cache a DocumentConverter with OCR toggled."""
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

    # Create one converter and reuse it for all files.
    documents: list[LoadedDocument] = []

    for file_path in files:
        if file_path.suffix.lower() == ".pdf":
            converter = get_converter(do_ocr=not is_born_digital(file_path))
        else:
            converter = get_converter(do_ocr=False)

        loaded = _load_single_document(file_path, converter)
        if loaded is not None:
            documents.append(loaded)

    
    if not documents:
        raise ValueError(
            "Documents were found, but they appear to be empty or unreadable."
        )

    return documents



def _load_single_document(
    file_path: Path,
    converter: DocumentConverter
) -> LoadedDocument | None:
    """
    Convert one PDF or DOCX file using Docling and create a LangChain Document.
    """

    suffix = file_path.suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type: {file_path.name}"
        )

    try:
        # Step 1: Convert the file into a DoclingDocument.
        result = converter.convert(file_path)

        # Step 2: Export the structured document as Docling Document DataStructure.
        docling_doc=result.document

        markdown_text = docling_doc.export_to_markdown()

        if not markdown_text or not markdown_text.strip():
            return None

        # Step 3: Prepare metadata for source tracking.
        metadata = {
            "source": file_path.name,
            "filename": file_path.name,
            "file_path": str(file_path.resolve()),
            "file_type": file_path.suffix.lower().lstrip("."),
        }

        # Step 4: Convert into a LangChain Document.
        document =LoadedDocument(
            docling_document=docling_doc,
            metadata=metadata
        )

        return document 

    except Exception as e:
        raise ValueError(
            f"Could not process '{file_path.name}'. "
            "The file may be invalid or corrupted."
        ) from e

