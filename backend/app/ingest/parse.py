"""Turn an uploaded file into plain text, page by page (page numbers are kept for citations)."""

import io
import logging
import re
import shutil
from dataclasses import dataclass
from pathlib import PurePath

from pypdf import PdfReader

log = logging.getLogger(__name__)

TEXT_EXTENSIONS = {".txt", ".md", ".markdown"}
PDF_EXTENSIONS = {".pdf"}
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | PDF_EXTENSIONS


class UnsupportedFile(ValueError):
    pass


class EmptyDocument(ValueError):
    pass


@dataclass(frozen=True)
class Page:
    number: int | None  # None for formats without pages (plain text)
    text: str


def source_type_for(filename: str) -> str:
    ext = PurePath(filename).suffix.lower()
    if ext in PDF_EXTENSIONS:
        return "pdf"
    if ext in TEXT_EXTENSIONS:
        return "text"
    raise UnsupportedFile(
        f"Unsupported file type '{ext or filename}'. Upload one of: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
    )


def parse_file(filename: str, data: bytes) -> list[Page]:
    if source_type_for(filename) == "pdf":
        return parse_pdf(data)
    return parse_text(data.decode("utf-8", errors="replace"))


def parse_text(text: str) -> list[Page]:
    cleaned = clean_text(text)
    if not cleaned:
        raise EmptyDocument("The document is empty.")
    return [Page(number=None, text=cleaned)]


def parse_pdf(data: bytes) -> list[Page]:
    try:
        reader = PdfReader(io.BytesIO(data))
    except Exception as e:  # pypdf raises several error types for broken files
        raise UnsupportedFile(f"Could not read this PDF: {e}") from e

    pages: list[Page] = []
    scanned_pages: list[int] = []
    for index, page in enumerate(reader.pages):
        text = clean_text(page.extract_text() or "")
        if not text:
            text = clean_text(_ocr_page(data, index) or "")
            if not text:
                scanned_pages.append(index + 1)
                continue
        pages.append(Page(number=index + 1, text=text))

    if not pages:
        hint = "" if ocr_available() else " It looks like a scanned PDF; install Tesseract OCR to read it."
        raise EmptyDocument(f"No text found in this PDF.{hint}")
    if scanned_pages:
        log.info("Skipped %d page(s) with no extractable text: %s", len(scanned_pages), scanned_pages)
    return pages


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # join words hyphenated across lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def ocr_available() -> bool:
    try:
        import pdf2image  # noqa: F401
        import pytesseract  # noqa: F401
    except ImportError:
        return False
    return shutil.which("tesseract") is not None and shutil.which("pdftoppm") is not None


def _ocr_page(data: bytes, index: int) -> str | None:
    """OCR one scanned page. Optional: needs `pip install pytesseract pdf2image`
    plus the tesseract and poppler system packages."""
    if not ocr_available():
        return None
    from pdf2image import convert_from_bytes
    import pytesseract

    images = convert_from_bytes(data, dpi=200, first_page=index + 1, last_page=index + 1)
    return pytesseract.image_to_string(images[0]) if images else None
