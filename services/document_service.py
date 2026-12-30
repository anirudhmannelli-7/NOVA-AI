"""Document text extraction service for NOVA AI (PDF, DOCX, TXT, MD, CSV, JSON, code)."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

MAX_DOCUMENT_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_EXTRACTED_CHARS = 16000

TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".txt", ".md", ".csv", ".json", ".log", ".xml", ".yaml", ".yml",
        ".py", ".js", ".ts", ".jsx", ".tsx", ".html", ".css", ".sql",
        ".java", ".c", ".cpp", ".h", ".cs", ".go", ".rs", ".sh", ".ps1",
    }
)
ALLOWED_DOCUMENT_EXTENSIONS: frozenset[str] = TEXT_EXTENSIONS | {".pdf", ".docx"}


class DocumentServiceError(Exception):
    """Structured error raised when document validation or extraction fails."""

    def __init__(self, message: str, status_code: int = 400, code: str = "document_error") -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


def _extract_pdf_text(data: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise DocumentServiceError(
            "PDF support requires 'pypdf'. Install it with: pip install pypdf",
            status_code=503,
            code="pdf_library_missing",
        ) from exc

    try:
        reader = PdfReader(io.BytesIO(data))
        parts: list[str] = []
        for idx, page in enumerate(reader.pages):
            text = (page.extract_text() or "").strip()
            if text:
                parts.append(f"[Page {idx + 1}]\n{text}")
        return "\n\n".join(parts).strip()
    except Exception as exc:
        raise DocumentServiceError(
            f"Could not read PDF file: {exc}",
            status_code=400,
            code="pdf_parse_failed",
        ) from exc


def _extract_docx_text(data: bytes) -> str:
    """Extract paragraph text from .docx using stdlib zipfile + XML (zero extra deps)."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            if "word/document.xml" not in zf.namelist():
                raise ValueError("Missing word/document.xml inside DOCX archive.")
            xml_bytes = zf.read("word/document.xml")
        root = ElementTree.fromstring(xml_bytes)
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        paragraphs: list[str] = []
        for para in root.findall(".//w:p", ns):
            texts = [node.text for node in para.findall(".//w:t", ns) if node.text]
            line = "".join(texts).strip()
            if line:
                paragraphs.append(line)
        return "\n".join(paragraphs).strip()
    except Exception as exc:
        raise DocumentServiceError(
            f"Could not read DOCX file: {exc}",
            status_code=400,
            code="docx_parse_failed",
        ) from exc


def _extract_plain_text(data: bytes) -> str:
    try:
        return data.decode("utf-8").strip()
    except UnicodeDecodeError:
        return data.decode("latin-1", errors="replace").strip()


def extract_document(filename: str, data: bytes) -> dict[str, Any]:
    """Validate and extract readable text from uploaded document bytes."""
    safe_name = Path(filename or "document.txt").name.strip() or "document.txt"
    ext = Path(safe_name).suffix.lower()

    if ext not in ALLOWED_DOCUMENT_EXTENSIONS:
        allowed_preview = ".pdf, .docx, .txt, .md, .csv, .json, code files"
        raise DocumentServiceError(
            f"Unsupported file type '{ext or 'unknown'}'. Allowed: {allowed_preview}.",
            status_code=400,
            code="unsupported_document_type",
        )
    if not data:
        raise DocumentServiceError("Uploaded document is empty.", status_code=400, code="empty_document")
    if len(data) > MAX_DOCUMENT_BYTES:
        raise DocumentServiceError(
            f"Document exceeds maximum size of {MAX_DOCUMENT_BYTES // (1024 * 1024)} MB.",
            status_code=413,
            code="document_too_large",
        )

    if ext == ".pdf":
        text = _extract_pdf_text(data)
    elif ext == ".docx":
        text = _extract_docx_text(data)
    else:
        text = _extract_plain_text(data)

    if not text:
        raise DocumentServiceError(
            "No readable text found in this document (scanned image PDFs need OCR).",
            status_code=400,
            code="no_text_extracted",
        )

    truncated = len(text) > MAX_EXTRACTED_CHARS
    final_text = text[:MAX_EXTRACTED_CHARS]
    preview = " ".join(final_text.split())
    preview = preview[:160] + ("…" if len(preview) > 160 else "")

    return {
        "filename": safe_name,
        "file_type": ext.lstrip(".").upper(),
        "size_bytes": len(data),
        "char_count": len(final_text),
        "original_char_count": len(text),
        "truncated": truncated,
        "preview": preview,
        "content": final_text,
    }
