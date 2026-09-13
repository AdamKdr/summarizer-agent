"""
Extracts plain text from uploaded files: .pdf, .docx, .txt/.md.
"""

import io

import pdfplumber
from docx import Document


class ParseError(ValueError):
    pass


def extract_text(filename: str, content: bytes) -> str:
    lower = filename.lower()

    if lower.endswith(".pdf"):
        return _extract_pdf(content)
    if lower.endswith(".docx"):
        return _extract_docx(content)
    if lower.endswith((".txt", ".md")):
        return _extract_plain(content)

    raise ParseError(
        f"Unsupported file type for '{filename}'. Supported: .pdf, .docx, .txt, .md"
    )


def _extract_pdf(content: bytes) -> str:
    text_parts = []
    try:
        with pdfplumber.open(io.BytesIO(content)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
    except Exception as e:
        raise ParseError(f"Could not read PDF: {e}") from e

    text = "\n\n".join(text_parts).strip()
    if not text:
        raise ParseError(
            "No extractable text found in this PDF (it may be a scanned image)."
        )
    return text


def _extract_docx(content: bytes) -> str:
    try:
        doc = Document(io.BytesIO(content))
    except Exception as e:
        raise ParseError(f"Could not read DOCX: {e}") from e

    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells)
            if row_text.strip(" |"):
                parts.append(row_text)

    text = "\n".join(parts).strip()
    if not text:
        raise ParseError("No extractable text found in this DOCX.")
    return text


def _extract_plain(content: bytes) -> str:
    try:
        return content.decode("utf-8").strip()
    except UnicodeDecodeError:
        try:
            return content.decode("latin-1").strip()
        except Exception as e:
            raise ParseError(f"Could not decode text file: {e}") from e
