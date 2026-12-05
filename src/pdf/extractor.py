"""Extract plain text from uploaded or local PDF resumes using PyPDF2."""

from io import BytesIO
from pathlib import Path
from typing import BinaryIO, Union

from PyPDF2 import PdfReader


def extract_text_from_pdf(source: Union[bytes, BinaryIO, str, Path]) -> str:
    """Extract and concatenate text from all pages of a PDF file.

    Args:
        source: Raw PDF bytes, a binary file-like object, or a file path.

    Returns:
        Cleaned extracted text string.

    Raises:
        ValueError: If the PDF is unreadable, empty, or contains no extractable text.
    """
    try:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.exists():
                raise ValueError(f"PDF file not found: {path}")
            reader = PdfReader(str(path))
        elif isinstance(source, bytes):
            reader = PdfReader(BytesIO(source))
        else:
            reader = PdfReader(source)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not read PDF file: {exc}") from exc

    pages_text = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        if page_text.strip():
            pages_text.append(page_text.strip())

    combined = "\n".join(pages_text).strip()
    if not combined:
        raise ValueError(
            "No extractable text found in PDF. Ensure it is a text-based PDF, not a scanned image."
        )
    return combined
