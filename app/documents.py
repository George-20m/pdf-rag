import io
import re
import threading
from pathlib import Path

from fastapi import HTTPException
from pypdf import PdfReader

DATA_DIR = Path("data")
MAX_BYTES = 10 * 1024 * 1024
MAX_PAGES = 200
NAME_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")

# Held while files and chunks change, so uploads and deletes don't interleave
lock = threading.RLock()


def list_names() -> list[str]:
    return sorted(path.stem for path in DATA_DIR.glob("*.pdf"))


def check_name(name: str) -> None:
    if not NAME_PATTERN.fullmatch(name):
        raise HTTPException(422, "Name must be 1-64 letters, digits, '-' or '_'")
    if name.casefold() in (saved.casefold() for saved in list_names()):
        raise HTTPException(409, "A document with this name already exists")


def extract_pages(content: bytes) -> tuple[list[tuple[int, str]], int]:
    """Return (page_number, text) for pages with text, and the total page count."""
    if not content:
        raise HTTPException(400, "The file is empty")
    if len(content) > MAX_BYTES:
        raise HTTPException(413, "The file is larger than 10 MB")
    if not content.startswith(b"%PDF-"):
        raise HTTPException(415, "The file is not a PDF")

    try:
        reader = PdfReader(io.BytesIO(content))
        if reader.is_encrypted:
            raise HTTPException(400, "Password-protected PDFs are not supported")
        if len(reader.pages) > MAX_PAGES:
            raise HTTPException(413, f"The PDF has more than {MAX_PAGES} pages")
        pages = [
            (number, (page.extract_text() or "").strip())
            for number, page in enumerate(reader.pages, start=1)
        ]
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(400, "The PDF is damaged and could not be read")

    total = len(pages)
    pages = [(number, text) for number, text in pages if text]
    if not pages:
        raise HTTPException(400, "No text found (the PDF is scanned or blank)")
    return pages, total


def save(name: str, content: bytes) -> None:
    with lock:
        check_name(name)
        DATA_DIR.mkdir(exist_ok=True)
        (DATA_DIR / f"{name}.pdf").write_bytes(content)


def remove_file(name: str) -> None:
    (DATA_DIR / f"{name}.pdf").unlink(missing_ok=True)


def find_name(name: str) -> str:
    """Return the saved spelling of a name, or raise 404."""
    for saved in list_names():
        if saved.casefold() == name.casefold():
            return saved
    raise HTTPException(404, "Document not found")
