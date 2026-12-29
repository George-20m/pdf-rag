from typing import NamedTuple

CHUNK_SIZE = 1000
OVERLAP = 200


class Chunk(NamedTuple):
    page: int
    text: str


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    """Split text into pieces of at most `size` characters, on word boundaries."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than size")

    text = " ".join(text.split())  # collapse line breaks and repeated spaces
    pieces = []
    start = 0
    while start < len(text):
        end = start + size
        if end < len(text):
            space = text.rfind(" ", start, end + 1)
            if space > start:
                end = space
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        # Step back to repeat some words, but always move forward
        next_start = max(end - overlap, start + 1)
        space = text.find(" ", next_start - 1, end)
        start = space + 1 if space != -1 else next_start
    return pieces


def chunk_pages(pages: list[tuple[int, str]]) -> list[Chunk]:
    """Chunk each page separately, so every chunk has exactly one page number."""
    return [Chunk(number, piece) for number, text in pages for piece in split_text(text)]
