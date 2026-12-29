from functools import lru_cache

import chromadb
from chromadb.config import Settings

from app import documents
from app.chunking import Chunk


@lru_cache
def _client(path: str):
    return chromadb.PersistentClient(path=path, settings=Settings(anonymized_telemetry=False))


def _collection():
    client = _client(str(documents.DATA_DIR / "chroma"))
    return client.get_or_create_collection(
        "chunks",
        embedding_function=None,  # we always pass our own vectors
        configuration={"hnsw": {"space": "cosine"}},
    )


def add(name: str, chunks: list[Chunk], vectors: list[list[float]]) -> None:
    _collection().add(
        ids=[f"{name}:{index}" for index in range(len(chunks))],
        embeddings=vectors,
        documents=[chunk.text for chunk in chunks],
        metadatas=[{"name": name, "page": chunk.page} for chunk in chunks],
    )


def search(vector: list[float], limit: int = 5) -> list[tuple[str, int, str]]:
    """Return (name, page, text) for the chunks closest to the vector."""
    result = _collection().query(query_embeddings=[vector], n_results=limit)
    return [
        (meta["name"], meta["page"], text)
        for meta, text in zip(result["metadatas"][0], result["documents"][0])
    ]


def delete(name: str) -> None:
    _collection().delete(where={"name": name})
