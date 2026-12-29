import os

import httpx

MODEL = "nomic-embed-text"
BATCH_SIZE = 32


def _embed(texts: list[str]) -> list[list[float]]:
    url = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
    vectors = []
    for start in range(0, len(texts), BATCH_SIZE):
        response = httpx.post(
            f"{url}/api/embed",
            json={"model": MODEL, "input": texts[start : start + BATCH_SIZE]},
            timeout=300,  # the first request loads the model, which can be slow on CPU
        )
        response.raise_for_status()
        vectors.extend(response.json()["embeddings"])
    if len(vectors) != len(texts):
        raise RuntimeError("Ollama returned the wrong number of embeddings")
    return vectors


# nomic-embed-text expects a different prefix for documents and for questions
def embed_documents(texts: list[str]) -> list[list[float]]:
    return _embed([f"search_document: {text}" for text in texts])


def embed_question(question: str) -> list[float]:
    return _embed([f"search_query: {question}"])[0]
