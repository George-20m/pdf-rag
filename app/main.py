import os
import secrets
from typing import Annotated

import httpx
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, StringConstraints

from app import answering, documents, embeddings, store
from app.chunking import chunk_pages

load_dotenv()

API_KEY = os.getenv("API_KEY")
if not API_KEY:
    raise RuntimeError("API_KEY is not set. Add it to .env")

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(key: str | None = Depends(api_key_header)) -> None:
    if key is None or not secrets.compare_digest(key.encode(), API_KEY.encode()):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


app = FastAPI(
    dependencies=[Depends(require_api_key)],
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)


@app.get("/documents")
def list_documents():
    return {"documents": documents.list_names()}


@app.post("/documents", status_code=201)
def upload_document(name: str = Form(...), file: UploadFile = File(...)):
    documents.check_name(name)
    # Read one byte past the limit, so oversized files are detected
    content = file.file.read(documents.MAX_BYTES + 1)
    pages, total = documents.extract_pages(content)
    chunks = chunk_pages(pages)

    # Embed before saving, so an Ollama failure leaves nothing behind
    try:
        vectors = embeddings.embed_documents([chunk.text for chunk in chunks])
    except httpx.HTTPError:
        raise HTTPException(503, "Ollama request failed. Check that it is running")

    with documents.lock:
        documents.save(name, content)
        try:
            store.add(name, chunks, vectors)
        except Exception:
            documents.remove_file(name)
            raise

    return {
        "name": name,
        "pages": len(pages),
        "skipped_pages": total - len(pages),
        "chunks": len(chunks),
    }


@app.delete("/documents/{name}", status_code=204)
def delete_document(name: str):
    with documents.lock:
        saved = documents.find_name(name)
        # Chunks first: if this fails, the document stays listed and can be retried
        store.delete(saved)
        documents.remove_file(saved)


class Question(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


@app.post("/ask")
def ask(body: Question):
    try:
        return answering.answer(body.question)
    except httpx.HTTPError:
        raise HTTPException(503, "Ollama request failed. Check that it is running")
