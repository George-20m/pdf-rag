import os
import secrets

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.security import APIKeyHeader

from app import documents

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
    documents.save(name, content)
    return {
        "name": name,
        "pages": len(pages),
        "skipped_pages": total - len(pages),
    }
