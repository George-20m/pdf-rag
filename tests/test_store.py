import httpx

from app import embeddings, store
from tests.test_documents import make_pdf, upload


def test_upload_stores_chunks_with_name_and_page(client):
    upload(client, "report", make_pdf("", "Hello"))
    assert store.search([1.0, 0.0, 0.0]) == [("report", 2, "Hello")]


def test_ollama_failure_saves_nothing(client, monkeypatch):
    def fail(texts):
        raise httpx.ConnectError("Ollama is not running")

    monkeypatch.setattr(embeddings, "_embed", fail)
    assert upload(client, "report", make_pdf("Hello")).status_code == 503
    assert client.get("/documents").json() == {"documents": []}
