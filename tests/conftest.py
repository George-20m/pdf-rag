import os

os.environ["API_KEY"] = "test-key"

import pytest
from fastapi.testclient import TestClient

from app import documents, embeddings
from app.main import app


@pytest.fixture(autouse=True)
def temp_data_dir(tmp_path, monkeypatch):
    """Keep test uploads away from the real data folder."""
    monkeypatch.setattr(documents, "DATA_DIR", tmp_path / "data")


@pytest.fixture(autouse=True)
def fake_embeddings(monkeypatch):
    """Replace Ollama, so tests are fast and run without it."""
    monkeypatch.setattr(
        embeddings, "_embed", lambda texts: [[1.0, 0.0, 0.0] for _ in texts]
    )


@pytest.fixture
def client():
    return TestClient(app, headers={"X-API-Key": "test-key"})
