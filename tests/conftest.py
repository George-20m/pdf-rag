import os

os.environ["API_KEY"] = "test-key"

import pytest
from fastapi.testclient import TestClient

from app import documents
from app.main import app


@pytest.fixture(autouse=True)
def temp_data_dir(tmp_path, monkeypatch):
    """Keep test uploads away from the real data folder."""
    monkeypatch.setattr(documents, "DATA_DIR", tmp_path / "data")


@pytest.fixture
def client():
    return TestClient(app, headers={"X-API-Key": "test-key"})
