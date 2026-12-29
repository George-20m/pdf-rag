import os

os.environ["API_KEY"] = "test-key"

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_no_key_is_rejected():
    response = client.get("/documents")
    assert response.status_code == 401


def test_wrong_key_is_rejected():
    response = client.get("/documents", headers={"X-API-Key": "wrong"})
    assert response.status_code == 401


def test_correct_key_is_accepted():
    response = client.get("/documents", headers={"X-API-Key": "test-key"})
    assert response.status_code == 200
    assert response.json() == {"documents": []}
