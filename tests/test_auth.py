from fastapi.testclient import TestClient

from app.main import app

anonymous = TestClient(app)


def test_no_key_is_rejected():
    assert anonymous.get("/documents").status_code == 401


def test_wrong_key_is_rejected():
    response = anonymous.get("/documents", headers={"X-API-Key": "wrong"})
    assert response.status_code == 401


def test_upload_needs_a_key():
    assert anonymous.post("/documents").status_code == 401


def test_correct_key_is_accepted(client):
    response = client.get("/documents")
    assert response.status_code == 200
    assert response.json() == {"documents": []}


def test_delete_needs_a_key():
    assert anonymous.delete("/documents/report").status_code == 401


def test_ask_needs_a_key():
    assert anonymous.post("/ask", json={"question": "Hi"}).status_code == 401
