from app import store
from tests.test_documents import make_pdf, upload


def test_delete_removes_file_and_chunks_only_for_that_document(client):
    upload(client, "first", make_pdf("One"))
    upload(client, "second", make_pdf("Two"))

    assert client.delete("/documents/FIRST").status_code == 204
    assert client.get("/documents").json() == {"documents": ["second"]}
    assert store.search([1.0, 0.0, 0.0]) == [("second", 1, "Two")]


def test_name_can_be_reused_after_delete(client):
    upload(client, "report", make_pdf("Old"))
    client.delete("/documents/report")

    assert upload(client, "report", make_pdf("New")).status_code == 201
    assert store.search([1.0, 0.0, 0.0]) == [("report", 1, "New")]


def test_delete_unknown_name_is_404(client):
    assert client.delete("/documents/missing").status_code == 404
