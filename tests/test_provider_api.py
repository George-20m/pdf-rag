import pytest

from app import answering, providers
from tests.test_documents import make_pdf, upload

KEY = "secret-test-key"
LOCAL = '{"found": true, "answer": "Local.", "sources": [1]}'


class FakeProvider:
    name = "gemini"
    model = "fake-model"
    reply = '{"found": true, "answer": "Cloud.", "sources": [1]}'
    works = True

    def __init__(self, api_key):
        pass

    def key_hint(self):
        return "...-key"

    def check(self):
        if not self.works:
            raise providers.ProviderError("Gemini returned HTTP 400")

    def generate(self, system, user, schema):
        self.check()
        return self.reply


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    monkeypatch.setitem(providers.PROVIDERS, "gemini", FakeProvider)
    monkeypatch.setattr(answering, "_chat", lambda messages: LOCAL)


def set_key(client):
    return client.post("/provider", json={"provider": "gemini", "api_key": KEY})


def ask(client):
    upload(client, "report", make_pdf("Hello"))
    return client.post("/ask", json={"question": "What?"}).json()


def test_provider_is_used_once_set_and_key_is_not_returned(client):
    response = set_key(client)

    assert response.status_code == 200
    assert KEY not in response.text
    assert ask(client)["model"] == "gemini:fake-model"


def test_local_model_is_used_without_a_provider(client):
    assert ask(client)["model"] == f"ollama:{answering.MODEL}"


def test_bad_key_is_rejected_and_not_kept(client, monkeypatch):
    monkeypatch.setattr(FakeProvider, "works", False)
    response = set_key(client)

    assert response.status_code == 400
    assert KEY not in response.text
    assert providers.get_active() is None


@pytest.mark.parametrize("broken", [{"works": False}, {"reply": "not json"}])
def test_falls_back_to_local_model(client, monkeypatch, caplog, broken):
    set_key(client)
    for attribute, value in broken.items():
        monkeypatch.setattr(FakeProvider, attribute, value)
    result = ask(client)

    assert result["model"] == f"ollama:{answering.MODEL}"
    assert "Local." in result["answer"]
    assert KEY not in caplog.text


def test_delete_returns_to_local_model(client):
    set_key(client)

    assert client.delete("/provider").status_code == 204
    assert ask(client)["model"] == f"ollama:{answering.MODEL}"


@pytest.mark.parametrize(
    "body",
    [
        {"provider": "wrong", "api_key": KEY},
        {"api_key": KEY},
        {"provider": "gemini", "api_key": [KEY]},
    ],
)
def test_validation_errors_never_repeat_the_key(client, body):
    response = client.post("/provider", json=body)

    assert response.status_code == 422
    assert KEY not in response.text


def test_provider_needs_our_api_key(client):
    client.headers.clear()

    assert set_key(client).status_code == 401
    assert client.delete("/provider").status_code == 401


def test_get_shows_only_a_hint_of_the_key(client):
    assert client.get("/provider").json() == {"providers": []}
    set_key(client)
    response = client.get("/provider")

    assert response.json() == {
        "providers": [{"provider": "gemini", "model": "fake-model", "key": "...-key"}]
    }
    assert KEY not in response.text
