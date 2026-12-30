import httpx
import pytest

from app.providers import GeminiProvider, ProviderError

KEY = "secret-test-key"
REPLY = {
    "steps": [
        {"type": "thought"},
        {"type": "model_output", "content": [{"type": "text", "text": '{"ok": true}'}]},
    ]
}


def fake_post(monkeypatch, status=200, data=REPLY, error=None):
    """Replace httpx.post and record what was sent."""
    sent = {}

    def post(url, **kwargs):
        sent.update(kwargs, url=url)
        if error:
            raise error
        return httpx.Response(status, json=data, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    return sent


def generate():
    return GeminiProvider(KEY).generate("system", "user", {"type": "object"})


def test_reads_text_after_other_steps(monkeypatch):
    fake_post(monkeypatch)
    assert generate() == '{"ok": true}'


def test_request_is_stateless_and_key_is_only_in_the_header(monkeypatch):
    sent = fake_post(monkeypatch)
    generate()

    assert sent["json"]["store"] is False
    assert sent["headers"]["x-goog-api-key"] == KEY
    assert KEY not in sent["url"]
    assert KEY not in str(sent["json"])


@pytest.mark.parametrize(
    "failure",
    [
        {"status": 400},
        {"error": httpx.ReadTimeout("slow")},
        {"data": {"steps": []}},
        {"data": {"unexpected": 1}},
    ],
    ids=["http-400", "timeout", "no-text", "bad-shape"],
)
def test_every_failure_is_a_provider_error(monkeypatch, failure):
    fake_post(monkeypatch, **failure)
    with pytest.raises(ProviderError) as caught:
        generate()
    assert KEY not in str(caught.value)


def test_check_raises_for_a_bad_key(monkeypatch):
    fake_post(monkeypatch, status=400)
    with pytest.raises(ProviderError):
        GeminiProvider(KEY).check()


def test_repr_hides_the_key():
    assert KEY not in repr(GeminiProvider(KEY))


def test_key_hint_shows_at_most_the_last_four_characters():
    assert GeminiProvider(KEY).key_hint() == "...-key"
    assert GeminiProvider("short").key_hint() == "..."
