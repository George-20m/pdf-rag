import httpx

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"


class ProviderError(Exception):
    """A provider could not give a usable reply."""


class GeminiProvider:
    name = "gemini"
    model = "gemini-3.5-flash-lite"

    def __init__(self, api_key: str):
        self._api_key = api_key

    def generate(self, system: str, user: str, schema: dict) -> str:
        body = {
            "model": self.model,
            "system_instruction": system,
            "input": user,
            "store": False,  # don't keep our PDF text on Google's side
            "response_format": {"type": "text", "mime_type": "application/json", "schema": schema},
        }
        try:
            response = httpx.post(
                GEMINI_URL,
                json=body,
                headers={"x-goog-api-key": self._api_key},
                timeout=60,
            )
            response.raise_for_status()
            text = "".join(
                part["text"]
                for step in response.json()["steps"]
                if step["type"] == "model_output"
                for part in step["content"]
                if part["type"] == "text"
            )
        # "from None" drops the original error, which may hold request details
        except httpx.HTTPStatusError as error:
            raise ProviderError(f"Gemini returned HTTP {error.response.status_code}") from None
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            raise ProviderError("Gemini request failed") from None
        if not text:
            raise ProviderError("Gemini returned no text")
        return text

    def key_hint(self) -> str:
        """Enough to recognise the key, without revealing it."""
        return "..." + self._api_key[-4:] if len(self._api_key) >= 12 else "..."

    def check(self) -> None:
        """Make a tiny call, to prove the key works."""
        schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
        self.generate("Reply in JSON.", "Set ok to true.", schema)


PROVIDERS = {"gemini": GeminiProvider}

# Held in memory only: a restart forgets the key
_active: GeminiProvider | None = None


def get_active() -> GeminiProvider | None:
    return _active


def set_active(provider: GeminiProvider | None) -> None:
    global _active
    _active = provider
