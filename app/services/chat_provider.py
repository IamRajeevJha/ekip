"""Chat model interface and local Ollama implementation."""

from abc import ABC, abstractmethod

import httpx

from app.core.config import settings


class ChatProviderError(RuntimeError):
    """Raised when the configured local chat model cannot answer."""


class ChatProvider(ABC):
    provider_name: str
    model_name: str

    @abstractmethod
    def generate(self, messages: list[dict[str, str]], format: str | None = None) -> dict:
        """Return generated text and prompt/completion token counts."""


class OllamaChatProvider(ChatProvider):
    """Call Ollama's local chat API; no prompt or document content leaves Ollama's host."""

    provider_name = "ollama"

    def __init__(self, base_url: str | None = None, model_name: str | None = None, timeout: float | None = None):
        self.base_url = (base_url or settings.embedding_base_url).rstrip("/")
        self.model_name = model_name or settings.chat_model
        self.timeout = timeout or settings.chat_timeout_seconds
        self.num_ctx = settings.chat_num_ctx

    @property
    def model_revision(self) -> str | None:
        """Return installed Ollama model digest when available."""
        try:
            response = httpx.get(f"{self.base_url}/api/tags", timeout=min(self.timeout, 10.0))
            response.raise_for_status()
            for model in response.json().get("models", []):
                if model.get("name") == self.model_name:
                    return model.get("digest")
        except (httpx.HTTPError, ValueError, AttributeError):
            return None
        return None

    def generate(self, messages: list[dict[str, str]], format: str | None = None) -> dict:
        """Generate one response and expose Ollama's token usage counters."""
        body = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "keep_alive": "5m",
            "options": {"num_ctx": self.num_ctx},
        }
        if format:
            body["format"] = format
        try:
            response = httpx.post(f"{self.base_url}/api/chat", json=body, timeout=self.timeout)
            response.raise_for_status()
            payload = response.json()
            return {
                "text": payload["message"]["content"],
                "prompt_tokens": int(payload.get("prompt_eval_count", 0)),
                "completion_tokens": int(payload.get("eval_count", 0)),
            }
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            raise ChatProviderError(f"Could not generate a response with Ollama model '{self.model_name}': {exc}") from exc
