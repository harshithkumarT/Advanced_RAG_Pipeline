"""The language-model boundary. Everything above talks to `LLM`, never to an SDK."""

import json
import logging
from typing import Protocol

log = logging.getLogger(__name__)

DEFAULT_TIMEOUT_S = 30


class GenerationError(Exception):
    """The model could not produce a usable response."""


class LLM(Protocol):
    def generate_json(self, prompt: str, schema: dict) -> dict: ...

    def generate_text(self, prompt: str) -> str: ...


class GeminiLLM:
    """Each public call makes at most two requests: the main model, then the fallback
    model (or the main model again when no fallback is configured)."""

    def __init__(
        self, api_key: str, model: str, fallback_model: str | None = None,
        timeout_s: int = DEFAULT_TIMEOUT_S, client=None,
    ):
        self.api_key = api_key
        self.model = model
        self.fallback_model = fallback_model or model
        self.timeout_s = timeout_s
        self._client = client

    def _ensure_client(self):
        if not self.api_key:
            raise GenerationError("GEMINI_API_KEY is not set, so answers cannot be generated.")
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=self.api_key, http_options={"timeout": self.timeout_s * 1000})
        return self._client

    def _attempt(self, prompt: str, config: dict, parse):
        client = self._ensure_client()
        last: Exception | None = None
        for model in (self.model, self.fallback_model):
            try:
                response = client.models.generate_content(model=model, contents=prompt, config=config)
                text = (response.text or "").strip()
                if not text:
                    raise ValueError("empty response")
                return parse(text)
            except Exception as exc:  # SDK errors (network, quota, auth, safety), empty or malformed output
                last = exc
                log.warning("gemini call to %s failed: %s: %s", model, type(exc).__name__, exc)
        detail = str(last)
        if any(marker in detail for marker in ("503", "504", "UNAVAILABLE", "DEADLINE_EXCEEDED", "429")) or isinstance(
            last, TimeoutError
        ):
            raise GenerationError("The language model is busy right now. Please try again in a moment.") from last
        raise GenerationError(f"The language model request failed ({type(last).__name__}).") from last

    def generate_text(self, prompt: str) -> str:
        return self._attempt(prompt, {"temperature": 0}, lambda text: text)

    def generate_json(self, prompt: str, schema: dict) -> dict:
        config = {"temperature": 0, "response_mime_type": "application/json", "response_schema": schema}
        return self._attempt(prompt, config, json.loads)
