"""The language-model boundary. Everything above talks to `LLM`, never to an SDK."""

import json
import logging
from typing import Protocol

log = logging.getLogger(__name__)


class GenerationError(Exception):
    """The model could not produce a usable response."""


class LLM(Protocol):
    def generate_json(self, prompt: str, schema: dict) -> dict: ...

    def generate_text(self, prompt: str) -> str: ...


class GeminiLLM:
    def __init__(self, api_key: str, model: str, attempts: int = 2):
        self.api_key = api_key
        self.model = model
        self.attempts = attempts
        self._client = None

    def _generate(self, prompt: str, config: dict) -> str:
        if not self.api_key:
            raise GenerationError("GEMINI_API_KEY is not set, so answers cannot be generated.")
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=self.api_key)

        last: Exception | None = None
        for attempt in range(1, self.attempts + 1):
            try:
                response = self._client.models.generate_content(model=self.model, contents=prompt, config=config)
                text = (response.text or "").strip()
                if text:
                    return text
                last = GenerationError("The model returned an empty response.")
            except Exception as exc:  # SDK errors: network, quota, auth, safety blocks
                last = exc
            log.warning("gemini attempt %d/%d failed: %s", attempt, self.attempts, last)
        raise GenerationError(f"The language model request failed ({type(last).__name__}).") from last

    def generate_text(self, prompt: str) -> str:
        return self._generate(prompt, {"temperature": 0})

    def generate_json(self, prompt: str, schema: dict) -> dict:
        config = {"temperature": 0, "response_mime_type": "application/json", "response_schema": schema}
        last: Exception | None = None
        for _ in range(self.attempts):
            text = self._generate(prompt, config)
            try:
                return json.loads(text)
            except ValueError as exc:
                last = exc
        raise GenerationError("The language model returned malformed JSON.") from last
