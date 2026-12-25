"""The language-model boundary. Everything above talks to `LLM`, never to an SDK."""

import json
import logging
from typing import Protocol

log = logging.getLogger(__name__)

DEFAULT_TIMEOUT_S = 30
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
# Groq models that accept a JSON Schema for the response. The others only promise
# "a JSON object", so for them the schema goes into the prompt instead.
GROQ_JSON_SCHEMA_MODELS = ("openai/gpt-oss-", "qwen/", "meta-models/")


class GenerationError(Exception):
    """The model could not produce a usable response."""


class LLM(Protocol):
    def generate_json(self, prompt: str, schema: dict) -> dict: ...

    def generate_text(self, prompt: str) -> str: ...


class _TwoAttemptLLM:
    """Each public call makes at most two requests: the main model, then the fallback
    model (or the main model again when no fallback is configured)."""

    provider = ""
    key_name = ""

    def __init__(
        self, api_key: str, model: str, fallback_model: str | None = None,
        timeout_s: int = DEFAULT_TIMEOUT_S, client=None,
    ):
        self.api_key = api_key
        self.model = model
        self.fallback_model = fallback_model or model
        self.timeout_s = timeout_s
        self._client = client

    def _make_client(self):
        raise NotImplementedError

    def _request(self, client, model: str, prompt: str, schema: dict | None) -> str | None:
        raise NotImplementedError

    def _ensure_client(self):
        if not self.api_key:
            raise GenerationError(f"{self.key_name} is not set, so answers cannot be generated.")
        if self._client is None:
            self._client = self._make_client()
        return self._client

    def _attempt(self, prompt: str, schema: dict | None, parse):
        client = self._ensure_client()
        last: Exception | None = None
        for model in (self.model, self.fallback_model):
            try:
                text = (self._request(client, model, prompt, schema) or "").strip()
                if not text:
                    raise ValueError("empty response")
                return parse(text)
            except Exception as exc:  # SDK errors (network, quota, auth, safety), empty or malformed output
                last = exc
                log.warning("%s call to %s failed: %s: %s", self.provider, model, type(exc).__name__, exc)
        detail = f"{type(last).__name__} {last}"
        if any(marker in detail for marker in ("503", "504", "UNAVAILABLE", "DEADLINE_EXCEEDED", "429", "Timeout")) or isinstance(
            last, TimeoutError
        ):
            raise GenerationError("The language model is busy right now. Please try again in a moment.") from last
        raise GenerationError(f"The language model request failed ({type(last).__name__}).") from last

    def generate_text(self, prompt: str) -> str:
        return self._attempt(prompt, None, lambda text: text)

    def generate_json(self, prompt: str, schema: dict) -> dict:
        return self._attempt(prompt, schema, json.loads)


class GeminiLLM(_TwoAttemptLLM):
    provider = "gemini"
    key_name = "GEMINI_API_KEY"

    def _make_client(self):
        from google import genai

        return genai.Client(api_key=self.api_key, http_options={"timeout": self.timeout_s * 1000})

    def _request(self, client, model, prompt, schema):
        config: dict = {"temperature": 0}
        if schema is not None:
            config |= {"response_mime_type": "application/json", "response_schema": schema}
        return client.models.generate_content(model=model, contents=prompt, config=config).text


def to_json_schema(schema: dict) -> dict:
    """Schemas in this code base are written the way Gemini takes them (upper-case type
    names). Standard JSON Schema wants lower-case names, and strict mode wants every
    object closed with additionalProperties: false."""
    out: dict = {}
    for key, value in schema.items():
        if key == "type" and isinstance(value, str):
            out[key] = value.lower()
        elif key == "properties":
            out[key] = {name: to_json_schema(sub) for name, sub in value.items()}
        elif key == "items":
            out[key] = to_json_schema(value)
        else:
            out[key] = value
    if out.get("type") == "object":
        out["additionalProperties"] = False
    return out


class GroqLLM(_TwoAttemptLLM):
    """Groq through its OpenAI-compatible API."""

    provider = "groq"
    key_name = "GROQ_API_KEY"

    def _make_client(self):
        from openai import OpenAI

        # max_retries=0: the two attempts here are the retry policy.
        return OpenAI(api_key=self.api_key, base_url=GROQ_BASE_URL, timeout=self.timeout_s, max_retries=0)

    def _request(self, client, model, prompt, schema):
        request: dict = {"model": model, "temperature": 0}
        if schema is not None:
            json_schema = to_json_schema(schema)
            if model.startswith(GROQ_JSON_SCHEMA_MODELS):
                request["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "response", "strict": True, "schema": json_schema},
                }
            else:
                request["response_format"] = {"type": "json_object"}
                prompt = f"{prompt}\n\nReply with one JSON object that matches this JSON Schema:\n{json.dumps(json_schema)}"
        response = client.chat.completions.create(messages=[{"role": "user", "content": prompt}], **request)
        return response.choices[0].message.content


def make_llm(settings) -> LLM:
    """The model the settings ask for: LLM_PROVIDER picks Gemini or Groq."""
    cls = GroqLLM if settings.llm_provider == "groq" else GeminiLLM
    return cls(
        settings.llm_api_key, settings.llm_model,
        fallback_model=settings.llm_fallback_model, timeout_s=settings.llm_timeout_s,
    )
