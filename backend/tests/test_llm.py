import pytest

from app.generation.llm import GeminiLLM, GenerationError


class Response:
    def __init__(self, text):
        self.text = text


class StubModels:
    def __init__(self, *results):
        self.results = list(results)
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return Response(result)


class StubClient:
    def __init__(self, *results):
        self.models = StubModels(*results)


def llm(*results):
    client = StubClient(*results)
    return GeminiLLM("key", "model-x", client=client), client.models


def test_missing_key_fails_without_calling_anything():
    with pytest.raises(GenerationError, match="GEMINI_API_KEY"):
        GeminiLLM("", "model-x").generate_text("hi")


def test_json_is_parsed_and_request_asks_for_json_at_temperature_zero():
    model, stub = llm('{"answerable": false, "claims": []}')
    assert model.generate_json("p", {"type": "OBJECT"}) == {"answerable": False, "claims": []}
    config = stub.calls[0]["config"]
    assert config["response_mime_type"] == "application/json" and config["temperature"] == 0
    assert stub.calls[0]["model"] == "model-x"


@pytest.mark.parametrize("first", ["", "   ", "{not json", RuntimeError("503")])
def test_one_retry_after_an_empty_malformed_or_failed_response(first):
    model, stub = llm(first, '{"ok": true}')
    assert model.generate_json("p", {}) == {"ok": True}
    assert len(stub.calls) == 2


def test_gives_up_after_exactly_two_calls():
    model, stub = llm("{bad", "{bad", '{"ok": true}')
    with pytest.raises(GenerationError):
        model.generate_json("p", {})
    assert len(stub.calls) == 2


def test_text_generation_retries_once_then_raises():
    model, stub = llm(RuntimeError("down"), RuntimeError("down"), "late")
    with pytest.raises(GenerationError):
        model.generate_text("p")
    assert len(stub.calls) == 2
