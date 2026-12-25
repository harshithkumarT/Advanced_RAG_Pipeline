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


# --- found with a real key: the primary model can be overloaded for minutes ---

def test_second_attempt_goes_to_the_fallback_model():
    client = StubClient(RuntimeError("503 UNAVAILABLE"), '{"ok": true}')
    model = GeminiLLM("key", "primary-x", fallback_model="backup-y", client=client)
    assert model.generate_json("p", {}) == {"ok": True}
    assert [call["model"] for call in client.models.calls] == ["primary-x", "backup-y"]


def test_without_a_fallback_the_same_model_is_retried():
    client = StubClient(RuntimeError("503"), "fine")
    assert GeminiLLM("key", "primary-x", client=client).generate_text("p") == "fine"
    assert [call["model"] for call in client.models.calls] == ["primary-x", "primary-x"]


def test_overload_is_reported_as_busy_not_as_a_class_name():
    class ServerError(Exception):
        pass

    client = StubClient(ServerError("503 UNAVAILABLE"), ServerError("504 DEADLINE_EXCEEDED"))
    with pytest.raises(GenerationError, match="busy"):
        GeminiLLM("key", "primary-x", client=client).generate_text("p")


def test_settings_carry_fallback_judge_and_timeout_defaults():
    from app.config import Settings

    s = Settings(_env_file=None)
    assert s.gemini_fallback_model == "gemini-3.5-flash-lite"
    assert s.llm_timeout_s == 30
    assert s.judge_model == ""


# --- Groq as a second provider, through its OpenAI-compatible API ---

from types import SimpleNamespace  # noqa: E402

from app.config import Settings  # noqa: E402
from app.generation.llm import GroqLLM, make_llm, to_json_schema  # noqa: E402
from app.generation.prompts import ANSWER_SCHEMA  # noqa: E402


class StubChat:
    def __init__(self, *results):
        self.results = list(results)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=result))])


def test_groq_asks_schema_capable_models_for_the_schema_itself():
    client = StubChat('{"answerable": false, "claims": []}')
    model = GroqLLM("key", "openai/gpt-oss-120b", client=client)
    assert model.generate_json("p", ANSWER_SCHEMA) == {"answerable": False, "claims": []}
    call = client.calls[0]
    assert (call["model"], call["temperature"]) == ("openai/gpt-oss-120b", 0)
    assert call["messages"] == [{"role": "user", "content": "p"}]
    spec = call["response_format"]["json_schema"]
    assert call["response_format"]["type"] == "json_schema" and spec["strict"] is True
    assert spec["schema"] == to_json_schema(ANSWER_SCHEMA)


def test_schema_is_converted_to_standard_json_schema_with_closed_objects():
    schema = to_json_schema(ANSWER_SCHEMA)
    citation = schema["properties"]["claims"]["items"]["properties"]["citations"]["items"]
    assert (schema["type"], schema["additionalProperties"]) == ("object", False)
    assert schema["properties"]["claims"]["type"] == "array"
    assert citation == {
        "type": "object", "additionalProperties": False, "required": ["source", "quote"],
        "properties": {"source": {"type": "integer"}, "quote": {"type": "string"}},
    }
    assert ANSWER_SCHEMA["type"] == "OBJECT"  # the original is left as Gemini wants it


def test_groq_models_without_schema_support_get_json_mode_and_the_schema_in_the_prompt():
    client = StubChat('{"answerable": true, "claims": []}')
    GroqLLM("key", "llama-3.3-70b-versatile", client=client).generate_json("the question", ANSWER_SCHEMA)
    call = client.calls[0]
    assert call["response_format"] == {"type": "json_object"}
    content = call["messages"][0]["content"]
    assert content.startswith("the question") and "JSON Schema" in content and '"answerable"' in content


def test_groq_text_generation_sends_no_response_format():
    client = StubChat("rewritten question")
    assert GroqLLM("key", "openai/gpt-oss-120b", client=client).generate_text("p") == "rewritten question"
    assert "response_format" not in client.calls[0]


def test_groq_second_attempt_goes_to_the_fallback_model_and_overload_reads_as_busy():
    client = StubChat(RuntimeError("Error code: 429 - rate_limit_exceeded"), "fine")
    assert GroqLLM("key", "big", fallback_model="small", client=client).generate_text("p") == "fine"
    assert [call["model"] for call in client.calls] == ["big", "small"]

    client = StubChat(RuntimeError("Error code: 429"), RuntimeError("Error code: 429"))
    with pytest.raises(GenerationError, match="busy"):
        GroqLLM("key", "big", client=client).generate_text("p")


def test_groq_without_a_key_names_the_variable_to_set():
    with pytest.raises(GenerationError, match="GROQ_API_KEY"):
        GroqLLM("", "openai/gpt-oss-120b").generate_text("hi")


def test_provider_setting_picks_the_client_and_its_own_key_and_models():
    groq = make_llm(Settings(_env_file=None, llm_provider="groq", groq_api_key="gk", gemini_api_key="mk"))
    assert isinstance(groq, GroqLLM)
    assert (groq.api_key, groq.model, groq.fallback_model) == ("gk", "openai/gpt-oss-120b", "openai/gpt-oss-20b")

    gemini = make_llm(Settings(_env_file=None, gemini_api_key="mk", groq_api_key="gk"))
    assert isinstance(gemini, GeminiLLM)
    assert (gemini.api_key, gemini.model, gemini.fallback_model) == ("mk", "gemini-3.8-flash", "gemini-3.5-flash-lite")


def test_unknown_provider_is_rejected_at_start_up():
    with pytest.raises(ValueError):
        Settings(_env_file=None, llm_provider="grok")
