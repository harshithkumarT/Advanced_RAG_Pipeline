"""Ask the model, then keep only what the sources prove."""

from pydantic import BaseModel, StrictBool, StrictInt, StrictStr, ValidationError

from app.generation.llm import LLM, GenerationError
from app.generation.prompts import ANSWER_SCHEMA, build_answer_prompt, build_rewrite_prompt
from app.generation.verifier import verify
from app.models import Answer, Citation, Claim, Evidence

MAX_QUESTION_CHARS = 2000


class _Citation(BaseModel):
    source: StrictInt
    quote: StrictStr


class _Claim(BaseModel):
    text: StrictStr
    citations: list[_Citation] = []


class _ModelAnswer(BaseModel):
    answerable: StrictBool
    claims: list[_Claim]


def rewrite_question(llm: LLM, question: str, history: list[dict] | None) -> str:
    """Make a follow-up stand on its own. Falls back to the question as asked."""
    if not history:
        return question
    try:
        rewritten = llm.generate_text(build_rewrite_prompt(question, history))
    except GenerationError:
        return question
    rewritten = rewritten.strip().strip("\"'").strip()
    first_line = rewritten.splitlines()[0].strip() if rewritten else ""
    return first_line[:MAX_QUESTION_CHARS] or question


def generate_answer(llm: LLM, question: str, evidence: list[Evidence]) -> Answer:
    payload = llm.generate_json(build_answer_prompt(question, evidence), ANSWER_SCHEMA)
    try:
        parsed = _ModelAnswer.model_validate(payload)
    except ValidationError as exc:
        raise GenerationError("The language model returned an answer in an unexpected shape.") from exc

    if not parsed.answerable:
        return Answer(answerable=False)

    claims = [
        Claim(text=c.text, citations=[Citation(source=x.source, quote=x.quote) for x in c.citations])
        for c in parsed.claims
    ]
    kept, sources = verify(claims, evidence)
    dropped = len(claims) - len(kept)
    if not kept:
        return Answer(answerable=False, unsupported_claims=dropped)
    return Answer(answerable=True, claims=kept, sources=sources, unsupported_claims=dropped)
