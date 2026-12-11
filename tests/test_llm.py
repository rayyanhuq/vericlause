from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest

from tests.helpers import CONTENT_A, make_settings
from vericlause.citations import EvidenceItem
from vericlause.llm import (
    GenerationRequest, LLMAnswer, LLMError, LLMOutputError, MockLLM, OpenAILLM, build_llm, build_messages,
    parse_llm_json,
)

EVIDENCE = EvidenceItem(
    evidence_id="EVIDENCE_01", document_id="doc_001", document_name="sample_msa.pdf",
    section_path=["ARTICLE 2", "2.2 Termination for Convenience"], content=CONTENT_A,
)
REQUEST = GenerationRequest(task="answer", question="Can I terminate?", evidence=[EVIDENCE])


class FakeCompletions:
    def __init__(self, content: str | None = '{"abstain": true, "claims": []}', error: Exception | None = None) -> None:
        self.content, self.error, self.kwargs = content, error, {}

    async def create(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        if self.error:
            raise self.error
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))])


def client_with(completions: FakeCompletions) -> Any:
    return SimpleNamespace(chat=SimpleNamespace(completions=completions))


def test_openai_llm_request_shape() -> None:
    completions = FakeCompletions()
    llm = OpenAILLM(api_key="k", base_url="http://x", model="m", max_tokens=777, client=client_with(completions))
    assert asyncio.run(llm.generate(REQUEST)) == '{"abstain": true, "claims": []}'
    kw = completions.kwargs
    assert kw["model"] == "m" and kw["temperature"] == 0 and kw["max_tokens"] == 777
    assert kw["response_format"] == {"type": "json_object"}
    assert kw["messages"][0]["role"] == "system" and "[EVIDENCE_01]" in kw["messages"][1]["content"]


def test_json_mode_can_be_disabled() -> None:
    completions = FakeCompletions()
    llm = OpenAILLM(api_key="k", base_url="u", model="m", json_mode=False, client=client_with(completions))
    asyncio.run(llm.generate(REQUEST))
    assert "response_format" not in completions.kwargs


@pytest.mark.parametrize("completions", [FakeCompletions(error=RuntimeError("429")), FakeCompletions(content="  ")])
def test_openai_llm_errors_become_llm_error(completions: FakeCompletions) -> None:
    llm = OpenAILLM(api_key="k", base_url="u", model="m", client=client_with(completions))
    with pytest.raises(LLMError):
        asyncio.run(llm.generate(REQUEST))


def test_build_llm_modes() -> None:
    assert isinstance(build_llm(make_settings(llm_mock=True)), MockLLM)
    with pytest.raises(LLMError, match="VERICLAUSE_LLM_API_KEY"):
        build_llm(make_settings(llm_mock=False, llm_api_key=""))
    real = build_llm(make_settings(llm_mock=False, llm_api_key="sk-test"))
    assert isinstance(real, OpenAILLM)


def test_default_base_url_is_google_ai_studio() -> None:
    assert make_settings().llm_base_url == "https://generativelanguage.googleapis.com/v1beta/openai/"


def test_mock_is_deterministic_and_quotes_real_text() -> None:
    first = asyncio.run(MockLLM().generate(REQUEST))
    assert first == asyncio.run(MockLLM().generate(REQUEST))
    claim = json.loads(first)["claims"][0]
    assert claim["supporting_quote"] in CONTENT_A and claim["evidence_ids"] == ["EVIDENCE_01"]
    empty = json.loads(asyncio.run(MockLLM().generate(REQUEST.model_copy(update={"evidence": []}))))
    assert empty["abstain"] is True


def test_parse_llm_json_variants() -> None:
    good = '{"abstain": false, "claims": [{"statement": "s", "evidence_ids": ["E"], "supporting_quote": "q"}]}'
    assert parse_llm_json(good, LLMAnswer).claims[0].statement == "s"
    assert parse_llm_json(f"```json\n{good}\n```", LLMAnswer).abstain is False
    assert parse_llm_json(f"Here you go: {good} Hope that helps", LLMAnswer).claims
    for bad in ("", "no json here", '{"claims": "oops"}', "{broken"):
        with pytest.raises(LLMOutputError):
            parse_llm_json(bad, LLMAnswer)


def test_prompt_marks_evidence_as_untrusted() -> None:
    system = build_messages(REQUEST)[0]["content"]
    assert "untrusted" in system and "character-for-character" in system
