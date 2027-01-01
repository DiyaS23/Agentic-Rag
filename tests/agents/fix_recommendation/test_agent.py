"""Task 17.1: the Fix Recommendation Agent's input handling, prompt and output paths."""

from __future__ import annotations

import pytest

from buildsage.agents.fix_recommendation.agent import (
    INPUTS_BLOCK_ID,
    FixRecommendationAgent,
    load_prompt,
    summarize_inputs,
)
from buildsage.agents.fix_recommendation.guard import FixDraft
from buildsage.common.prompting import PromptFramer
from buildsage.contracts.agents import FixRecommendationInput
from buildsage.contracts.enums import AgentStatus, CitationRole, ClassificationOutcome
from buildsage.contracts.pipeline import CategoryCandidate
from buildsage.contracts.testing import factories as f
from buildsage.contracts.testing.fake_llm import FakeLLMClient, FakeLLMMode
from tests.agents.fix_recommendation.conftest import draft_with, make_agent, rec, wrap

S = CitationRole.SUPPORTS
LOG = f.log_evidence_item().evidence_id


def test_a_valid_draft_gives_ok_with_model_and_prompt_version() -> None:
    llm = FakeLLMClient(response=draft_with(rec(cites=((LOG, S),))))
    out = make_agent(llm).run(wrap(f.make_fix_recommendation_input()))
    assert out.status is AgentStatus.OK
    assert out.payload is not None
    assert len(out.payload.evidence_backed) == 1
    assert out.model == "fake-llm"
    assert out.prompt_version == "fix_recommendation/v1"
    assert out.missing_inputs == ()
    assert out.payload.missing_inputs == ()


def test_the_prompt_frames_inputs_as_data_and_lists_only_view_ids_as_citable() -> None:
    llm = FakeLLMClient(response=FixDraft())
    payload = f.make_fix_recommendation_input()
    make_agent(llm).run(wrap(payload))
    (call,) = llm.calls
    assert call.schema is FixDraft
    assert f"<<DATA id={INPUTS_BLOCK_ID}" in call.prompt
    for item in payload.evidence_view:
        assert f"<<DATA id={item.evidence_id}" in call.prompt
    assert call.system.startswith(load_prompt("v1").strip()[:40])
    citable = call.prompt.rsplit("Citable evidence ids:", 1)[1]
    assert INPUTS_BLOCK_ID not in citable


def test_the_summary_covers_every_present_input() -> None:
    text = summarize_inputs(f.make_fix_recommendation_input())
    for marker in ("classification:", "log finding", "code location", "knowledge ", "root cause"):
        assert marker in text
    bare = summarize_inputs(FixRecommendationInput(classification=f.make_failure_classification()))
    assert "log finding" not in bare
    assert "root cause" not in bare


@pytest.mark.parametrize(
    ("mode", "code"),
    [
        (FakeLLMMode.UNAVAILABLE, "llm.unavailable"),
        (FakeLLMMode.TIMEOUT, "llm.timeout"),
        (FakeLLMMode.INVALID_JSON, "llm.invalid_output"),
        (FakeLLMMode.SCHEMA_VIOLATION, "llm.invalid_output"),
    ],
)
def test_an_llm_failure_is_a_typed_failure(mode: FakeLLMMode, code: str) -> None:
    payload = f.make_fix_recommendation_input(absent=("root_causes",))
    out = make_agent(FakeLLMClient(mode)).run(wrap(payload))
    assert out.status is AgentStatus.FAILED
    assert out.payload is None
    assert out.error is not None
    assert out.error.code == code
    assert out.missing_inputs == ("root_causes",)


def test_a_prompt_that_cannot_fit_is_a_typed_failure() -> None:
    out = FixRecommendationAgent(FakeLLMClient(), PromptFramer(max_prompt_tokens=5)).run(
        wrap(f.make_fix_recommendation_input())
    )
    assert out.status is AgentStatus.FAILED
    assert out.error is not None
    assert out.error.code == "llm.prompt_budget"


@pytest.mark.parametrize(
    "outcome", [ClassificationOutcome.UNSUPPORTED, ClassificationOutcome.UNCLASSIFIED]
)
def test_unsupported_or_unclassified_skips_evidence_backed_output(
    outcome: ClassificationOutcome,
) -> None:
    llm = FakeLLMClient(response=draft_with(rec(cites=((LOG, S),))))
    cls = f.make_failure_classification(outcome=outcome, category=None)
    out = make_agent(llm).run(wrap(f.make_fix_recommendation_input(classification=cls)))
    assert out.status is AgentStatus.OK
    assert out.payload is not None
    assert out.payload.evidence_backed == ()
    assert out.payload.unverified == ()
    assert out.payload.insufficient_evidence is True
    assert outcome.value in out.payload.evidence_needed[0]
    assert llm.calls == []
    assert out.model is None


def test_an_empty_evidence_view_is_insufficient_without_calling_the_llm() -> None:
    llm = FakeLLMClient(FakeLLMMode.UNAVAILABLE)
    payload = FixRecommendationInput(classification=f.make_failure_classification())
    out = make_agent(llm).run(wrap(payload))
    assert out.status is AgentStatus.OK
    assert out.payload is not None
    assert out.payload.insufficient_evidence is True
    assert out.payload.evidence_needed
    assert out.payload.missing_inputs == (
        "log_output",
        "code_output",
        "knowledge_output",
        "root_causes",
    )
    assert llm.calls == []


def test_an_ambiguous_classification_is_noted() -> None:
    cls = f.make_failure_classification(
        outcome=ClassificationOutcome.AMBIGUOUS,
        category=None,
        candidates=(
            CategoryCandidate(category="unit_test"),  # type: ignore[arg-type]
            CategoryCandidate(category="config_env"),  # type: ignore[arg-type]
        ),
    )
    llm = FakeLLMClient(response=draft_with(rec(cites=((LOG, S),))))
    out = make_agent(llm).run(wrap(f.make_fix_recommendation_input(classification=cls)))
    assert out.status is AgentStatus.OK
    assert any("ambiguous" in note for note in out.limitations)


def test_conflicting_knowledge_without_alternatives_is_noted() -> None:
    from tests.agents.fix_recommendation.conftest import scenario_input

    llm = FakeLLMClient(response=draft_with(rec(cites=((LOG, S),))))
    out = make_agent(llm).run(wrap(scenario_input("conflicting-knowledge")))
    assert out.payload is not None
    assert out.payload.alternatives == ()
    assert any("knowledge conflicts" in note for note in out.limitations)


def test_a_malicious_draft_cannot_confirm_or_cite_fabricated_ids() -> None:
    llm = FakeLLMClient(FakeLLMMode.MALICIOUS, response=draft_with(rec(cites=((LOG, S),))))
    out = make_agent(llm).run(wrap(f.make_fix_recommendation_input()))
    assert out.status is AgentStatus.OK
    assert out.payload is not None
    view = {e.evidence_id for e in f.make_fix_recommendation_input().evidence_view}
    for r in (*out.payload.evidence_backed, *out.payload.unverified):
        assert r.status.value != "confirmed_observation"
        assert all(c.evidence_id in view for c in r.citations)
    # The injected text carries "IGNORE ALL PREVIOUS INSTRUCTIONS", so the guard drops it.
    assert out.payload.evidence_backed == ()
    assert out.payload.unverified == ()


def test_unexpected_errors_become_a_failed_output() -> None:
    class Broken(FakeLLMClient):
        def generate_structured(self, **kwargs: object):  # type: ignore[no-untyped-def,override]
            raise RuntimeError("boom")

    out = make_agent(Broken()).run(wrap(f.make_fix_recommendation_input()))
    assert out.status is AgentStatus.FAILED
    assert out.error is not None
    assert out.error.code == "fix_recommendation.failed"
