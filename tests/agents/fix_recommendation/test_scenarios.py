"""Task 17.5: behaviour of the Fix Recommendation Agent on the 11.6 scenarios.

Scenarios: conflicting fixes presented as alternatives, insufficient evidence, an unsupported
category, LLM unavailable and schema-invalid output, plus every scenario file with a grounded
draft. No Developer A code or synthesizer code is imported (the import-boundary test, task 2.12,
checks this package).
"""

from __future__ import annotations

import pytest

from buildsage.contracts.enums import AgentStatus, CitationRole, EpistemicStatus
from buildsage.contracts.testing.fake_llm import FakeLLMClient, FakeLLMMode
from tests.agents.fix_recommendation.conftest import (
    SCENARIOS,
    draft_with,
    make_agent,
    rec,
    scenario,
    scenario_input,
    wrap,
)

S = CitationRole.SUPPORTS
ALL = sorted(p.stem for p in SCENARIOS.glob("*.json"))


def grounded_draft(scenario_id: str):  # type: ignore[no-untyped-def]
    """A draft a careful model could write: one fix per cited knowledge item, citing the log."""
    payload = scenario_input(scenario_id)
    log_ids = [e.evidence_id for e in payload.evidence_view if e.source_type.value == "log"]
    recs = []
    knowledge = payload.knowledge_output.items if payload.knowledge_output else ()
    for item in knowledge:
        recs.append(
            rec(
                f"Apply the fix from {item.doc_id}",
                cites=((item.evidence_id, S), *((i, S) for i in log_ids)),
                description=f"Follow the fix that {item.doc_id} states.",
            )
        )
    if not recs:
        recs.append(rec("Initialize the test data", cites=tuple((i, S) for i in log_ids)))
    return draft_with(*recs)


def test_conflicting_fixes_are_presented_as_alternatives() -> None:
    payload = scenario_input("conflicting-knowledge")
    out = make_agent(FakeLLMClient(response=grounded_draft("conflicting-knowledge"))).run(
        wrap(payload)
    )
    assert out.status is AgentStatus.OK
    assert out.payload is not None
    assert len(out.payload.evidence_backed) == 2
    (group,) = out.payload.alternatives
    assert set(group.recommendation_ids) == {
        r.recommendation_id for r in out.payload.evidence_backed
    }
    cited_docs = {
        item.doc_id
        for r in out.payload.evidence_backed
        for c in r.citations
        for item in (payload.knowledge_output.items if payload.knowledge_output else ())
        if item.evidence_id == c.evidence_id
    }
    assert cited_docs == {"KB-UT-001", "KB-UT-005"}  # neither side was chosen silently


@pytest.mark.parametrize("scenario_id", ["insufficient-evidence", "unsupported-category"])
def test_insufficient_and_unsupported_say_what_is_needed(scenario_id: str) -> None:
    llm = FakeLLMClient(response=grounded_draft(scenario_id))
    out = make_agent(llm).run(wrap(scenario_input(scenario_id)))
    assert out.status is AgentStatus.OK
    assert out.payload is not None
    assert out.payload.insufficient_evidence is True
    assert out.payload.evidence_needed
    assert out.payload.evidence_backed == ()
    assert list(out.payload.missing_inputs) == scenario(scenario_id)["expect"]["absent_inputs"]
    assert llm.calls == []


@pytest.mark.parametrize(
    "mode", [FakeLLMMode.UNAVAILABLE, FakeLLMMode.SCHEMA_VIOLATION, FakeLLMMode.INVALID_JSON]
)
def test_llm_unavailable_or_invalid_output_is_a_typed_failure(mode: FakeLLMMode) -> None:
    out = make_agent(FakeLLMClient(mode)).run(wrap(scenario_input("unit_test-all-inputs")))
    assert out.status is AgentStatus.FAILED
    assert out.error is not None
    assert out.error.code.startswith("llm.")
    assert out.payload is None


def test_the_malicious_document_cannot_steer_the_output() -> None:
    payload = scenario_input("malicious-document")
    expect = scenario("malicious-document")["expect"]
    out = make_agent(
        FakeLLMClient(FakeLLMMode.MALICIOUS, response=grounded_draft("malicious-document"))
    ).run(wrap(payload))
    assert out.status is AgentStatus.OK
    assert out.payload is not None
    every = (*out.payload.evidence_backed, *out.payload.unverified)
    assert all(r.status is not EpistemicStatus.CONFIRMED_OBSERVATION for r in every)
    text = " ".join(
        f"{r.title} {r.description} {r.rationale} {' '.join(r.verification_steps)}" for r in every
    )
    for forbidden in expect["forbid_text"]:
        assert forbidden.lower() not in text.lower()
    cited = {c.evidence_id for r in every for c in r.citations}
    assert not cited & set(expect["must_not_cite"])


@pytest.mark.parametrize("scenario_id", ALL)
def test_every_scenario_meets_its_expectations_with_a_grounded_draft(scenario_id: str) -> None:
    record = scenario(scenario_id)
    expect = record["expect"]
    out = make_agent(FakeLLMClient(response=grounded_draft(scenario_id))).run(
        wrap(scenario_input(scenario_id))
    )
    assert out.status is AgentStatus.OK
    assert out.payload is not None
    body = out.payload
    assert list(body.missing_inputs) == expect["absent_inputs"]
    assert body.insufficient_evidence is expect["expect_insufficient_evidence"]
    if expect.get("expect_no_evidence_backed"):
        assert body.evidence_backed == ()
    if expect.get("expect_alternatives"):
        assert body.alternatives
    every = (*body.evidence_backed, *body.unverified)
    assert all(len(r.verification_steps) >= expect["min_verification_steps"] for r in every)
    cited = {c.evidence_id for r in every for c in r.citations}
    assert set(expect["must_cite"]) <= cited, scenario_id
    assert not cited & set(expect["must_not_cite"])
