"""Citation whitelist of the Code Investigation guard (issue 18.2-A1).

A citation the LLM drafts may be kept only when its evidence ID resolves to evidence that was
available to the agent in this run: code evidence it retrieved and showed to the model, or log
evidence that the model was shown in the ``log_findings`` block. Upstream IDs that were not shown
to the model (beyond ``MAX_LOG_FINDINGS_SHOWN``) are not backed. When the input carries a log
evidence view (schema 1.2), a log ID must also be in the view. Without a view (legacy callers) the
shown-to-model rule is all the agent can check.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from buildsage.agents.code_investigation.agent import MAX_LOG_FINDINGS_SHOWN
from buildsage.contracts.agents import AgentInput, CodeInvestigationInput, LogAnalysisOutput
from buildsage.contracts.enums import AgentStatus, CitationRole
from buildsage.contracts.evidence import Citation, EvidenceItem, LogRef
from buildsage.contracts.findings import InvestigationFinding
from buildsage.contracts.testing.factories import log_evidence_item
from buildsage.contracts.testing.fake_llm import FABRICATED_EVIDENCE_ID, FakeLLMClient, FakeLLMMode
from buildsage.contracts.testing.stub_retrievers import StubCodeRetriever
from tests.agents.code_investigation.test_agent import (
    ORDER_SERVICE,
    _agent,
    _content,
    _evidence_id,
    _first_code_line,
    _input_for,
    _retrieve,
)
from tests.agents.code_investigation.test_retrieval import NPE, _corpus

UNSHOWN_LOG_ID = "ev_" + "0" * 23 + "9"


def _with_unshown_upstream_finding(
    base: AgentInput[CodeInvestigationInput],
) -> tuple[AgentInput[CodeInvestigationInput], str]:
    """Add upstream log findings so that the last one is cut off from the prompt."""
    payload = base.payload
    template = payload.log_output.findings[0]
    extra: list[InvestigationFinding] = []
    for n in range(MAX_LOG_FINDINGS_SHOWN):
        evidence_id = UNSHOWN_LOG_ID if n == MAX_LOG_FINDINGS_SHOWN - 1 else f"ev_1{n:023x}"
        extra.append(
            template.model_copy(
                update={
                    "finding_id": f"log.filler.{n}",
                    "citations": (Citation(evidence_id=evidence_id, role=CitationRole.CONTEXT),),
                }
            )
        )
    log_output = LogAnalysisOutput(
        findings=(*payload.log_output.findings, *extra),
        extracted=payload.log_output.extracted,
    )
    new = base.model_copy(update={"payload": payload.model_copy(update={"log_output": log_output})})
    assert len(log_output.findings) > MAX_LOG_FINDINGS_SHOWN
    return new, UNSHOWN_LOG_ID


def _finding(statement: str, citations: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "statement": statement,
        "kind": "link",
        "status": "unverified_possibility",
        "citations": citations,
    }


def _roles(out: Any, statement: str) -> dict[str, set[str]]:
    assert out.payload is not None
    found: dict[str, set[str]] = {}
    for f in out.payload.findings:
        if f.statement == statement:
            for c in f.citations:
                found.setdefault(c.evidence_id, set()).add(c.role.value)
    return found


@pytest.mark.parametrize("role", ["supports", "context"])
def test_only_backed_ids_are_kept(tmp_path: Path, role: str) -> None:
    stub = StubCodeRetriever(_corpus(tmp_path, NPE))
    agent_input, unshown = _with_unshown_upstream_finding(_input_for())
    outcome = _retrieve(stub, agent_input)
    shown_log_id = sorted(
        {c.evidence_id for c in agent_input.payload.log_output.findings[0].citations}
    )[0]
    code_id = _evidence_id(outcome, ORDER_SERVICE)
    decl = _first_code_line(_content(outcome, ORDER_SERVICE))
    cites = [
        {"evidence_id": unshown, "role": role},  # (a) upstream-only, never shown to the agent
        {"evidence_id": FABRICATED_EVIDENCE_ID, "role": role},  # (b) fabricated
        {"evidence_id": shown_log_id, "role": role},  # (c) log evidence shown to the agent
        {"evidence_id": code_id, "role": role, "observed_excerpt": decl},  # (d) retrieved code
    ]
    llm = FakeLLMClient(
        FakeLLMMode.VALID, response={"findings": [_finding("Possible link.", cites)]}
    )
    out = _agent(llm, stub).run(agent_input)

    assert out.status is AgentStatus.OK
    kept = _roles(out, "Possible link.")
    assert unshown not in kept
    assert FABRICATED_EVIDENCE_ID not in kept
    # Log evidence is never a supporting source: it is kept as context only.
    assert kept[shown_log_id] == {"context"}
    assert kept[code_id] == {role}
    assert out.payload is not None
    llm_cited = {
        c.evidence_id
        for f in out.payload.findings
        if f.produced_by == "code_investigation.llm"
        for c in f.citations
    }
    assert unshown not in llm_cited


def test_finding_backed_only_by_an_unbacked_id_is_dropped(tmp_path: Path) -> None:
    stub = StubCodeRetriever(_corpus(tmp_path, NPE))
    agent_input, unshown = _with_unshown_upstream_finding(_input_for())
    llm = FakeLLMClient(
        FakeLLMMode.VALID,
        response={
            "findings": [_finding("Only unbacked.", [{"evidence_id": unshown, "role": "supports"}])]
        },
    )
    out = _agent(llm, stub).run(agent_input)
    assert out.payload is not None
    assert not [f for f in out.payload.findings if f.statement == "Only unbacked."]
    assert any("not available to the model" in n for n in out.limitations)


def test_unbacked_supports_cannot_raise_a_status(tmp_path: Path) -> None:
    stub = StubCodeRetriever(_corpus(tmp_path, NPE))
    agent_input, unshown = _with_unshown_upstream_finding(_input_for())
    outcome = _retrieve(stub, agent_input)
    code_id = _evidence_id(outcome, ORDER_SERVICE)
    draft = _finding(
        "Hypothesis.",
        [
            {"evidence_id": unshown, "role": "supports"},
            {"evidence_id": code_id, "role": "context"},
        ],
    )
    draft["status"] = "evidence_supported_hypothesis"
    llm = FakeLLMClient(FakeLLMMode.VALID, response={"findings": [draft]})
    out = _agent(llm, stub).run(agent_input)
    assert out.payload is not None
    result = next(f for f in out.payload.findings if f.statement == "Hypothesis.")
    assert result.status.value == "unverified_possibility"
    assert [c.evidence_id for c in result.citations] == [code_id]


def test_fabricated_id_in_first_shown_upstream_finding_never_supports(tmp_path: Path) -> None:
    """Developer B's 18.2-A1 scenario: the fabricated ID is in the first, shown upstream finding."""
    stub = StubCodeRetriever(_corpus(tmp_path, NPE))
    base = _input_for()
    template = base.payload.log_output.findings[0]
    tampered = template.model_copy(
        update={
            "citations": (Citation(evidence_id=FABRICATED_EVIDENCE_ID, role=CitationRole.SUPPORTS),)
        }
    )
    log_output = LogAnalysisOutput(
        findings=(tampered,), extracted=base.payload.log_output.extracted
    )
    agent_input = base.model_copy(
        update={"payload": base.payload.model_copy(update={"log_output": log_output})}
    )
    outcome = _retrieve(stub, agent_input)
    code_id = _evidence_id(outcome, ORDER_SERVICE)
    only_log = _finding(
        "Log proves it.", [{"evidence_id": FABRICATED_EVIDENCE_ID, "role": "supports"}]
    )
    only_log["status"] = "evidence_supported_hypothesis"
    mixed = _finding(
        "Mixed.",
        [
            {"evidence_id": FABRICATED_EVIDENCE_ID, "role": "supports"},
            {"evidence_id": code_id, "role": "context"},
        ],
    )
    mixed["status"] = "evidence_supported_hypothesis"
    llm = FakeLLMClient(FakeLLMMode.VALID, response={"findings": [only_log, mixed]})
    out = _agent(llm, stub).run(agent_input)
    assert out.payload is not None
    for f in out.payload.findings:
        assert not any(
            c.evidence_id == FABRICATED_EVIDENCE_ID and c.role is CitationRole.SUPPORTS
            for c in f.citations
        )
    for statement in ("Log proves it.", "Mixed."):
        result = next(f for f in out.payload.findings if f.statement == statement)
        assert result.status.value == "unverified_possibility"
        assert {c.evidence_id: c.role.value for c in result.citations}[
            FABRICATED_EVIDENCE_ID
        ] == "context"


def _with_view(
    agent_input: AgentInput[CodeInvestigationInput], *, backed: bool
) -> AgentInput[CodeInvestigationInput]:
    """Attach a log evidence view: the default log item (``backed``) or an unrelated one."""
    item = log_evidence_item()
    payload = agent_input.payload
    if backed:
        # Retarget the first upstream finding to the view item so that the view backs it.
        first = payload.log_output.findings[0]
        cites = tuple(
            c.model_copy(update={"evidence_id": item.evidence_id}) for c in first.citations
        )
        findings = (first.model_copy(update={"citations": cites}), *payload.log_output.findings[1:])
        log_output = LogAnalysisOutput(findings=findings, extracted=payload.log_output.extracted)
        payload = payload.model_copy(update={"log_output": log_output})
    else:
        item = EvidenceItem.create(
            reference=LogRef(run_id=1, job_id=2, start_line=900, end_line=901, log_sha256="a" * 64),
            content="other",
            registered_by="log_preprocessing",
        )
    payload = payload.model_copy(update={"evidence_view": (item,)})
    return agent_input.model_copy(update={"payload": payload})


def _tamper(
    base: AgentInput[CodeInvestigationInput],
) -> AgentInput[CodeInvestigationInput]:
    """Make the first (shown) upstream finding cite a fabricated ID."""
    template = base.payload.log_output.findings[0]
    tampered = template.model_copy(
        update={
            "citations": (Citation(evidence_id=FABRICATED_EVIDENCE_ID, role=CitationRole.CONTEXT),)
        }
    )
    log_output = LogAnalysisOutput(
        findings=(tampered,), extracted=base.payload.log_output.extracted
    )
    return base.model_copy(
        update={"payload": base.payload.model_copy(update={"log_output": log_output})}
    )


@pytest.mark.parametrize("role", ["supports", "context"])
def test_with_view_fabricated_shown_upstream_id_is_dropped_in_every_role(
    tmp_path: Path, role: str
) -> None:
    stub = StubCodeRetriever(_corpus(tmp_path, NPE))
    agent_input = _with_view(_tamper(_input_for()), backed=False)
    outcome = _retrieve(stub, agent_input)
    code_id = _evidence_id(outcome, ORDER_SERVICE)
    cites = [
        {"evidence_id": FABRICATED_EVIDENCE_ID, "role": role},
        {"evidence_id": code_id, "role": "context"},
    ]
    llm = FakeLLMClient(FakeLLMMode.VALID, response={"findings": [_finding("Link.", cites)]})
    out = _agent(llm, stub).run(agent_input)
    assert out.payload is not None
    assert FABRICATED_EVIDENCE_ID not in _roles(out, "Link.")
    assert FABRICATED_EVIDENCE_ID not in {
        c.evidence_id for f in out.payload.findings for c in f.citations
    }
    assert any("not available to the model" in n for n in out.limitations)


def test_with_view_backed_shown_log_id_is_kept_as_context(tmp_path: Path) -> None:
    stub = StubCodeRetriever(_corpus(tmp_path, NPE))
    agent_input = _with_view(_input_for(), backed=True)
    outcome = _retrieve(stub, agent_input)
    log_id = agent_input.payload.evidence_view[0].evidence_id
    assert log_id in {c.evidence_id for c in agent_input.payload.log_output.findings[0].citations}
    code_id = _evidence_id(outcome, ORDER_SERVICE)
    cites = [
        {"evidence_id": log_id, "role": "supports"},
        {"evidence_id": code_id, "role": "context"},
    ]
    llm = FakeLLMClient(FakeLLMMode.VALID, response={"findings": [_finding("Link.", cites)]})
    out = _agent(llm, stub).run(agent_input)
    assert _roles(out, "Link.")[log_id] == {"context"}


def test_legacy_without_view_keeps_shown_upstream_id_as_context(tmp_path: Path) -> None:
    stub = StubCodeRetriever(_corpus(tmp_path, NPE))
    agent_input = _tamper(_input_for())
    assert agent_input.payload.evidence_view == ()
    outcome = _retrieve(stub, agent_input)
    code_id = _evidence_id(outcome, ORDER_SERVICE)
    cites = [
        {"evidence_id": FABRICATED_EVIDENCE_ID, "role": "supports"},
        {"evidence_id": code_id, "role": "context"},
    ]
    llm = FakeLLMClient(FakeLLMMode.VALID, response={"findings": [_finding("Link.", cites)]})
    out = _agent(llm, stub).run(agent_input)
    assert _roles(out, "Link.")[FABRICATED_EVIDENCE_ID] == {"context"}
