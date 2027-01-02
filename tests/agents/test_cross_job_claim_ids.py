"""Cross-job claim IDs of the Log Analysis and Code Investigation agents (Developer A).

Accepted decision: every agent includes the job ID in the claim IDs it generates, so that the
findings of a multi-job run never share an ID. The format is ``<prefix>.<job_id>.<n>``. The
deterministic log findings (``log.<segment_id>.<rule>``) are already job-scoped, because the
segment ID is derived from a ``LogRef`` that contains the job ID.

**Validates: Requirements 12.9**
"""

from __future__ import annotations

import re
from typing import Any

import pytest

from buildsage.agents.code_investigation.agent import CodeInvestigationAgent
from buildsage.agents.log_analysis.agent import LogAnalysisAgent
from buildsage.agents.log_analysis.prepare import prepare
from buildsage.common.prompting import PromptFramer
from buildsage.contracts.agents import (
    AgentInput,
    CodeInvestigationInput,
    CodeInvestigationOutput,
    LogAnalysisInput,
    LogAnalysisOutput,
)
from buildsage.contracts.enums import AgentStatus, RetrievalStatus
from buildsage.contracts.evidence import EvidenceItem
from buildsage.contracts.findings import InvestigationFinding
from buildsage.contracts.pipeline import FailedJob
from buildsage.contracts.report import ValidatedClaims
from buildsage.contracts.testing.fake_llm import FakeLLMClient, FakeLLMMode
from buildsage.contracts.testing.stub_retrievers import StubCodeRetriever
from buildsage.pipeline.classification.classifier import classify_job
from buildsage.pipeline.logs.processor import LogProcessor
from buildsage.validation.registry import EvidenceRegistry
from buildsage.validation.validator import validate
from tests.agents.code_investigation.test_agent_stub import (
    DATASET,
    NPE,
    REPO,
    SHA,
    Case,
    _case,
    _npe_draft,
)
from tests.agents.log_analysis.test_agent import _draft
from tests.agents.log_analysis.test_prepare import _inputs

CONTEXT = 8000
JOBS = (2002, 2003)
LARGE_JOB_ID = 999_999_999_999
MAX_ID_LENGTH = 128
IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")


# ------------------------------------------------------------------------------------- helpers
def _payload(job_id: int) -> LogAnalysisInput:
    """The NPE scenario's failed job, with identical inputs except that it has ``job_id``."""
    base = _inputs(NPE)["test"]
    raw = (DATASET / "github" / NPE / "logs" / f"{base.job.job_id}.txt").read_bytes()
    segments = LogProcessor().process(raw, run_id=base.job.run_id, job_id=job_id).processed.segments
    job = FailedJob.model_validate({**base.job.model_dump(), "job_id": job_id})
    return LogAnalysisInput(
        job=job,
        classification=classify_job(job_id, segments),
        segments=segments,
        run=base.run,
    )


def _log_agent(llm: FakeLLMClient) -> LogAnalysisAgent:
    return LogAnalysisAgent(llm, PromptFramer(max_prompt_tokens=CONTEXT), clock=lambda: 1.0)


def _run_log(payload: LogAnalysisInput, *, with_llm: bool) -> LogAnalysisOutput:
    if with_llm:
        llm = FakeLLMClient(response=_draft(prepare(payload, budget=10**9)))
    else:
        llm = FakeLLMClient(FakeLLMMode.UNAVAILABLE)
    out = _log_agent(llm).run(
        AgentInput[LogAnalysisInput](
            investigation_id="inv-1",
            job_id=payload.job.job_id,
            payload=payload,
            context_budget=CONTEXT,
        )
    )
    assert out.payload is not None
    return out.payload


def _code_input(payload: LogAnalysisInput, log_output: LogAnalysisOutput) -> Any:
    return AgentInput[CodeInvestigationInput](
        investigation_id="inv-1",
        job_id=payload.job.job_id,
        payload=CodeInvestigationInput(
            job=payload.job,
            classification=payload.classification,
            log_output=log_output,
            repository=REPO,
            commit_sha=SHA,
        ),
        context_budget=CONTEXT,
    )


def _run_code(
    case: Case,
    payload: LogAnalysisInput,
    log_output: LogAnalysisOutput,
    *,
    llm_draft: bool,
    empty: bool = False,
) -> tuple[CodeInvestigationOutput, tuple[EvidenceItem, ...]]:
    stub = StubCodeRetriever(() if empty else case.corpus)
    agent_input = _code_input(payload, log_output)
    if llm_draft:
        log_id = sorted(c.evidence_id for f in log_output.findings for c in f.citations)[0]
        first = _code_agent(case, stub, FakeLLMClient(FakeLLMMode.UNAVAILABLE))
        evidence = first.run_with_evidence(agent_input).evidence
        llm = FakeLLMClient(response=_npe_draft(evidence, log_id))
    else:
        llm = FakeLLMClient(FakeLLMMode.UNAVAILABLE) if not empty else FakeLLMClient()
    result = _code_agent(case, stub, llm).run_with_evidence(agent_input)
    assert result.output.status in (AgentStatus.OK, AgentStatus.DEGRADED)
    assert result.output.payload is not None
    return result.output.payload, tuple(result.evidence)


def _code_agent(case: Case, stub: StubCodeRetriever, llm: FakeLLMClient) -> CodeInvestigationAgent:
    return CodeInvestigationAgent(
        llm,
        PromptFramer(max_prompt_tokens=CONTEXT),
        stub,
        stub,
        stub,
        case.source_for,
        clock=lambda: 1.0,
    )


def _ids(findings: tuple[InvestigationFinding, ...]) -> list[str]:
    return [f.finding_id for f in findings]


def _without_id(f: InvestigationFinding) -> dict[str, Any]:
    return f.model_dump(exclude={"finding_id", "job_id"})


def _old_format(finding_id: str, job_id: int) -> str:
    """The ID the agents generated before the job ID was added."""
    return finding_id.replace(f".{job_id}", "", 1)


@pytest.fixture(scope="module")
def case(tmp_path_factory: pytest.TempPathFactory) -> Case:
    return _case(tmp_path_factory.mktemp("cross_job"), NPE)


# -------------------------------------------------------------------------------- log analysis
def test_log_ids_contain_the_job_id_and_are_unique_across_jobs() -> None:
    per_job = {j: _ids(_run_log(_payload(j), with_llm=True).findings) for j in JOBS}
    for job_id, ids in per_job.items():
        llm_ids = [i for i in ids if i.startswith("log.llm.")]
        assert llm_ids == [f"log.llm.{job_id}.{n}" for n in range(1, len(llm_ids) + 1)]
        assert llm_ids
        assert len(set(ids)) == len(ids)
    union = [i for ids in per_job.values() for i in ids]
    assert len(set(union)) == len(union)


def test_log_ids_are_deterministic_and_deterministic_findings_are_job_scoped() -> None:
    first = _run_log(_payload(2002), with_llm=True)
    second = _run_log(_payload(2002), with_llm=True)
    assert _ids(first.findings) == _ids(second.findings)
    segment_ids = {s.segment_id for s in _payload(2002).segments}
    other_ids = {s.segment_id for s in _payload(2003).segments}
    assert segment_ids.isdisjoint(other_ids)
    rule_findings = [f for f in first.findings if not f.finding_id.startswith("log.llm.")]
    assert rule_findings
    for f in rule_findings:
        assert re.fullmatch(r"log\.(ev_[0-9a-f]{24})\..+", f.finding_id)
        assert f.finding_id.split(".")[1] in segment_ids


def test_log_llm_content_is_unchanged_except_for_the_id() -> None:
    outs = {j: _run_log(_payload(j), with_llm=True) for j in JOBS}
    for job_id, out in outs.items():
        own = {s.segment_id for s in _payload(job_id).segments}
        for f in out.findings:
            assert f.job_id == job_id
            assert {c.evidence_id for c in f.citations} <= own
            if f.finding_id.startswith("log.llm."):
                assert re.fullmatch(r"log\.llm\.\d+", _old_format(f.finding_id, job_id))
    a, b = (o.model_dump(exclude={"findings"}) for o in outs.values())
    assert a == b


# --------------------------------------------------------------------------- code investigation
def test_code_ids_contain_the_job_id_and_are_unique_across_jobs(case: Case) -> None:
    per_job: dict[int, list[str]] = {}
    outputs: dict[int, CodeInvestigationOutput] = {}
    for job_id in JOBS:
        payload = _payload(job_id)
        log_out = _run_log(payload, with_llm=False)
        out, _ = _run_code(case, payload, log_out, llm_draft=True)
        outputs[job_id] = out
        per_job[job_id] = _ids(out.findings)
    for job_id, ids in per_job.items():
        observations = [i for i in ids if i.startswith("code.observation.")]
        llm_ids = [i for i in ids if i.startswith("code.llm.")]
        assert observations
        assert observations == [
            f"code.observation.{job_id}.{n}" for n in range(1, len(observations) + 1)
        ]
        assert llm_ids == [f"code.llm.{job_id}.{n}" for n in range(1, len(llm_ids) + 1)]
        assert llm_ids
        assert len(ids) == len(set(ids))
    union = [i for ids in per_job.values() for i in ids]
    assert len(set(union)) == len(union)
    # Only the IDs differ: same citations, statements, statuses and relationships.
    first, second = (outputs[j] for j in JOBS)
    assert first.relationships == second.relationships
    assert first.relevant_locations == second.relevant_locations
    deterministic = [
        [f for f in o.findings if f.finding_id.startswith("code.observation.")]
        for o in (first, second)
    ]
    assert [_without_id(f) for f in deterministic[0]] == [_without_id(f) for f in deterministic[1]]


def test_code_ids_are_deterministic_across_runs(case: Case) -> None:
    payload = _payload(2002)
    log_out = _run_log(payload, with_llm=False)
    runs = [_run_code(case, payload, log_out, llm_draft=True)[0] for _ in range(2)]
    assert runs[0] == runs[1]
    for f in runs[0].findings:
        assert re.fullmatch(r"code\.(observation|llm)\.2002\.\d+", f.finding_id)


def test_no_relevant_code_finding_is_job_scoped_for_two_jobs(case: Case) -> None:
    ids: list[str] = []
    for job_id in JOBS:
        payload = _payload(job_id)
        out, evidence = _run_code(
            case, payload, _run_log(payload, with_llm=False), llm_draft=False, empty=True
        )
        assert out.retrieval_status is RetrievalStatus.NO_RELEVANT_RESULTS
        assert evidence == ()
        (finding,) = out.findings
        assert finding.finding_id == f"code.no_relevant_code.{job_id}"
        ids.append(finding.finding_id)
    assert len(set(ids)) == 2


# ------------------------------------------------------------------------------- validator
def test_combined_findings_pass_the_validator_without_duplicates(case: Case) -> None:
    findings: list[InvestigationFinding] = []
    code_outputs: list[CodeInvestigationOutput] = []
    items: dict[str, EvidenceItem] = {}
    for job_id in JOBS:
        payload = _payload(job_id)
        log_out = _run_log(payload, with_llm=True)
        findings.extend(log_out.findings)
        for seg in payload.segments:
            items[seg.segment_id] = EvidenceItem.create(
                reference=seg.log_ref, content=seg.text, registered_by="log_processor"
            )
        code_out, evidence = _run_code(
            case, payload, _run_log(payload, with_llm=False), llm_draft=True
        )
        findings.extend(code_out.findings)
        code_outputs.append(code_out)
        items.update({e.evidence_id: e for e in evidence})
        empty_out, _ = _run_code(
            case, payload, _run_log(payload, with_llm=False), llm_draft=False, empty=True
        )
        findings.extend(empty_out.findings)
    assert len({f.finding_id for f in findings}) == len(findings)
    registry, _ = EvidenceRegistry.from_items(items.values())
    result = validate(
        ValidatedClaims(findings=tuple(findings)), registry, code_outputs=code_outputs
    )
    assert result.duplicates == ()
    assert result.summary is not None
    assert len(result.summary.entries) == len(findings)


# ------------------------------------------------------------------------- large job IDs
def test_ids_stay_within_the_identifier_limit_for_a_large_job_id(case: Case) -> None:
    payload = _payload(LARGE_JOB_ID)
    log_out = _run_log(payload, with_llm=True)
    code_out, _ = _run_code(case, payload, log_out, llm_draft=True)
    empty_out, _ = _run_code(case, payload, log_out, llm_draft=False, empty=True)
    ids = _ids(log_out.findings) + _ids(code_out.findings) + _ids(empty_out.findings)
    assert f"log.llm.{LARGE_JOB_ID}.1" in ids
    assert f"code.observation.{LARGE_JOB_ID}.1" in ids
    assert f"code.llm.{LARGE_JOB_ID}.1" in ids
    assert f"code.no_relevant_code.{LARGE_JOB_ID}" in ids
    for finding_id in ids:
        assert len(finding_id) <= MAX_ID_LENGTH
        assert IDENTIFIER.fullmatch(finding_id)
