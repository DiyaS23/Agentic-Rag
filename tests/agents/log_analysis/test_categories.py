"""Category behaviour tests for the Log Analysis Agent (task 14.3, FR-11.3 to FR-11.7, FR-11.10).

Each test builds the real ``LogAnalysisInput`` from a dev A scenario, scripts a realistic LLM draft
and checks the facts, the statuses and the citations in the agent output.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from buildsage.agents.log_analysis.agent import PRODUCED_BY_LLM, LogAnalysisAgent
from buildsage.agents.log_analysis.prepare import PreparedLogAnalysis, prepare
from buildsage.common.prompting import PromptFramer
from buildsage.contracts.agents import AgentInput, AgentOutput, LogAnalysisInput, LogAnalysisOutput
from buildsage.contracts.enums import AgentStatus, EpistemicStatus
from buildsage.contracts.pipeline import (
    FailedJob,
    LogFacts,
    LogSegment,
    WorkflowJob,
    WorkflowRun,
)
from buildsage.contracts.testing.fake_llm import (
    FABRICATED_EVIDENCE_ID,
    FakeLLMClient,
    FakeLLMMode,
)
from buildsage.pipeline.classification.classifier import classify_job
from buildsage.pipeline.logs.processor import LogProcessor

DATASET = Path(__file__).resolve().parents[3] / "datasets" / "dev_a"
CONTEXT = 8000
CONFIRMED = EpistemicStatus.CONFIRMED_OBSERVATION
HYPOTHESIS = EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS
POSSIBILITY = EpistemicStatus.UNVERIFIED_POSSIBILITY


# ------------------------------------------------------------------------------------ helpers
def _payload(name: str, job_name: str | None = None) -> LogAnalysisInput:
    scenario = json.loads((DATASET / "scenarios" / name / "scenario.json").read_text("utf-8"))
    wanted = job_name or scenario["failed_jobs"][0]
    gh = DATASET / "github" / name
    run = WorkflowRun.model_validate(json.loads((gh / "run.json").read_text("utf-8")))
    for raw_job in json.loads((gh / "jobs.json").read_text("utf-8")):
        job = WorkflowJob.model_validate(raw_job)
        if job.name != wanted:
            continue
        raw = (gh / "logs" / f"{job.job_id}.txt").read_bytes()
        segments = LogProcessor().process(raw, run_id=job.run_id, job_id=job.job_id).processed
        return LogAnalysisInput(
            job=FailedJob.from_workflow_job(job),
            classification=classify_job(job.job_id, segments.segments),
            segments=segments.segments,
            run=run,
        )
    raise AssertionError(name)


def _run(payload: LogAnalysisInput, llm: FakeLLMClient) -> AgentOutput[LogAnalysisOutput]:
    agent = LogAnalysisAgent(llm, PromptFramer(max_prompt_tokens=CONTEXT), clock=lambda: 1.0)
    return agent.run(
        AgentInput[LogAnalysisInput](
            investigation_id="inv-1",
            job_id=payload.job.job_id,
            payload=payload,
            context_budget=CONTEXT,
        )
    )


def _prepare(payload: LogAnalysisInput) -> PreparedLogAnalysis:
    return prepare(payload, budget=int(CONTEXT * 0.6))


def _find_line(prep: PreparedLogAnalysis, anchor: str) -> tuple[str, str]:
    """Return ``(segment_id, line)`` of the first selected line that contains ``anchor``."""
    for seg in prep.selected_segments:
        for line in seg.text.split("\n"):
            if anchor in line:
                return seg.segment_id, line.strip()
    raise AssertionError(anchor)


def _draft(
    prep: PreparedLogAnalysis, anchor: str, hypothesis: str, *, excerpt: str | None = None
) -> dict[str, Any]:
    seg_id, line = _find_line(prep, anchor)
    return {
        "findings": [
            {
                "statement": f"Observed in the job log: {line}",
                "status": "confirmed_observation",
                "citations": [
                    {
                        "evidence_id": seg_id,
                        "role": "supports",
                        "observed_excerpt": excerpt if excerpt is not None else line,
                    }
                ],
            },
            {
                "statement": hypothesis,
                "status": "evidence_supported_hypothesis",
                "citations": [{"evidence_id": seg_id, "role": "supports"}],
            },
            {
                "statement": "A stale cache on the runner might also contribute.",
                "status": "unverified_possibility",
                "citations": [{"evidence_id": seg_id, "role": "context"}],
            },
        ],
        "missing_information": ["The commit that introduced the failure."],
    }


def _llm_findings(out: AgentOutput[LogAnalysisOutput]) -> dict[str, Any]:
    assert out.payload is not None
    return {f.statement: f for f in out.payload.findings if f.produced_by == PRODUCED_BY_LLM}


def _assert_only_selected_citations(out: AgentOutput[LogAnalysisOutput], prep: Any) -> None:
    assert out.payload is not None
    selected = {s.segment_id for s in prep.selected_segments}
    for finding in out.payload.findings:
        assert finding.citations
        assert {c.evidence_id for c in finding.citations} <= selected


# -------------------------------------------------------------------------------------- cases
@dataclass(frozen=True)
class Case:
    scenario: str
    anchor: str
    hypothesis: str
    exact: dict[str, Any] = field(default_factory=dict)
    contains: dict[str, str] = field(default_factory=dict)
    frame: tuple[str, int] | None = None
    job: str | None = None


CASES = [
    Case(
        "compilation_build_missing_semicolon",
        "';' expected",
        "A statement in OrderService.java lacks a terminating semicolon.",
        exact={"message": "';' expected", "exception_type": None},
        frame=("src/main/java/com/example/orders/service/OrderService.java", 29),
    ),
    Case(
        "compilation_build_incompatible_return_type",
        "incompatible types",
        "The controller method returns a String where an Order is declared.",
        exact={
            "message": "incompatible types: java.lang.String cannot be converted to "
            "com.example.orders.model.Order"
        },
        frame=("src/main/java/com/example/orders/controller/OrderController.java", 31),
    ),
    Case(
        "unit_test_npe_null_customer",
        "NullPointerException",
        "The test's mock returns null for the customer, so customer.getId() is called on null.",
        exact={
            "exception_type": "java.lang.NullPointerException",
            "failing_test": "OrderServiceTest.createOrder_ShouldReturnOrder",
        },
        contains={"message": "Cannot invoke"},
        frame=("OrderService.java", 25),
    ),
    Case(
        "unit_test_wrong_cancel_status",
        "expected: <CANCELLED>",
        "cancelOrder leaves the status NEW, so the assertion on CANCELLED fails.",
        exact={
            "exception_type": "org.opentest4j.AssertionFailedError",
            "message": "expected: <CANCELLED> but was: <NEW>",
            "failing_test": "OrderServiceTest.cancelOrder_ShouldSetCancelledStatus",
        },
        frame=("OrderServiceTest.java", 60),
    ),
    Case(
        "missing_dependency_artifact_not_found",
        "Could not find artifact",
        "The pom declares an artifact that does not exist in the configured repositories.",
        exact={
            "missing_artifact": "org.apache.commons:commons-lang3-utils",
            "missing_version": "3.14.0",
        },
    ),
    Case(
        "missing_dependency_unresolvable_version",
        "99.0.0",
        "The declared version of commons-lang3 does not exist in the repository.",
        exact={
            "missing_artifact": "org.apache.commons:commons-lang3",
            "missing_version": "99.0.0",
        },
    ),
    Case(
        "docker_build_bad_base_image_tag",
        "maven:3.9-eclipse-temurin-99",
        "The FROM instruction names an image tag that is not published.",
        exact={"docker_instruction": "FROM docker.io/library/maven:3.9-eclipse-temurin-99"},
    ),
    Case(
        "docker_build_wrong_jar_name",
        "COPY --from=build",
        "The COPY instruction refers to a jar file that the build stage did not produce.",
        exact={"docker_stage": "stage-1 3/3"},
        contains={"docker_instruction": "COPY --from=build /workspace/target/order-management"},
        job="docker",
    ),
    Case(
        "config_env_missing_db_url",
        "DB_URL",
        "The application requires DB_URL and the test environment does not define it.",
        exact={
            "variable_name": "DB_URL",
            "exception_type": "java.lang.IllegalArgumentException",
        },
    ),
    Case(
        "config_env_undefined_property",
        "app.db.hostname",
        "The property app.db.hostname is referenced but not defined in any property source.",
        exact={"variable_name": "app.db.hostname"},
    ),
]
IDS = [c.scenario for c in CASES]


def _assert_facts(facts: LogFacts, case: Case) -> None:
    for name, value in case.exact.items():
        assert getattr(facts, name) == value, name
    for name, part in case.contains.items():
        assert part in (getattr(facts, name) or ""), name
    if case.frame is not None:
        file, line = case.frame
        assert any(
            f.file is not None and f.file.endswith(file) and f.line == line
            for f in facts.stack_frames
        ), facts.stack_frames


# ------------------------------------------------------------------------- category behaviour
@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_category_facts_and_statuses(case: Case) -> None:
    payload = _payload(case.scenario, case.job)
    prep = _prepare(payload)
    llm = FakeLLMClient(response=_draft(prep, case.anchor, case.hypothesis))

    out = _run(payload, llm)

    assert out.status is AgentStatus.OK
    assert out.payload is not None
    _assert_facts(out.payload.extracted, case)
    assert out.payload.extracted == prep.facts
    assert out.payload.findings[: len(prep.findings)] == prep.findings
    assert prep.findings
    _assert_only_selected_citations(out, prep)

    by_text = _llm_findings(out)
    assert len(by_text) == 3
    _, line = _find_line(prep, case.anchor)
    assert by_text[f"Observed in the job log: {line}"].status is CONFIRMED
    assert by_text[case.hypothesis].status is HYPOTHESIS
    assert by_text["A stale cache on the runner might also contribute."].status is POSSIBILITY


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_tampered_excerpt_is_downgraded(case: Case) -> None:
    payload = _payload(case.scenario, case.job)
    prep = _prepare(payload)
    _, line = _find_line(prep, case.anchor)
    llm = FakeLLMClient(
        response=_draft(prep, case.anchor, case.hypothesis, excerpt=f"{line} (tampered)")
    )

    out = _run(payload, llm)

    assert out.status is AgentStatus.OK
    finding = _llm_findings(out)[f"Observed in the job log: {line}"]
    assert finding.status is HYPOTHESIS
    assert any("Downgraded" in item for item in finding.limitations)
    assert all(c.observed_excerpt is None for c in finding.citations)
    assert _llm_findings(out)[case.hypothesis].status is HYPOTHESIS
    assert out.payload is not None
    assert out.payload.extracted == prep.facts
    _assert_only_selected_citations(out, prep)


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_unavailable_llm_degrades_but_keeps_facts(case: Case) -> None:
    payload = _payload(case.scenario, case.job)
    prep = _prepare(payload)

    out = _run(payload, FakeLLMClient(FakeLLMMode.UNAVAILABLE))

    assert out.status is AgentStatus.DEGRADED
    assert out.error is not None
    assert out.payload is not None
    _assert_facts(out.payload.extracted, case)
    assert out.payload.findings == prep.findings
    assert all(f.status is CONFIRMED for f in out.payload.findings)


# ------------------------------------------------------------------ insufficient information
def test_silent_failure_has_no_facts_and_no_confirmed_cause() -> None:
    payload = _payload("insufficient_evidence_silent_failure")
    prep = _prepare(payload)
    draft: dict[str, Any] = {"findings": [], "missing_information": ["The real failure reason."]}
    if prep.selected_segments:
        seg = prep.selected_segments[0]
        draft["findings"].append(
            {
                "statement": "The build failed because the Maven dependency was removed.",
                "status": "confirmed_observation",
                "citations": [
                    {
                        "evidence_id": seg.segment_id,
                        "role": "supports",
                        "observed_excerpt": "Could not find artifact acme:ghost:1.0",
                    }
                ],
            }
        )

    out = _run(payload, FakeLLMClient(response=draft))

    assert out.status is AgentStatus.OK
    assert out.payload is not None
    assert out.payload.extracted == LogFacts()
    assert out.payload.missing_information
    assert all(f.status is not CONFIRMED for f in out.payload.findings)
    _assert_only_selected_citations(out, prep)


def test_fabricated_claim_is_downgraded_and_facts_stay_deterministic() -> None:
    payload = _payload("missing_dependency_artifact_not_found")
    prep = _prepare(payload)
    seg_id, _ = _find_line(prep, "Could not find artifact")
    fake = "Could not find artifact com.fake:ghost-lib:9.9.9"
    draft = {
        "findings": [
            {
                "statement": "The build cannot find com.fake:ghost-lib:9.9.9.",
                "status": "confirmed_observation",
                "citations": [
                    {"evidence_id": seg_id, "role": "supports", "observed_excerpt": fake}
                ],
            },
            {
                "statement": "The ghost-lib dependency is missing from the repository.",
                "status": "confirmed_observation",
                "citations": [
                    {
                        "evidence_id": FABRICATED_EVIDENCE_ID,
                        "role": "supports",
                        "observed_excerpt": fake,
                    }
                ],
            },
        ]
    }

    out = _run(payload, FakeLLMClient(response=draft))

    assert out.status is AgentStatus.OK
    assert out.payload is not None
    assert out.payload.extracted == prep.facts
    assert out.payload.extracted.missing_artifact == "org.apache.commons:commons-lang3-utils"
    llm = _llm_findings(out)
    assert llm["The build cannot find com.fake:ghost-lib:9.9.9."].status is HYPOTHESIS
    assert "The ghost-lib dependency is missing from the repository." not in llm
    assert all(c.observed_excerpt != fake for f in out.payload.findings for c in f.citations)
    _assert_only_selected_citations(out, prep)


def test_unit_test_without_failing_test_name_lists_it_as_missing() -> None:
    payload = _payload("unit_test_npe_null_customer")
    test_class = "OrderServiceTest"  # every "[ERROR] <test>" line names a failing test
    segments: list[LogSegment] = []
    for seg in payload.segments:
        lines = [
            line
            for line in seg.text.split("\n")
            if not (line.lstrip().startswith("[ERROR]") and test_class in line)
        ]
        text = "\n".join(lines)
        if not text.strip():
            continue
        segments.append(
            LogSegment.create(
                run_id=seg.run_id,
                job_id=seg.job_id,
                step_name=seg.step_name,
                start_line=seg.start_line,
                end_line=seg.end_line,
                log_sha256=seg.log_sha256,
                text=text,
                kind=seg.kind,
                matched_rules=seg.matched_rules,
            )
        )
    modified = payload.model_copy(update={"segments": tuple(segments)})
    prep = _prepare(modified)
    hypothesis = "A null customer causes the NullPointerException."
    llm = FakeLLMClient(response=_draft(prep, "NullPointerException", hypothesis))

    out = _run(modified, llm)

    assert out.status is AgentStatus.OK
    assert out.payload is not None
    assert out.payload.extracted.failing_test is None
    assert out.payload.extracted.exception_type == "java.lang.NullPointerException"
    assert any("failing_test" in m for m in out.payload.missing_information)
    assert _llm_findings(out)[hypothesis].status is HYPOTHESIS
    _assert_only_selected_citations(out, prep)
