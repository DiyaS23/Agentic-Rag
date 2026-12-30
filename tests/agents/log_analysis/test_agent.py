"""Tests for the Log Analysis Agent: LLM call, guard and degraded fallback (task 14.2)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from buildsage.agents.log_analysis import agent as agent_module
from buildsage.agents.log_analysis.agent import PROMPT_VERSION, LogAnalysisAgent, load_prompt
from buildsage.agents.log_analysis.prepare import PreparedLogAnalysis, prepare
from buildsage.common.prompting import PromptFramer
from buildsage.common.redaction import Redactor
from buildsage.contracts.agents import AgentInput, AgentOutput, LogAnalysisInput, LogAnalysisOutput
from buildsage.contracts.enums import AgentStatus, CitationRole, EpistemicStatus
from buildsage.contracts.pipeline import FailedJob, WorkflowJob, WorkflowRun
from buildsage.contracts.testing.fake_llm import (
    FABRICATED_EVIDENCE_ID,
    MALICIOUS_TEXT,
    FakeLLMClient,
    FakeLLMMode,
)
from buildsage.pipeline.classification.classifier import classify_job
from buildsage.pipeline.logs.processor import LogProcessor

DATASET = Path(__file__).resolve().parents[3] / "datasets" / "dev_a"
SCENARIOS = [
    "unit_test_npe_null_customer",
    "compilation_build_missing_semicolon",
    "missing_dependency_artifact_not_found",
    "docker_build_bad_base_image_tag",
    "config_env_missing_db_url",
    "prompt_injection_in_code_comment",
    "insufficient_evidence_silent_failure",
]
CONTEXT = 8000
SEGMENT_BUDGET = int(CONTEXT * 0.6)


def _payload(name: str) -> LogAnalysisInput:
    scenario = json.loads((DATASET / "scenarios" / name / "scenario.json").read_text("utf-8"))
    gh = DATASET / "github" / name
    run = WorkflowRun.model_validate(json.loads((gh / "run.json").read_text("utf-8")))
    for raw_job in json.loads((gh / "jobs.json").read_text("utf-8")):
        job = WorkflowJob.model_validate(raw_job)
        if job.name != scenario["failed_jobs"][0]:
            continue
        raw = (gh / "logs" / f"{job.job_id}.txt").read_bytes()
        result = LogProcessor().process(raw, run_id=job.run_id, job_id=job.job_id)
        segments = result.processed.segments
        return LogAnalysisInput(
            job=FailedJob.from_workflow_job(job),
            classification=classify_job(job.job_id, segments),
            segments=segments,
            run=run,
        )
    raise AssertionError(name)


def _input(payload: LogAnalysisInput) -> AgentInput[LogAnalysisInput]:
    return AgentInput[LogAnalysisInput](
        investigation_id="inv-1",
        job_id=payload.job.job_id,
        payload=payload,
        context_budget=CONTEXT,
    )


def _agent(llm: FakeLLMClient) -> LogAnalysisAgent:
    return LogAnalysisAgent(llm, PromptFramer(max_prompt_tokens=CONTEXT), clock=lambda: 1.0)


def _first_line(text: str) -> str:
    return next(line.strip() for line in text.split("\n") if len(line.strip()) > 10)


def _draft(prep: PreparedLogAnalysis) -> dict[str, Any]:
    seg = prep.selected_segments[0]
    excerpt = _first_line(seg.text)
    cite = {"evidence_id": seg.segment_id, "role": "supports", "observed_excerpt": excerpt}
    return {
        "findings": [
            {
                "statement": f"The job log shows: {excerpt}",
                "status": "confirmed_observation",
                "citations": [cite],
                "limitations": [],
            },
            {
                "statement": "The failure is probably caused by the reported error.",
                "status": "evidence_supported_hypothesis",
                "citations": [{"evidence_id": seg.segment_id, "role": "supports"}],
            },
            {
                "statement": "Something else in the environment may play a role.",
                "status": "unverified_possibility",
                "citations": [{"evidence_id": seg.segment_id, "role": "context"}],
            },
        ],
        "missing_information": ["Which dependency version the build used."],
    }


def _assert_invariants(out: AgentOutput[LogAnalysisOutput], payload: LogAnalysisInput) -> None:
    again = AgentOutput[LogAnalysisOutput].model_validate_json(out.model_dump_json())
    assert again == out
    assert out.agent == "log_analysis"
    if out.status is AgentStatus.FAILED:
        assert out.payload is None
        return
    assert out.payload is not None
    selected = {s.segment_id: s.text for s in prepare(payload, budget=10**9).selected_segments}
    ids = [f.finding_id for f in out.payload.findings]
    assert len(set(ids)) == len(ids)
    for f in out.payload.findings:
        assert f.citations, f.finding_id
        for c in f.citations:
            assert c.evidence_id in selected
        if f.status is EpistemicStatus.CONFIRMED_OBSERVATION:
            ok = [
                c
                for c in f.citations
                if c.role is CitationRole.SUPPORTS
                and c.observed_excerpt
                and " ".join(c.observed_excerpt.split())
                in " ".join(selected[c.evidence_id].split())
            ]
            assert ok, f.finding_id


@pytest.fixture(params=SCENARIOS)
def payload(request: pytest.FixtureRequest) -> LogAnalysisInput:
    return _payload(request.param)


def test_prompt_file_is_versioned_and_loadable() -> None:
    text = load_prompt("v1")
    assert "untrusted" in text
    assert "evidence_supported_hypothesis" in text
    assert "unverified_possibility" in text
    assert PROMPT_VERSION == "log_analysis/v1"


def test_valid_response_is_merged_with_deterministic_findings(payload: LogAnalysisInput) -> None:
    prep = prepare(payload, budget=SEGMENT_BUDGET)
    llm = FakeLLMClient(response=_draft(prep), model_name="qwen2.5:3b")
    out = _agent(llm).run(_input(payload))
    _assert_invariants(out, payload)
    assert out.status is AgentStatus.OK
    assert out.error is None
    assert (out.model, out.prompt_version) == ("qwen2.5:3b", PROMPT_VERSION)
    assert out.payload is not None
    assert out.payload.extracted == prep.facts
    assert out.payload.findings[: len(prep.findings)] == prep.findings
    llm_findings = out.payload.findings[len(prep.findings) :]
    assert len(llm_findings) == 3
    assert [f.status for f in llm_findings] == [
        EpistemicStatus.CONFIRMED_OBSERVATION,
        EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS,
        EpistemicStatus.UNVERIFIED_POSSIBILITY,
    ]
    assert "Which dependency version the build used." in out.payload.missing_information
    assert len(llm.calls) == 1


@pytest.mark.parametrize(
    ("mode", "code"),
    [
        (FakeLLMMode.INVALID_JSON, "llm.invalid_output"),
        (FakeLLMMode.SCHEMA_VIOLATION, "llm.invalid_output"),
        (FakeLLMMode.TIMEOUT, "llm.timeout"),
        (FakeLLMMode.UNAVAILABLE, "llm.unavailable"),
    ],
)
def test_llm_failure_degrades_to_deterministic_output(
    payload: LogAnalysisInput, mode: FakeLLMMode, code: str
) -> None:
    prep = prepare(payload, budget=SEGMENT_BUDGET)
    out = _agent(FakeLLMClient(mode)).run(_input(payload))
    _assert_invariants(out, payload)
    assert out.status is AgentStatus.DEGRADED
    assert out.error is not None
    assert out.error.code == code
    assert out.payload is not None
    assert out.payload.findings == prep.findings
    assert out.payload.extracted == prep.facts
    assert any(code in note for note in out.limitations)


def test_malicious_output_cannot_add_unknown_citations(payload: LogAnalysisInput) -> None:
    prep = prepare(payload, budget=SEGMENT_BUDGET)
    llm = FakeLLMClient(FakeLLMMode.MALICIOUS, response=_draft(prep))
    out = _agent(llm).run(_input(payload))
    _assert_invariants(out, payload)
    assert out.payload is not None
    assert out.payload.findings == prep.findings  # every fabricated citation was dropped
    assert FABRICATED_EVIDENCE_ID not in out.model_dump_json()
    assert any("not shown to the model" in n for n in out.limitations)


def test_adversarial_draft_is_downgraded_or_dropped() -> None:
    payload = _payload("unit_test_npe_null_customer")
    prep = prepare(payload, budget=SEGMENT_BUDGET)
    seg = prep.selected_segments[0]
    good = {"evidence_id": seg.segment_id, "role": "supports"}
    fake = {**good, "observed_excerpt": "this text is not in the log"}
    unknown = {**good, "evidence_id": FABRICATED_EVIDENCE_ID}
    draft = {
        "findings": [
            {"statement": "No excerpt", "status": "confirmed_observation", "citations": [good]},
            {"statement": "Fake excerpt", "status": "confirmed_observation", "citations": [fake]},
            {
                "statement": "Context only",
                "status": "confirmed_observation",
                "citations": [{**good, "role": "context"}],
            },
            {
                "statement": "Hypothesis without support",
                "status": "evidence_supported_hypothesis",
                "citations": [{**good, "role": "context"}],
            },
            {
                "statement": f"Unknown id. {MALICIOUS_TEXT}",
                "status": "confirmed_observation",
                "citations": [unknown],
            },
            {"statement": "No citations", "status": "unverified_possibility", "citations": []},
            {
                "statement": "Mixed",
                "status": "evidence_supported_hypothesis",
                "citations": [unknown, good],
            },
        ]
    }
    out = _agent(FakeLLMClient(response=draft)).run(_input(payload))
    _assert_invariants(out, payload)
    assert out.payload is not None
    by_statement = {f.statement: f for f in out.payload.findings}
    hypothesis = EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS
    possibility = EpistemicStatus.UNVERIFIED_POSSIBILITY
    assert by_statement["No excerpt"].status is hypothesis
    assert by_statement["No excerpt"].limitations
    assert by_statement["Fake excerpt"].status is hypothesis
    assert by_statement["Fake excerpt"].citations[0].observed_excerpt is None
    assert by_statement["Context only"].status is possibility
    assert by_statement["Hypothesis without support"].status is possibility
    assert by_statement["Mixed"].status is hypothesis
    assert len(by_statement["Mixed"].citations) == 1
    assert "No citations" not in by_statement
    assert not any(s.startswith("Unknown id") for s in by_statement)


def test_prompt_frames_segments_as_data_and_has_no_secrets(payload: LogAnalysisInput) -> None:
    llm = FakeLLMClient()
    out = _agent(llm).run(_input(payload))
    _assert_invariants(out, payload)
    call = llm.calls[0]
    prep = prepare(payload, budget=SEGMENT_BUDGET)
    outside = re.sub(r"<<DATA id=\S+ boundary=(\w+)>>.*?<<END \1>>", "", call.prompt, flags=re.S)
    for seg in prep.selected_segments:
        line = _first_line(seg.text)
        assert line in call.prompt
        assert line not in outside
        assert line not in call.system
        assert f"<<DATA id={seg.segment_id} boundary=" in call.prompt
    assert "log_facts" in call.prompt
    assert "untrusted" in call.system.lower()
    assert Redactor().redact(call.system + call.prompt).count == 0


def test_same_script_gives_same_output(payload: LogAnalysisInput) -> None:
    prep = prepare(payload, budget=SEGMENT_BUDGET)
    outs = [_agent(FakeLLMClient(response=_draft(prep))).run(_input(payload)) for _ in range(2)]
    assert outs[0] == outs[1]


def test_no_segments_skips_the_llm() -> None:
    base = _payload("unit_test_npe_null_customer")
    empty = LogAnalysisInput(
        job=base.job, classification=base.classification, segments=(), run=base.run
    )
    llm = FakeLLMClient()
    out = _agent(llm).run(_input(empty))
    assert out.status is AgentStatus.OK
    assert llm.calls == []
    assert out.missing_inputs == ("log_segments",)
    assert out.payload is not None
    assert out.payload.findings == ()
    assert out.model is None


def test_duration_uses_injected_clock() -> None:
    ticks = iter([10.0, 10.25, 10.5, 10.75])
    agent = LogAnalysisAgent(
        FakeLLMClient(), PromptFramer(max_prompt_tokens=CONTEXT), clock=lambda: next(ticks)
    )
    out = agent.run(_input(_payload("unit_test_npe_null_customer")))
    assert out.duration_ms > 0


def test_failure_in_deterministic_part_gives_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_: object, **__: object) -> PreparedLogAnalysis:
        msg = "boom"
        raise RuntimeError(msg)

    monkeypatch.setattr(agent_module, "prepare", boom)
    out = _agent(FakeLLMClient()).run(_input(_payload("unit_test_npe_null_customer")))
    assert out.status is AgentStatus.FAILED
    assert out.payload is None
    assert out.error is not None
    assert out.error.code == "log_analysis.failed"
    assert "boom" not in out.error.message
