from pathlib import Path

import pytest
from pydantic import ValidationError

from app.contracts import Diagnosis, FailureContext, FixResult, SolvedCase
from app.stubs import diagnose, fix

DATA = Path(__file__).resolve().parents[1] / "data"
RUN_IDS = ["1001", "1002", "1003"]


def make_context(run_id: str) -> FailureContext:
    log = (DATA / "sample_logs" / f"{run_id}.log").read_text(encoding="utf-8")
    return FailureContext(
        run_id=run_id,
        repo="example/sample-repo",
        commit_sha="abc1234",
        failed_step="Run pytest",
        log_excerpt=log,
        diff="",
    )


@pytest.mark.parametrize("run_id", RUN_IDS)
def test_sample_diagnosis_json_is_valid(run_id):
    text = (DATA / "sample_diagnoses" / f"{run_id}.json").read_text(encoding="utf-8")
    diagnosis = Diagnosis.model_validate_json(text)
    assert diagnosis.run_id == run_id
    assert diagnosis.status == "diagnosed"
    assert diagnosis.evidence


@pytest.mark.parametrize("run_id", RUN_IDS)
def test_evidence_quotes_appear_in_log(run_id):
    context = make_context(run_id)
    diagnosis = diagnose(context)
    for item in diagnosis.evidence:
        assert item.quote in context.log_excerpt


def test_diagnose_unknown_run_is_not_sure():
    context = make_context("1001").model_copy(update={"run_id": "9999"})
    diagnosis = diagnose(context)
    assert diagnosis.status == "not_sure"
    assert diagnosis.evidence == []


def test_fix_stub_returns_fix_result():
    context = make_context("1001")
    result = fix(context, diagnose(context))
    assert isinstance(result, FixResult)
    assert result.passed and result.pr_url and result.attempts <= 2


def test_fix_stub_does_nothing_when_not_sure():
    context = make_context("1001").model_copy(update={"run_id": "9999"})
    result = fix(context, diagnose(context))
    assert not result.passed and result.pr_url is None and result.attempts == 0


def test_confidence_must_be_between_0_and_1():
    with pytest.raises(ValidationError):
        Diagnosis(run_id="1", cause="x", evidence=[], confidence=1.5, status="diagnosed")


def test_status_must_be_known_value():
    with pytest.raises(ValidationError):
        Diagnosis(run_id="1", cause="x", evidence=[], confidence=0.5, status="maybe")


def test_at_most_two_fix_attempts():
    with pytest.raises(ValidationError):
        FixResult(run_id="1", attempts=3, passed=False)


def test_solved_case_fields():
    case = SolvedCase(run_id="1", log_excerpt="l", cause="c", patch="p")
    assert case.patch == "p"
