"""Fake diagnose() and fix() so both people can build against the contract.

Replace these with the real agents at integration time.
"""

from pathlib import Path

from app.contracts import Diagnosis, FailureContext, FixResult

SAMPLE_DIAGNOSES = Path(__file__).resolve().parents[1] / "data" / "sample_diagnoses"


def diagnose(context: FailureContext) -> Diagnosis:
    """Return the saved sample diagnosis for this run_id, or a 'not_sure' answer."""
    path = SAMPLE_DIAGNOSES / f"{context.run_id}.json"
    if path.exists():
        return Diagnosis.model_validate_json(path.read_text(encoding="utf-8"))
    return Diagnosis(
        run_id=context.run_id,
        cause="Unknown",
        evidence=[],
        confidence=0.0,
        status="not_sure",
    )


def fix(context: FailureContext, diagnosis: Diagnosis) -> FixResult:
    """Pretend to fix the failure. Opens no branch and no pull request."""
    if diagnosis.status == "not_sure":
        return FixResult(run_id=context.run_id, attempts=0, passed=False)
    return FixResult(
        run_id=context.run_id,
        attempts=1,
        branch=f"opspilot/fix-{context.run_id}",
        patch="--- a/example.py\n+++ b/example.py\n@@ -1 +1 @@\n-old\n+new\n",
        passed=True,
        run_url="https://example.invalid/runs/" + context.run_id,
        pr_url="https://example.invalid/pull/1",
    )
