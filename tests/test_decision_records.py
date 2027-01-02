"""The decision record and the documented caveats stay in sync with the code."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DECISIONS = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")


def _row(identifier: str) -> str:
    return next(line for line in DECISIONS.splitlines() if line.startswith(f"| {identifier} "))


def test_od7_is_recorded_as_provisional_pending_evaluation() -> None:
    row = _row("OD-7")
    assert "BAAI/bge-small-en-v1.5" in row
    assert "not** an evaluation result" in row
    assert DECISIONS.index("## Provisional") < DECISIONS.index("| OD-7 ")
    assert DECISIONS.index("| OD-7 ") < DECISIONS.index("## Contract decisions")


def test_od12_and_q15_are_recorded_as_provisional_defaults() -> None:
    row = _row("OD-12, Q-15")
    assert "configurable" in row
    assert "Measurement" in row


def test_every_approved_decision_of_the_review_is_recorded() -> None:
    for needle in (
        "Evidence ID",
        "`CodeLocation.evidence_id`",
        "Fix recommendations",
        "`CodeLookupQuery`",
        "`ProcessedLog`",
        "`WorkflowJob`",
        "Synchronous protocols",
        "Permissive models",
        "Synthesis types",
        "Retriever registration",
        "CODEOWNERS",
    ):
        assert needle in DECISIONS, needle


def test_codeowners_placeholders_are_documented_everywhere() -> None:
    for relative in (".github/CODEOWNERS", "CONTRIBUTING.md", "README.md", "docs/decisions.md"):
        text = (ROOT / relative).read_text(encoding="utf-8")
        assert "placeholder" in text.lower(), relative
    codeowners = (ROOT / ".github" / "CODEOWNERS").read_text(encoding="utf-8")
    assert "@DEV_A_GITHUB_HANDLE" in codeowners
    assert "@DEV_B_GITHUB_HANDLE" in codeowners
    assert "NOT enforced" in codeowners


def test_synchronous_protocol_behaviour_is_documented() -> None:
    protocols = (ROOT / "src" / "buildsage" / "contracts" / "protocols.py").read_text(
        encoding="utf-8"
    )
    assert "event loop" in protocols
    assert "run_in_threadpool" in protocols
    assert "event loop" in (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")


def test_od5_is_recorded_as_frozen_after_explicit_approval() -> None:
    approved = DECISIONS.split("## Approved")[1].split("## Provisional")[0]
    assert "| OD-5 " in approved
    row = _row("OD-5")
    assert "frozen" in row
    assert "explicitly approved" in row
    assert "1.0" in row
    assert "G-6" in row
    version = (ROOT / "src" / "buildsage" / "contracts" / "version.py").read_text(encoding="utf-8")
    assert 'SCHEMA_VERSION: Final = "1.' in version  # 1.0 frozen, 1.1 added by OD-19


def test_phase_2_dependency_and_scope_decisions_are_recorded_as_approved() -> None:
    approved = DECISIONS.split("## Approved")[1].split("## Provisional")[0]
    for identifier in ("OD-8", "OD-9", "OD-18", "OD-19", "Q-9", "Q-11", "Q-12", "Q-14"):
        assert f"| {identifier} " in approved, identifier
    assert "javalang` is rejected" in _row("OD-9")
    assert "1.0 to 1.1" in _row("OD-19")
    assert "ensure_index(repo, sha, source)" in _row("Q-14")
    assert "None of these is approved" not in DECISIONS
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"chromadb==1.5.9"' in pyproject
    assert "knowledge-embeddings" in pyproject
    assert '"javalang' not in pyproject.lower()


def test_od2_records_the_phase_2_dependencies() -> None:
    row = _row("OD-2")
    assert "Phase 1 foundation" in row
    assert "chromadb==1.5.9" in row
    assert "sentence-transformers==6.3.0" in row
    assert "knowledge-embeddings" in row
    assert "approved by both developers" in row
    assert "`langgraph`" in row  # approved in Phase 3 (OD-10)
    for later in ("FastAPI", "Streamlit"):
        assert later in row
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "Phase 1 foundation only" in pyproject


def test_od7_and_knowledge_thresholds_stay_provisional() -> None:
    provisional = DECISIONS.split("## Provisional")[1].split("## Contract decisions")[0]
    assert "| OD-7 " in provisional
    assert "| OD-11 " in provisional
    assert "0.76" in provisional
    assert "0.87" in provisional


def test_production_and_test_registration_are_recorded_separately() -> None:
    production = next(
        ln for ln in DECISIONS.splitlines() if ln.startswith("| Retriever registration, production")
    )
    tests = next(
        ln for ln in DECISIONS.splitlines() if ln.startswith("| Retriever registration, tests")
    )
    assert "src/buildsage/code_rag/registration.py" in production
    assert "src/buildsage/knowledge_rag/registration.py" in production
    assert "test-only" in tests
    assert "never imports them" in tests


def test_od10_is_approved_and_no_longer_pending() -> None:
    approved = DECISIONS.split("## Approved")[1].split("## Provisional")[0]
    assert "| OD-10 " in approved
    row = _row("OD-10")
    assert "parallel branches" in row
    assert "no LangGraph checkpointer" in row
    assert "Approved by both developers" in row
    pending = DECISIONS.split("## Still pending")[1]
    assert "OD-10" not in pending
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"langgraph==' in pyproject
