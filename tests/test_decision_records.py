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


def test_od5_is_ready_for_review_and_not_claimed_as_frozen() -> None:
    approved = DECISIONS.split("## Approved")[1].split("## Ready for joint review")[0]
    assert "| OD-5 " not in approved
    row = _row("OD-5")
    assert "ready for joint review" in row.lower()
    assert "not formally frozen" in row
    assert "1.0" in row
    assert "explicitly approved" in row
    lowered = DECISIONS.lower()
    assert "contracts v1 (schema version 1.0), including" not in lowered
    version = (ROOT / "src" / "buildsage" / "contracts" / "version.py").read_text(encoding="utf-8")
    assert "frozen at the Phase 1 checkpoint" not in version
    assert 'SCHEMA_VERSION: Final = "1.0"' in version


def test_od2_lists_the_phase_1_foundation_only() -> None:
    row = _row("OD-2")
    assert "Phase 1 foundation" in row
    assert "not** the complete dependency list" in row
    for later in ("LangGraph", "FastAPI", "Streamlit", "ChromaDB", "Sentence Transformers"):
        assert later in row
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "Phase 1 foundation only" in pyproject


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
