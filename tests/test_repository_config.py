"""Checks of the repository configuration files (tasks 1.1, 1.6, 1.7).

These tests keep the foundation honest: approved dependencies only, pinned versions, secrets and
local data ignored, markers registered, and a CI workflow that runs the agreed gates offline.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest
from hypothesis import settings

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

APPROVED_RUNTIME = {
    "pydantic",
    "pydantic-settings",
    "httpx",
    "chromadb",
    "tree-sitter",
    "tree-sitter-java",
    "langgraph",
}
APPROVED_OPTIONAL = {"knowledge-embeddings": {"sentence-transformers"}}
APPROVED_DEV = {"pytest", "hypothesis", "ruff", "mypy"}


def _names(requirements: list[str]) -> set[str]:
    return {re.split(r"[=<>!~\[ ]", r, maxsplit=1)[0].lower() for r in requirements}


# --------------------------------------------------------------------------- packaging
def test_only_approved_dependencies_are_declared() -> None:
    runtime = PYPROJECT["project"]["dependencies"]
    dev = PYPROJECT["dependency-groups"]["dev"]
    assert _names(runtime) == APPROVED_RUNTIME
    assert _names(dev) == APPROVED_DEV


def test_optional_dependencies_are_the_approved_ones_only() -> None:
    optional = PYPROJECT["project"]["optional-dependencies"]
    assert {k: _names(v) for k, v in optional.items()} == APPROVED_OPTIONAL


def test_every_dependency_is_pinned_to_an_exact_version() -> None:
    optional = [
        r for group in PYPROJECT["project"]["optional-dependencies"].values() for r in group
    ]
    declared = [
        *PYPROJECT["project"]["dependencies"],
        *PYPROJECT["dependency-groups"]["dev"],
        *optional,
    ]
    for requirement in declared:
        assert re.fullmatch(r"[A-Za-z0-9_.-]+==\d+(\.\d+)*", requirement), requirement


def test_python_version_is_pinned() -> None:
    assert PYPROJECT["project"]["requires-python"] == ">=3.12,<3.13"
    assert re.fullmatch(r"3\.12\.\d+", (ROOT / ".python-version").read_text().strip())


def test_the_lockfile_exists_and_lists_the_pinned_versions() -> None:
    lock = (ROOT / "uv.lock").read_text(encoding="utf-8")
    for requirement in PYPROJECT["project"]["dependencies"]:
        name, version = requirement.split("==")
        assert re.search(rf'name = "{re.escape(name)}"\nversion = "{re.escape(version)}"', lock)


def test_package_layout_matches_the_approved_design() -> None:
    expected = [
        "contracts/testing",
        "common",
        "pipeline/github",
        "pipeline/logs",
        "pipeline/classification",
        "code_rag",
        "agents/log_analysis",
        "agents/code_investigation",
        "agents/knowledge_retrieval",
        "agents/fix_recommendation",
        "knowledge_rag",
        "synthesis",
        "validation",
        "reporting",
        "orchestration",
        "persistence",
        "api",
    ]
    for relative in expected:
        assert (ROOT / "src" / "buildsage" / relative / "__init__.py").is_file(), relative
        if relative != "contracts/testing":  # the fakes are tested in tests/contracts
            assert (ROOT / "tests" / relative / "__init__.py").is_file(), f"tests/{relative}"


# --------------------------------------------------------------------------- pytest and hypothesis
def test_pytest_markers_are_registered() -> None:
    markers = PYPROJECT["tool"]["pytest"]["ini_options"]["markers"]
    registered = {m.split(":")[0] for m in markers}
    assert {"ollama", "eval", "slow"} <= registered
    assert "--strict-markers" in PYPROJECT["tool"]["pytest"]["ini_options"]["addopts"]


def test_hypothesis_profile_runs_at_least_100_examples() -> None:
    assert settings().max_examples >= 100
    for name in ("default", "ci"):
        assert settings.get_profile(name).max_examples >= 100


def test_mypy_is_strict_for_contracts_and_common() -> None:
    overrides = PYPROJECT["tool"]["mypy"]["overrides"]
    strict = [o for o in overrides if o.get("strict")]
    modules = {m for o in strict for m in o["module"]}
    assert {"buildsage.contracts.*", "buildsage.common.*"} <= modules


# ---- ignore rules and secrets
def test_gitignore_covers_environments_secrets_and_local_data() -> None:
    lines = {
        line.strip()
        for line in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }
    assert {".venv/", "venv/", ".env", "data/"} <= lines
    assert "!.env.example" in lines
    assert "uv.lock" not in lines


def test_env_example_has_placeholders_only() -> None:
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert re.search(r"^GITHUB_TOKEN=\s*$", text, flags=re.MULTILINE)
    assert not re.search(r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_|AKIA[A-Z0-9]{16}", text)


def test_no_secret_like_strings_in_tracked_text_files() -> None:
    pattern = re.compile(
        r"gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,}|AKIA[A-Z0-9]{16}"
    )
    allowed = {"test_redaction.py", "test_errors.py", "test_settings.py", "test_logging.py"}
    for base in ("src", "tests", ".github"):
        for path in (ROOT / base).rglob("*"):
            if (
                path.is_file()
                and path.suffix in {".py", ".md", ".yml", ""}
                and path.name not in allowed
            ):
                assert not pattern.search(path.read_text(encoding="utf-8")), path


# --------------------------------------------------------------------------- CI workflow
@pytest.fixture(scope="module")
def workflow() -> str:
    return (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")


def test_ci_runs_on_pull_requests(workflow: str) -> None:
    assert re.search(r"^on:\s*\n\s+pull_request:", workflow, flags=re.MULTILINE)


def test_ci_runs_lint_type_check_and_tests_without_ollama_or_eval(workflow: str) -> None:
    assert "uv sync --locked" in workflow
    assert "uv run ruff check ." in workflow
    assert "uv run ruff format --check ." in workflow
    assert "uv run mypy" in workflow
    assert 'uv run pytest -m "not ollama and not eval"' in workflow


def test_ci_needs_no_secrets_services_or_paid_tools(workflow: str) -> None:
    lowered = workflow.lower()
    assert "secrets." not in lowered
    assert "services:" not in lowered
    assert "ollama pull" not in lowered
    assert "permissions:\n  contents: read" in workflow


def test_ci_does_not_deselect_the_contract_or_boundary_tests(workflow: str) -> None:
    assert "--ignore" not in workflow
    assert "--deselect" not in workflow
    assert "-k " not in workflow


def test_only_ollama_and_eval_tests_are_excluded_from_ci() -> None:
    """Every ``ollama`` or ``eval`` marked test is optional. The boundary test is never marked."""
    boundary = (ROOT / "tests" / "contracts" / "test_import_boundaries.py").read_text(
        encoding="utf-8"
    )
    for marker in ("ollama", "eval", "slow"):
        assert "pytest.mark." + marker not in boundary


# --------------------------------------------------------------------------- collaboration files
def test_codeowners_covers_every_ownership_area() -> None:
    text = (ROOT / ".github" / "CODEOWNERS").read_text(encoding="utf-8")
    for path in (
        "/src/buildsage/pipeline/",
        "/src/buildsage/code_rag/",
        "/src/buildsage/knowledge_rag/",
        "/src/buildsage/agents/fix_recommendation/",
        "/src/buildsage/contracts/",
        "/tests/contracts/",
    ):
        assert path in text
    shared = next(
        line for line in text.splitlines() if line.startswith("/src/buildsage/contracts/")
    )
    assert "DEV_A" in shared
    assert "DEV_B" in shared
    code_rag = next(
        line for line in text.splitlines() if line.startswith("/src/buildsage/code_rag/")
    )
    assert "DEV_B" not in code_rag


def test_contributing_documents_the_agreed_process() -> None:
    text = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    for needle in (
        "Developer A",
        "Developer B",
        "feature/dev-a-pipeline-intelligence",
        "feature/dev-b-knowledge-rag",
        "No direct commits",
        "develop",
        "Contract-change process",
        "SCHEMA_VERSION",
        "Review requirements",
        "Testing expectations",
        "Shared files",
    ):
        assert needle.lower() in text.lower(), needle


def test_pull_request_template_has_the_agreed_checklist() -> None:
    text = (ROOT / ".github" / "pull_request_template.md").read_text(encoding="utf-8").lower()
    for needle in (
        "tests added",
        "contracts unchanged",
        "no secrets",
        "no new dependency",
        "ownership",
    ):
        assert needle in text
