"""Helpers that load ``datasets/dev_a/github/<scenario>/`` into a ``FakeGitHubClient``."""

from __future__ import annotations

import json
from pathlib import Path

from buildsage.contracts.pipeline import WorkflowJob, WorkflowRun
from buildsage.contracts.testing.fake_github import FakeGitHubClient

GITHUB_FIXTURES = Path(__file__).resolve().parents[3] / "datasets" / "dev_a" / "github"


def scenario_names() -> list[str]:
    """Return the scenario folder names in alphabetical order."""
    return sorted(p.name for p in GITHUB_FIXTURES.iterdir() if (p / "run.json").is_file())


def load_run(scenario: str) -> WorkflowRun:
    """Load the ``run.json`` of one scenario."""
    text = (GITHUB_FIXTURES / scenario / "run.json").read_text()
    return WorkflowRun.model_validate(json.loads(text))


def load_jobs(scenario: str) -> list[WorkflowJob]:
    """Load the ``jobs.json`` of one scenario."""
    text = (GITHUB_FIXTURES / scenario / "jobs.json").read_text()
    return [WorkflowJob.model_validate(j) for j in json.loads(text)]


def load_client(scenario: str) -> FakeGitHubClient:
    """Return a fake client serving one scenario's run, jobs and logs."""
    run = load_run(scenario)
    logs_dir = GITHUB_FIXTURES / scenario / "logs"
    logs = {int(p.stem): p.read_bytes() for p in logs_dir.glob("*.txt")}
    return FakeGitHubClient(runs=[run], jobs={run.run_id: load_jobs(scenario)}, logs=logs)


def error_manifest() -> dict[str, dict[str, object]]:
    """Return the entries of ``_errors/manifest.json`` by ID."""
    data = json.loads((GITHUB_FIXTURES / "_errors" / "manifest.json").read_text())
    return {e["id"]: e for e in data["entries"]}


def oversized_log_bytes(count: int | None = None) -> bytes:
    """Build the oversized log from the manifest recipe (``count`` overrides the line count)."""
    from datetime import datetime, timedelta

    recipe = error_manifest()["oversized_log"]["body_recipe"]  # type: ignore[index]
    start = datetime.fromisoformat(recipe["start_timestamp"][:19])  # type: ignore[index]
    lines: list[str] = list(recipe["head_lines"])  # type: ignore[index]
    total = recipe["count"] if count is None else count  # type: ignore[index]
    template: str = recipe["repeat_line"]  # type: ignore[index]
    for n in range(1, total + 1):
        stamp = (start + timedelta(milliseconds=n - 1)).strftime("%Y-%m-%dT%H:%M:%S.%f")
        lines.append(f"{stamp[:-3]}0000Z {template.replace('{n}', str(n))}")
    lines.extend(recipe["tail_lines"])  # type: ignore[index]
    return "\n".join(lines).encode()
