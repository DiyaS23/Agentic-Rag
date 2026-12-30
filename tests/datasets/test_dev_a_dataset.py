"""Structure checks for the Developer A synthetic dataset (task 5.5).

Covers the GitHub fixtures, the failure scenarios, the code retrieval queries and a secret scan of
everything under ``datasets/dev_a``. Nothing here builds or runs the Java application.
"""

from __future__ import annotations

import json
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from buildsage.common.redaction import Redactor
from buildsage.contracts.enums import ClassificationOutcome, FailureCategory
from buildsage.contracts.pipeline import FailedJob, WorkflowJob, WorkflowRun

ROOT = Path(__file__).resolve().parents[2] / "datasets" / "dev_a"
APP = ROOT / "java_app"
SCENARIOS = ROOT / "scenarios"
GITHUB = ROOT / "github"
QUERIES = ROOT / "retrieval" / "queries.jsonl"

MULTI_JOB_SCENARIO = "multiple_failed_jobs_test_and_docker"
SILENT_SCENARIO = "insufficient_evidence_silent_failure"
STRONG_INDICATORS = ("Exception", "ERROR]", "BUILD FAILURE", "error:", "FAILED")
QUERY_KINDS = {"relevant", "irrelevant", "insufficient_evidence", "duplicate_symbol"}
# Built from parts so this file does not itself contain a token-shaped literal.
FAKE_TOKENS = ("ghp_" + "FAKE" * 9, "AKIA" + "FAKE" * 4)

SCENARIO_IDS = sorted(p.name for p in SCENARIOS.iterdir() if p.is_dir())


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _scenario(sid: str) -> dict[str, Any]:
    return _json(SCENARIOS / sid / "scenario.json")


def _jobs(sid: str) -> list[WorkflowJob]:
    return [WorkflowJob.model_validate(j) for j in _json(GITHUB / sid / "jobs.json")]


def _failed_logs(sid: str) -> str:
    return "\n".join(
        (GITHUB / sid / "logs" / f"{job.job_id}.txt").read_text(encoding="utf-8")
        for job in _jobs(sid)
        if job.is_failure
    )


def _queries() -> list[dict[str, Any]]:
    return [json.loads(x) for x in QUERIES.read_text(encoding="utf-8").splitlines() if x.strip()]


# ---------------------------------------------------------------------------------------------
# Minimal unified-diff applier (pure Python, dataset files only)
# ---------------------------------------------------------------------------------------------

_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _strip(path: str) -> str:
    return path.split("\t")[0].removeprefix("a/").removeprefix("b/")


def apply_unified_diff(root: Path, diff: str) -> None:
    """Apply a ``-p1`` unified diff under ``root``. Raises ``ValueError`` on any mismatch."""
    lines = diff.splitlines()
    i = 0
    while i < len(lines):
        if not lines[i].startswith("--- "):
            i += 1
            continue
        target = root / _strip(lines[i + 1].removeprefix("+++ "))
        i += 2
        old = target.read_text(encoding="utf-8").splitlines() if target.exists() else []
        out: list[str] = []
        pos = 0  # next unread index in ``old``
        while i < len(lines) and (m := _HUNK.match(lines[i])):
            old_len = int(m.group(2) or 1)
            new_len = int(m.group(4) or 1)
            start = int(m.group(1)) + (0 if old_len else 1)  # "-0,0" means an empty file
            out.extend(old[pos : start - 1])
            pos = start - 1
            i += 1
            while old_len > 0 or new_len > 0:
                tag, text = lines[i][:1], lines[i][1:]
                i += 1
                if tag in {" ", "-"}:
                    if pos >= len(old) or old[pos] != text:
                        msg = f"hunk does not match {target} at line {pos + 1}: {text!r}"
                        raise ValueError(msg)
                    pos += 1
                    old_len -= 1
                if tag in {" ", "+"}:
                    out.append(text)
                    new_len -= 1
            while i < len(lines) and lines[i].startswith("\\"):
                i += 1  # "\ No newline at end of file"
        out.extend(old[pos:])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(out) + "\n", encoding="utf-8")


def _patched_app(sid: str | None, tmp_path: Path) -> Path:
    dest = tmp_path / (sid or "base")
    shutil.copytree(APP, dest)
    if sid:
        apply_unified_diff(dest, (SCENARIOS / sid / "patch.diff").read_text(encoding="utf-8"))
    return dest


def _symbol_token(symbol: str) -> str | None:
    """Simple name to look for in the range, or ``None`` for a config-file pseudo-symbol."""
    if "(" in symbol:  # e.g. "CustomerService (import StringUtils)"
        symbol = symbol[symbol.index("(") + 1 :].rstrip(")").split()[-1]
    return symbol.split(".")[-1]


def _check_location(app: Path, loc: dict[str, Any]) -> None:
    file = app / loc["path"]
    assert file.is_file(), f"missing file {loc['path']}"
    lines = file.read_text(encoding="utf-8").splitlines()
    start, end = loc["start_line"], loc["end_line"]
    assert 1 <= start <= end <= len(lines), f"{loc['path']}:{start}-{end} outside 1-{len(lines)}"
    if file.suffix == ".java":
        token = _symbol_token(loc["symbol"])
        assert token
        assert token in "\n".join(lines[start - 1 : end]), (
            f"{token!r} not in {loc['path']}:{start}-{end}"
        )


# ---------------------------------------------------------------------------------------------
# The diff applier itself
# ---------------------------------------------------------------------------------------------


def test_diff_applier_changes_and_rejects(tmp_path: Path) -> None:
    (tmp_path / "f.txt").write_text("a\nb\nc\n", encoding="utf-8")
    diff = "--- a/f.txt\n+++ b/f.txt\n@@ -1,3 +1,3 @@\n a\n-b\n+B\n c\n"
    apply_unified_diff(tmp_path, diff)
    assert (tmp_path / "f.txt").read_text(encoding="utf-8") == "a\nB\nc\n"
    with pytest.raises(ValueError, match="does not match"):
        apply_unified_diff(tmp_path, diff)  # the "b" line is gone


def test_diff_applier_creates_new_file(tmp_path: Path) -> None:
    apply_unified_diff(tmp_path, "--- a/n/x.txt\n+++ b/n/x.txt\n@@ -0,0 +1,2 @@\n+one\n+two\n")
    assert (tmp_path / "n" / "x.txt").read_text(encoding="utf-8") == "one\ntwo\n"


# ---------------------------------------------------------------------------------------------
# GitHub fixtures
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("sid", SCENARIO_IDS)
def test_github_fixture_loads_into_contracts(sid: str) -> None:
    run = WorkflowRun.model_validate(_json(GITHUB / sid / "run.json"))
    jobs = _jobs(sid)
    assert jobs
    assert {job.run_id for job in jobs} == {run.run_id}
    failed = [job for job in jobs if job.is_failure]
    assert failed, "every scenario has at least one failed job"
    for job in failed:
        assert FailedJob.from_workflow_job(job).job_id == job.job_id
        log = GITHUB / sid / "logs" / f"{job.job_id}.txt"
        assert log.is_file()
        assert log.read_text(encoding="utf-8").strip()


def test_run_and_job_ids_are_unique() -> None:
    run_ids = [
        WorkflowRun.model_validate(_json(GITHUB / s / "run.json")).run_id for s in SCENARIO_IDS
    ]
    job_ids = [job.job_id for s in SCENARIO_IDS for job in _jobs(s)]
    assert len(set(run_ids)) == len(run_ids)
    assert len(set(job_ids)) == len(job_ids)


def test_every_github_fixture_has_a_scenario() -> None:
    folders = {p.name for p in GITHUB.iterdir() if p.is_dir() and not p.name.startswith("_")}
    assert folders == set(SCENARIO_IDS)


# ---------------------------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("sid", SCENARIO_IDS)
def test_scenario_metadata(sid: str) -> None:
    sc = _scenario(sid)
    assert sc["scenario_id"] == sid
    assert (SCENARIOS / sid / "patch.diff").is_file()
    outcome = ClassificationOutcome(sc["expected_outcome"])
    candidates = [FailureCategory(c) for c in sc["candidate_categories"]]
    category = sc["expected_category"]
    if category is not None:
        FailureCategory(category)
    if sid == MULTI_JOB_SCENARIO:
        assert outcome is ClassificationOutcome.CLASSIFIED
        assert category is None
        per_job = {name: FailureCategory(c) for name, c in sc["per_job_categories"].items()}
        assert set(per_job) == set(sc["failed_jobs"])
    elif outcome is ClassificationOutcome.CLASSIFIED:
        assert category is not None
    if outcome is ClassificationOutcome.AMBIGUOUS:
        assert len(set(candidates)) >= 2

    failed_names = sorted(job.name for job in _jobs(sid) if job.is_failure)
    assert sorted(sc["failed_jobs"]) == failed_names

    logs = _failed_logs(sid)
    for indicator in sc["log_indicators"]:
        assert indicator in logs, f"indicator not in log: {indicator!r}"


def test_insufficient_evidence_log_has_no_strong_indicators() -> None:
    logs = _failed_logs(SILENT_SCENARIO)
    assert "Process completed with exit code" in logs
    for word in STRONG_INDICATORS:
        assert word not in logs


def test_scenarios_cover_every_category_twice() -> None:
    counts = Counter(
        _scenario(s)["expected_category"] for s in SCENARIO_IDS if _scenario(s)["expected_category"]
    )
    for category in FailureCategory:
        assert counts[category.value] >= 2


@pytest.mark.parametrize("sid", SCENARIO_IDS)
def test_scenario_expected_locations_exist(sid: str, tmp_path: Path) -> None:
    app = _patched_app(sid, tmp_path)
    for loc in _scenario(sid)["expected_locations"]:
        _check_location(app, loc)


# ---------------------------------------------------------------------------------------------
# Retrieval queries
# ---------------------------------------------------------------------------------------------


def test_retrieval_queries_are_well_formed() -> None:
    queries = _queries()
    ids = [q["query_id"] for q in queries]
    assert len(set(ids)) == len(ids)
    for q in queries:
        assert q["kind"] in QUERY_KINDS, q["query_id"]
        if q["category"] is not None:
            FailureCategory(q["category"])
        if q["scenario_id"] is not None:
            assert q["scenario_id"] in SCENARIO_IDS
        none_expected = q["kind"] in {"irrelevant", "insufficient_evidence"}
        assert (q["expected"] == "none") is none_expected, q["query_id"]
        if not none_expected:
            assert isinstance(q["expected"], list)
            assert q["expected"], q["query_id"]


def test_retrieval_query_counts() -> None:
    queries = _queries()
    relevant = Counter(q["category"] for q in queries if q["kind"] == "relevant")
    for category in FailureCategory:
        assert relevant[category.value] >= 3, category
    assert sum(q["kind"] == "irrelevant" for q in queries) >= 10


def test_retrieval_expected_locations_exist(tmp_path: Path) -> None:
    apps: dict[str | None, Path] = {}
    for q in _queries():
        if q["expected"] == "none":
            continue
        sid = q["scenario_id"]
        if sid not in apps:
            apps[sid] = _patched_app(sid, tmp_path)
        for loc in q["expected"]:
            try:
                _check_location(apps[sid], loc)
            except AssertionError as exc:
                msg = f"{q['query_id']}: {exc}"
                raise AssertionError(msg) from exc


# ---------------------------------------------------------------------------------------------
# Secret scan
# ---------------------------------------------------------------------------------------------


def _dataset_texts() -> list[tuple[Path, str]]:
    return [
        (p, p.read_text(encoding="utf-8", errors="replace"))
        for p in sorted(ROOT.rglob("*"))
        if p.is_file()
    ]


def test_no_real_secrets_in_dataset() -> None:
    redactor = Redactor()
    offenders: list[str] = []
    for path, text in _dataset_texts():
        for number, line in enumerate(text.splitlines(), start=1):
            if redactor.redact(line).count and "FAKE" not in line:
                offenders.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()[:100]}")
    assert not offenders, "token-like values without a FAKE marker:\n" + "\n".join(offenders)


def test_fake_tokens_present_for_redaction_tests() -> None:
    logs = [t for p, t in _dataset_texts() if p.suffix == ".txt" and "logs" in p.parts]
    for token in FAKE_TOKENS:
        assert any(token in text for text in logs)
        assert Redactor().redact(token).count == 1
