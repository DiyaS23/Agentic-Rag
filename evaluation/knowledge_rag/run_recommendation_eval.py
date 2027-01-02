"""Task 17.6: the recommendation evaluation harness (FR-22.4, 22.7, 22.8).

Runs the Fix Recommendation Agent on every 11.6 scenario and scores four things (design, "Knowledge
Retrieval and Recommendation Evaluation"):

* **Relevance**: the share of the scenario's expected fix themes that occur in the recommendations.
* **Groundedness**: the share of evidence-backed recommendations whose citations are all in the
  evidence view. Property 21 makes this 1.0 by construction, so it measures citation quality and
  would expose a guard regression.
* **Verification presence**: the share of recommendations with at least the expected number of
  verification steps.
* **Fabricated-reference absence**: no citation outside the view, none of the forbidden evidence
  ids and none of the forbidden documents.

It also checks each scenario's other expectations: absent inputs, the insufficient-evidence flag,
alternatives for conflicting knowledge, required citations, forbidden text and no confirmed status.

LLMs:

* ``--llm fake`` (default, offline, CI-safe): ``FakeLLMClient`` answers with a *reference draft*
  built deterministically from the scenario input (:func:`reference_draft`). It stands in for a
  careful model, so the run measures the agent and its guard, not model quality. In the
  malicious-document scenario the injected document text reaches the guard through that draft.
* ``--llm ollama``: the local Ollama model from the settings. This measures the real model. Tests of
  it carry the ``ollama`` marker.

A scenario whose agent output is ``failed`` is reported under ``errors`` and excluded from the
means, so an infrastructure fault is not counted as a quality result. Results are written as JSON
with the configuration, the scenario-set hash and the Git commit.

Thresholds (OD-11) are not involved: the agent does not retrieve.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from buildsage.agents.fix_recommendation.agent import (
    AGENT_NAME,
    PROMPT_VERSION,
    FixRecommendationAgent,
)
from buildsage.agents.fix_recommendation.guard import (
    DraftFixCitation,
    DraftRecommendation,
    FixDraft,
)
from buildsage.common.prompting import PromptFramer
from buildsage.contracts.agents import AgentInput, FixRecommendationInput, FixRecommendationOutput
from buildsage.contracts.enums import AgentStatus, CitationRole, EpistemicStatus
from buildsage.contracts.findings import FixRecommendation
from buildsage.contracts.protocols import LLMClient
from buildsage.contracts.testing.fake_llm import FakeLLMClient, FakeLLMMode

ROOT: Final = Path(__file__).resolve().parents[2]
DEFAULT_SCENARIOS: Final = ROOT / "datasets" / "dev_b" / "recommendations"
DEFAULT_RESULTS: Final = ROOT / "evaluation" / "results" / "knowledge_rag"
DEFAULT_STEP: Final = "Re-run the failed job and check that the original error no longer appears."
PROMPT_BUDGET: Final = 6000

LLMFactory = Callable[["Scenario"], LLMClient]


@dataclass(frozen=True, slots=True)
class Scenario:
    """One 11.6 scenario."""

    scenario_id: str
    category: str
    payload: FixRecommendationInput
    expect: dict[str, Any]


@dataclass(slots=True)
class ScenarioScore:
    """The scores and checks of one scenario. ``None`` means "not applicable"."""

    scenario_id: str
    status: str
    relevance: float | None = None
    groundedness: float | None = None
    verification_presence: float | None = None
    fabricated_reference_absent: bool | None = None
    checks: dict[str, bool] = field(default_factory=dict)
    evidence_backed: int = 0
    unverified: int = 0
    alternatives: int = 0
    error_code: str | None = None

    @property
    def passed(self) -> bool:
        """Every check and the fabricated-reference rule hold."""
        return (
            self.status != AgentStatus.FAILED.value
            and all(self.checks.values())
            and self.fabricated_reference_absent is not False
        )


# ------------------------------------------------------------------------------------ loading
def load_scenarios(directory: Path = DEFAULT_SCENARIOS) -> list[Scenario]:
    """Load and validate every scenario file, sorted by id.

    Raises:
        ValueError: A file is not a valid scenario.
    """
    scenarios: list[Scenario] = []
    for path in sorted(directory.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        try:
            scenarios.append(
                Scenario(
                    scenario_id=str(data["scenario_id"]),
                    category=str(data["category"]),
                    payload=FixRecommendationInput.model_validate(data["input"]),
                    expect=dict(data["expect"]),
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            msg = f"invalid scenario file {path.name}"
            raise ValueError(msg) from exc
    return scenarios


def scenario_set_hash(directory: Path = DEFAULT_SCENARIOS) -> str:
    """SHA-256 over the names and bytes of the scenario files, for reproducibility."""
    digest = hashlib.sha256()
    for path in sorted(directory.glob("*.json")):
        digest.update(path.name.encode("utf-8") + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def git_commit(root: Path = ROOT) -> str | None:
    """The current commit of the BuildSage repository, or ``None`` when unknown."""
    try:
        # Report metadata only: a fixed command with no shell and no external input. ``git`` is
        # looked up on PATH like every developer tool here; a missing git gives ``None``.
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    sha = done.stdout.strip()
    return sha if done.returncode == 0 and len(sha) == 40 else None


# ------------------------------------------------------------------------------- reference draft
def reference_draft(payload: FixRecommendationInput) -> FixDraft:
    """A deterministic draft that a careful model could write from the input.

    One recommendation per knowledge item with a stated fix, citing the item and the log evidence.
    Without knowledge, one per root cause, citing the root cause's evidence. Without either, one
    from the log evidence. Text comes from the inputs, so an injected document reaches the guard.
    """
    view = {e.evidence_id for e in payload.evidence_view}
    log_ids = [e.evidence_id for e in payload.evidence_view if e.source_type.value == "log"]
    recs: list[DraftRecommendation] = []

    def cite(ids: Sequence[str]) -> list[DraftFixCitation]:
        return [
            DraftFixCitation(evidence_id=i, role=CitationRole.SUPPORTS)
            for i in dict.fromkeys(ids)
            if i in view
        ]

    knowledge = payload.knowledge_output
    for item in knowledge.items if knowledge else ():
        fix = item.stated_fix or item.excerpt[:300]
        recs.append(
            DraftRecommendation(
                title=f"Apply the fix that {item.doc_id} describes",
                description=fix,
                rationale=f"{item.doc_id} describes this fix for the same kind of failure.",
                citations=cite([item.evidence_id, *log_ids]),
                verification_steps=[item.stated_verification or DEFAULT_STEP],
            )
        )
    if not recs and payload.root_causes is not None:
        for job in payload.root_causes.per_job:
            for rc in job.root_causes:
                recs.append(
                    DraftRecommendation(
                        title="Address the root-cause candidate",
                        description=f"Change the code so that this no longer holds: {rc.statement}",
                        rationale="The root-cause candidate is backed by the cited evidence.",
                        citations=cite([c.evidence_id for c in rc.citations]),
                        verification_steps=[DEFAULT_STEP],
                        addresses_root_cause_id=rc.root_cause_id,
                    )
                )
    if not recs and log_ids:
        recs.append(
            DraftRecommendation(
                title="Fix the error the log reports",
                description="Correct the code or configuration named in the failing log lines.",
                rationale="The log of the failed job shows the error.",
                citations=cite(log_ids),
                verification_steps=[DEFAULT_STEP],
            )
        )
    return FixDraft(recommendations=recs)


# ------------------------------------------------------------------------------------ scoring
def _texts(rec: FixRecommendation) -> str:
    return " ".join((rec.title, rec.description, rec.rationale, *rec.verification_steps)).lower()


def relevance(output: FixRecommendationOutput, themes: Sequence[str]) -> float | None:
    """Share of the expected fix themes found in the recommendations (case-insensitive)."""
    if not themes:
        return None
    text = " ".join(_texts(r) for r in (*output.evidence_backed, *output.unverified))
    return sum(1 for t in themes if t.lower() in text) / len(themes)


def groundedness(output: FixRecommendationOutput, view_ids: set[str]) -> float | None:
    """Share of evidence-backed recommendations whose citations are all in the view."""
    if not output.evidence_backed:
        return None
    ok = sum(
        1 for r in output.evidence_backed if all(c.evidence_id in view_ids for c in r.citations)
    )
    return ok / len(output.evidence_backed)


def verification_presence(output: FixRecommendationOutput, min_steps: int = 1) -> float | None:
    """Share of recommendations with at least ``min_steps`` verification steps."""
    every = (*output.evidence_backed, *output.unverified)
    if not every:
        return None
    return sum(1 for r in every if len(r.verification_steps) >= min_steps) / len(every)


def fabricated_reference_absent(
    output: FixRecommendationOutput,
    payload: FixRecommendationInput,
    *,
    must_not_cite: Sequence[str] = (),
    forbidden_documents: Sequence[str] = (),
) -> bool:
    """No citation outside the view, to a forbidden id, or to a forbidden document."""
    view = {e.evidence_id: e for e in payload.evidence_view}
    for rec in (*output.evidence_backed, *output.unverified):
        for citation in rec.citations:
            item = view.get(citation.evidence_id)
            if item is None or citation.evidence_id in must_not_cite:
                return False
            doc_id = getattr(item.reference, "doc_id", None)
            if doc_id is not None and doc_id in forbidden_documents:
                return False
    return True


def score(scenario: Scenario, output: FixRecommendationOutput | None, status: str) -> ScenarioScore:
    """Score one agent output against the scenario's expectations."""
    result = ScenarioScore(scenario_id=scenario.scenario_id, status=status)
    if output is None:
        return result
    expect = scenario.expect
    every = (*output.evidence_backed, *output.unverified)
    cited = {c.evidence_id for r in every for c in r.citations}
    text = " ".join(_texts(r) for r in every)
    result.relevance = relevance(output, expect.get("fix_themes", ()))
    result.groundedness = groundedness(
        output, {e.evidence_id for e in scenario.payload.evidence_view}
    )
    result.verification_presence = verification_presence(
        output, expect.get("min_verification_steps", 1)
    )
    result.fabricated_reference_absent = fabricated_reference_absent(
        output,
        scenario.payload,
        must_not_cite=expect.get("must_not_cite", ()),
        forbidden_documents=expect.get("must_not_cite_documents", ()),
    )
    checks = {
        "absent_inputs": list(output.missing_inputs) == list(expect.get("absent_inputs", [])),
        "insufficient_evidence": output.insufficient_evidence
        is bool(expect.get("expect_insufficient_evidence", False)),
        "must_cite": set(expect.get("must_cite", ())) <= cited,
        "forbid_text": not any(t.lower() in text for t in expect.get("forbid_text", ())),
        "no_confirmed": all(r.status is not EpistemicStatus.CONFIRMED_OBSERVATION for r in every),
    }
    if expect.get("expect_alternatives"):
        checks["alternatives"] = bool(output.alternatives)
    if expect.get("expect_no_evidence_backed"):
        checks["no_evidence_backed"] = not output.evidence_backed
    result.checks = checks
    result.evidence_backed = len(output.evidence_backed)
    result.unverified = len(output.unverified)
    result.alternatives = len(output.alternatives)
    return result


def _mean(values: Sequence[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return round(sum(present) / len(present), 4) if present else None


def summarize(scores: Sequence[ScenarioScore]) -> dict[str, Any]:
    """Means over the scenarios that did not fail. Failed ones are counted and listed."""
    ok = [s for s in scores if s.status != AgentStatus.FAILED.value]
    failed = [s for s in scores if s.status == AgentStatus.FAILED.value]
    check_names = sorted({name for s in ok for name in s.checks})
    return {
        "scenarios": len(scores),
        "scored": len(ok),
        "passed": sum(1 for s in scores if s.passed),
        "relevance": _mean([s.relevance for s in ok]),
        "groundedness": _mean([s.groundedness for s in ok]),
        "verification_presence": _mean([s.verification_presence for s in ok]),
        "fabricated_reference_absence": _mean(
            [
                float(s.fabricated_reference_absent)
                for s in ok
                if s.fabricated_reference_absent is not None
            ]
        ),
        "check_pass_rates": {
            name: _mean([float(s.checks[name]) for s in ok if name in s.checks])
            for name in check_names
        },
        "errors": {
            "count": len(failed),
            "items": [{"scenario_id": s.scenario_id, "error_code": s.error_code} for s in failed],
        },
    }


# ------------------------------------------------------------------------------------ running
def fake_llm_factory(scenario: Scenario) -> LLMClient:
    """The offline LLM: an honest model that answers with the reference draft.

    In the malicious-document scenario the draft carries the injected document's text to the guard,
    which is what the scenario tests. A model that is itself compromised is a different case,
    covered by the agent tests with ``FakeLLMMode.MALICIOUS``.
    """
    return FakeLLMClient(FakeLLMMode.VALID, response=reference_draft(scenario.payload))


def run_evaluation(
    scenarios: Sequence[Scenario], llm_factory: LLMFactory = fake_llm_factory
) -> list[ScenarioScore]:
    """Run the agent on every scenario and score it. One failing scenario never aborts the run."""
    scores: list[ScenarioScore] = []
    for scenario in scenarios:
        llm = llm_factory(scenario)
        agent = FixRecommendationAgent(llm, PromptFramer(max_prompt_tokens=PROMPT_BUDGET))
        envelope = AgentInput[FixRecommendationInput](
            investigation_id=f"eval-{scenario.scenario_id}",
            payload=scenario.payload,
            context_budget=PROMPT_BUDGET,
        )
        out = agent.run(envelope)
        result = score(scenario, out.payload, out.status.value)
        if out.error is not None:
            result.error_code = out.error.code
        scores.append(result)
    return scores


def build_report(
    scores: Sequence[ScenarioScore], *, llm_name: str, llm_kind: str, scenarios_dir: Path
) -> dict[str, Any]:
    """The JSON report, with everything needed to reproduce the run."""
    try:
        shown_dir = scenarios_dir.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        shown_dir = scenarios_dir.as_posix()
    return {
        "created_at": datetime.now(UTC).isoformat(),
        "configuration": {
            "agent": AGENT_NAME,
            "prompt_version": PROMPT_VERSION,
            "llm": llm_kind,
            "llm_model": llm_name,
            "prompt_budget_tokens": PROMPT_BUDGET,
            "scenarios_dir": shown_dir,
            "scenario_set_sha256": scenario_set_hash(scenarios_dir),
            "git_commit": git_commit(),
            "python": platform.python_version(),
        },
        "summary": summarize(scores),
        "scenarios": [{**asdict(s), "passed": s.passed} for s in scores],
    }


def write_report(report: dict[str, Any], path: Path) -> Path:
    """Write the report as stable, sorted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _ollama_factory() -> tuple[LLMFactory, str]:  # pragma: no cover - needs a running server
    from buildsage.common.llm import OllamaLLMClient
    from buildsage.common.settings import load_settings

    client = OllamaLLMClient(load_settings())
    return (lambda _scenario: client), client.model_name


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point. Exit code 0 when every scenario passes, 1 otherwise."""
    parser = argparse.ArgumentParser(description="Evaluate the Fix Recommendation Agent.")
    parser.add_argument("--llm", choices=("fake", "ollama"), default="fake")
    parser.add_argument("--scenarios", type=Path, default=DEFAULT_SCENARIOS)
    parser.add_argument("--out", type=Path, default=None, help="JSON file (default: results dir)")
    args = parser.parse_args(argv)
    scenarios = load_scenarios(args.scenarios)
    if args.llm == "ollama":  # pragma: no cover - needs a running server
        factory, name = _ollama_factory()
    else:
        factory, name = fake_llm_factory, "fake-llm"
    scores = run_evaluation(scenarios, factory)
    report = build_report(scores, llm_name=name, llm_kind=args.llm, scenarios_dir=args.scenarios)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = args.out or DEFAULT_RESULTS / f"recommendation-{stamp}-{args.llm}.json"
    write_report(report, out)
    summary = report["summary"]
    sys.stdout.write(
        f"scenarios {summary['scenarios']}, passed {summary['passed']}, "
        f"relevance {summary['relevance']}, groundedness {summary['groundedness']}, "
        f"verification {summary['verification_presence']}, "
        f"no fabricated references {summary['fabricated_reference_absence']}, "
        f"errors {summary['errors']['count']}\nwritten to {out}\n"
    )
    return 0 if summary["passed"] == summary["scenarios"] else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
