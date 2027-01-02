"""Pure routing functions of the investigation graph (design: "Workflow Graph", "Routing").

Every function takes the graph state and returns the name (or names) of the next node(s). They have
no side effects and do not import LangGraph, so they are unit-testable with plain dicts.

Routing is decided at the run level. A run may hold jobs of mixed kinds (some supported, some not).
Per OD-10 each node iterates over the jobs itself, so the router only answers "does any job need
this step?". A node skips the jobs that do not need it.

Interpretation notes (design references in brackets):

* A job is *analyzable* when its processed log has status ``ok`` and at least one segment
  ("all jobs without logs or segments", routing diagram).
* A job without a classification entry counts as ``unclassified``. This happens when
  ``classify_failures`` failed, and it follows the "unsupported or unclassified" path (OD-18).
* "Invalid request" after ``validate_request`` means the node recorded an error or set the status
  to ``failed``. A wrapped node that raises leaves no other trace, so the error list is the signal.
* "Not failed" after ``fetch_run`` means the run conclusion is not ``failure`` (FR-02.6).
* When ``collect_jobs_and_logs`` fails after the run is loaded, the design's failure table says it
  "continues with no jobs" and yields a partial report. This takes precedence over the diagram edge
  to ``finalize_error``: the router sends a run without jobs to synthesis.
"""

from __future__ import annotations

from typing import Final

from buildsage.contracts.enums import ClassificationOutcome, InvestigationStatus
from buildsage.orchestration.state import InvestigationState

__all__ = [
    "ANALYZE_LOGS",
    "CLASSIFY_FAILURES",
    "COLLECT_JOBS_AND_LOGS",
    "FETCH_RUN",
    "FINALIZE_ERROR",
    "GENERATE_REPORT",
    "INVESTIGATE_CODE",
    "JOIN_EVIDENCE",
    "PERSIST_INVESTIGATION",
    "PREPROCESS_LOGS",
    "RECOMMEND_FIXES",
    "RETRIEVE_KNOWLEDGE",
    "SYNTHESIZE_ROOT_CAUSES",
    "VALIDATE_EVIDENCE",
    "VALIDATE_REQUEST",
    "analyzable_jobs",
    "route_after_classification",
    "route_after_collect",
    "route_after_fetch_run",
    "route_after_validate_request",
    "route_to_evidence_branches",
    "route_to_fix",
    "supported_jobs",
]

VALIDATE_REQUEST: Final = "validate_request"
FETCH_RUN: Final = "fetch_run"
COLLECT_JOBS_AND_LOGS: Final = "collect_jobs_and_logs"
PREPROCESS_LOGS: Final = "preprocess_logs"
CLASSIFY_FAILURES: Final = "classify_failures"
ANALYZE_LOGS: Final = "analyze_logs"
INVESTIGATE_CODE: Final = "investigate_code"
RETRIEVE_KNOWLEDGE: Final = "retrieve_knowledge"
JOIN_EVIDENCE: Final = "join_evidence"
SYNTHESIZE_ROOT_CAUSES: Final = "synthesize_root_causes"
RECOMMEND_FIXES: Final = "recommend_fixes"
VALIDATE_EVIDENCE: Final = "validate_evidence"
GENERATE_REPORT: Final = "generate_report"
PERSIST_INVESTIGATION: Final = "persist_investigation"
FINALIZE_ERROR: Final = "finalize_error"

_SUPPORTED_OUTCOMES: Final[frozenset[ClassificationOutcome]] = frozenset(
    {ClassificationOutcome.CLASSIFIED, ClassificationOutcome.AMBIGUOUS}
)


def analyzable_jobs(state: InvestigationState) -> tuple[int, ...]:
    """Jobs whose processed log is usable: status ``ok`` with at least one segment."""
    processed = state.get("processed", {})
    return tuple(
        sorted(
            job_id
            for job_id, log in processed.items()
            if log.status == "ok" and log.segments and job_id in state.get("jobs", {})
        )
    )


def supported_jobs(state: InvestigationState) -> tuple[int, ...]:
    """Analyzable jobs classified as ``classified`` or ``ambiguous`` (the full analysis path)."""
    classifications = state.get("classifications", {})
    return tuple(
        job_id
        for job_id in analyzable_jobs(state)
        if (c := classifications.get(job_id)) is not None and c.outcome in _SUPPORTED_OUTCOMES
    )


def route_after_validate_request(state: InvestigationState) -> str:
    """``fetch_run``, or ``finalize_error`` when the request was rejected."""
    if state.get("errors") or state.get("status") is InvestigationStatus.FAILED:
        return FINALIZE_ERROR
    return FETCH_RUN


def route_after_fetch_run(state: InvestigationState) -> str:
    """``collect_jobs_and_logs``, or ``finalize_error`` (no run data, or the run did not fail)."""
    run = state.get("run")
    if run is None or state.get("status") is InvestigationStatus.FAILED:
        return FINALIZE_ERROR
    if run.conclusion != "failure":
        return FINALIZE_ERROR
    return COLLECT_JOBS_AND_LOGS


def route_after_collect(state: InvestigationState) -> str:
    """``preprocess_logs``, or ``synthesize_root_causes`` when there are no jobs to investigate."""
    if not state.get("jobs"):
        return SYNTHESIZE_ROOT_CAUSES
    return PREPROCESS_LOGS


def route_after_classification(state: InvestigationState) -> str:
    """``analyze_logs``, or ``synthesize_root_causes`` when no job has a usable log.

    Supported, ambiguous, unsupported and unclassified jobs all go to ``analyze_logs``. The node
    chooses generic mode for unsupported and unclassified jobs (OD-18). See
    :func:`route_to_evidence_branches` for which branches follow.
    """
    if not analyzable_jobs(state):
        return SYNTHESIZE_ROOT_CAUSES
    return ANALYZE_LOGS


def route_to_evidence_branches(state: InvestigationState) -> list[str]:
    """Branches to start after ``analyze_logs``.

    Both ``investigate_code`` and ``retrieve_knowledge`` run in the same superstep when at least
    one job is supported or ambiguous. When every job is unsupported or unclassified (OD-18), only
    ``investigate_code`` runs (named locations only) and knowledge retrieval is skipped.

    The two branch nodes read the same ``step_count``, so the graph gives ``retrieve_knowledge``
    one slot ahead (see ``graph.py``): with a single regular slot left only ``investigate_code``
    runs.
    """
    if supported_jobs(state):
        return [INVESTIGATE_CODE, RETRIEVE_KNOWLEDGE]
    return [INVESTIGATE_CODE]


def route_to_fix(state: InvestigationState) -> str:
    """``recommend_fixes`` when a supported job has evidence, else ``validate_evidence`` (Q-3).

    Runs after synthesis. ``root_causes`` are optional inputs of the fix agent, so the fix step
    does not require a root cause.
    """
    if supported_jobs(state) and state.get("evidence"):
        return RECOMMEND_FIXES
    return VALIDATE_EVIDENCE
