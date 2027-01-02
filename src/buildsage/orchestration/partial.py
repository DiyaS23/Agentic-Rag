"""Partial-result status of an investigation (design Property 25; FR-15.7, FR-17.10, FR-25.6).

The design assigns the report fields ``partial`` and ``failed_components`` to report generation
(component 15, task 22.1), but the information they come from lives in the graph state. This
function is the single place that derives them from the state. The report builder must call it
instead of recomputing the values.

Rule: a component is *failed or degraded* when an executed step recorded a status other than
``ok``. The wrapper sets the status of an agent node to the worst status among its per-job
outputs, and to ``failed`` when the node raised or timed out. Nodes that did not run (skipped
by routing) are not components of the run and are never listed.

Limitation: a node refused because the step budget was exhausted leaves an error but no step
record, and the error does not name the node. The report builder adds the budget note itself
(design: "Step budget exceeded"). Such a run is still partial, by the builder's own rule.
"""

from __future__ import annotations

from buildsage.contracts.enums import AgentStatus
from buildsage.orchestration.state import InvestigationState

__all__ = ["partial_status"]


def partial_status(state: InvestigationState) -> tuple[bool, frozenset[str]]:
    """Return ``(partial, failed_components)`` for the steps recorded in ``state``.

    ``partial`` is true exactly when ``failed_components`` is non-empty. The components are the
    names of the steps whose status is ``failed`` or ``degraded``.
    """
    failed = frozenset(
        record.name
        for record in state.get("step_records", ())
        if record.status is not AgentStatus.OK
    )
    return bool(failed), failed
