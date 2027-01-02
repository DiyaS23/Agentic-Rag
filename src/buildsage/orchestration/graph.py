"""The investigation graph (design: "LangGraph Orchestration", OD-10, FR-15).

``build_graph`` takes the node functions as a mapping, wraps each one with the
:class:`~buildsage.orchestration.wrapper.NodeWrapper` using the read and write slices declared in
:data:`NODE_SPECS`, wires the edges of the design, and compiles the graph **without a
checkpointer** (OD-10). Real adapters are composed elsewhere (task 23.7). Tests pass fakes.

Edges (routing rules live in :mod:`buildsage.orchestration.routing`)::

    START -> validate_request -> fetch_run -> collect_jobs_and_logs -> preprocess_logs
          -> classify_failures -> analyze_logs
    validate_request -> finalize_error             (invalid request)
    fetch_run -> finalize_error                    (no run data, or the run did not fail)
    collect_jobs_and_logs -> synthesize_root_causes  (no jobs)
    classify_failures -> synthesize_root_causes    (no job with a usable log)
    analyze_logs -> investigate_code + retrieve_knowledge   (same superstep; supported or
                                                   ambiguous job present)
    analyze_logs -> investigate_code               (all jobs unsupported or unclassified, OD-18)
    investigate_code, retrieve_knowledge -> join_evidence -> synthesize_root_causes
    synthesize_root_causes -> recommend_fixes      (route_to_fix, Q-3)
    synthesize_root_causes -> validate_evidence    (nothing to fix)
    recommend_fixes -> validate_evidence -> generate_report -> persist_investigation -> END
    finalize_error -> persist_investigation

``route_after_classification`` and ``route_to_fix`` are conditional edges, as the diamonds in the
design diagram. They are not nodes and do not count as steps.

Join: the two branch nodes each have a plain edge to ``join_evidence``. They start in the same
superstep, so the join runs once, after both. A "wait for all" edge would never fire when only
``investigate_code`` runs (unsupported path).

Step budget and recursion limit
-------------------------------
``Settings.max_steps`` counts *executed* nodes (the wrapper refuses to run a node at the limit).
The graph is acyclic, so LangGraph supersteps are bounded by the number of nodes. The recursion
limit is therefore a safety net set to ``len(NODE_SPECS) + 5`` and does not depend on ``max_steps``.
To keep the report possible when the budget runs out, the last :data:`CLOSING_STEP_RESERVE` steps
are reserved for ``validate_evidence``, ``generate_report``, ``persist_investigation`` and
``finalize_error``. Other nodes see a budget of ``max_steps - 3``. The total never exceeds
``max_steps``. Refused nodes write a budget error and, for agent nodes, a failed output, so the
report can state that the investigation was cut short (design: "Step budget exceeded").

Parallel superstep: ``investigate_code`` and ``retrieve_knowledge`` run concurrently and read the
same ``step_count``, so neither sees the other's step. Each branch node therefore declares how many
siblings are ordered before it (``investigate_code`` 0, ``retrieve_knowledge`` 1) and is admitted
only if ``step_count + siblings_ahead < budget``. With one regular slot left, ``investigate_code``
runs and ``retrieve_knowledge`` is refused. With no slot left both are refused. With two or more
slots both run. The rule is deterministic and independent of thread timing. Each branch writes
only its own keys, so a refusal of ``retrieve_knowledge`` does not change the output of
``investigate_code`` (branch isolation). The refused branch reports a budget error and a failed
output. On the unsupported path only ``investigate_code`` runs and its rule is unchanged.

The step budget is not a "retry" budget: retries live inside the clients and nodes.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final, cast

from langgraph.graph import END, START, StateGraph

from buildsage.common.settings import Settings
from buildsage.orchestration import routing as r
from buildsage.orchestration.state import InvestigationState
from buildsage.orchestration.wrapper import NodeFn, NodeWrapper, WrappedNode

__all__ = [
    "CLOSING_NODES",
    "CLOSING_STEP_RESERVE",
    "NODE_SPECS",
    "RECURSION_LIMIT",
    "InvestigationGraph",
    "NodeSpec",
    "build_graph",
    "run_investigation",
]

CLOSING_STEP_RESERVE: Final = 3
"""Steps kept back for the closing nodes (validation, report, persistence)."""

_COMMON: Final = frozenset({"jobs", "classifications", "evidence", "errors", "missing_logs"})


@dataclass(frozen=True, slots=True)
class NodeSpec:
    """Declared input, output and failure behaviour of one node (FR-15.12)."""

    reads: frozenset[str]
    writes: frozenset[str]
    agent_output_key: str | None = None


def _spec(
    reads: set[str] | frozenset[str], writes: set[str], agent_output_key: str | None = None
) -> NodeSpec:
    return NodeSpec(frozenset(reads), frozenset(writes), agent_output_key)


_EVIDENCE_INPUTS: Final = _COMMON | {"run", "log_analysis", "code_investigation", "knowledge"}

NODE_SPECS: Final[Mapping[str, NodeSpec]] = {
    r.VALIDATE_REQUEST: _spec({"request"}, {"status"}),
    r.FETCH_RUN: _spec({"request"}, {"run"}),
    r.COLLECT_JOBS_AND_LOGS: _spec(
        {"request", "run"}, {"jobs", "logs", "missing_logs", "evidence"}
    ),
    r.PREPROCESS_LOGS: _spec({"run", "jobs", "logs", "missing_logs"}, {"processed", "evidence"}),
    r.CLASSIFY_FAILURES: _spec(
        {"jobs", "processed", "evidence", "missing_logs"}, {"classifications", "evidence"}
    ),
    r.ANALYZE_LOGS: _spec(
        {"jobs", "processed", "classifications", "evidence"},
        {"log_analysis", "evidence"},
        "log_analysis",
    ),
    r.INVESTIGATE_CODE: _spec(
        {"request", "run", "jobs", "processed", "classifications", "log_analysis", "evidence"},
        {"code_investigation", "evidence"},
        "code_investigation",
    ),
    r.RETRIEVE_KNOWLEDGE: _spec(
        {"jobs", "classifications", "log_analysis", "evidence"},
        {"knowledge", "evidence"},
        "knowledge",
    ),
    r.JOIN_EVIDENCE: _spec({"code_investigation", "knowledge"}, set()),
    r.SYNTHESIZE_ROOT_CAUSES: _spec(_EVIDENCE_INPUTS, {"synthesis"}),
    r.RECOMMEND_FIXES: _spec(_EVIDENCE_INPUTS | {"synthesis"}, {"fixes"}, "fixes"),
    r.VALIDATE_EVIDENCE: _spec(
        _EVIDENCE_INPUTS | {"synthesis", "fixes"}, {"validated", "validation_summary"}
    ),
    r.GENERATE_REPORT: _spec(
        _EVIDENCE_INPUTS
        | {"synthesis", "fixes", "validated", "validation_summary", "step_records", "processed"},
        {"report", "status"},
    ),
    r.PERSIST_INVESTIGATION: _spec(
        {"investigation_id", "request", "run", "report", "status", "errors", "step_records"},
        {"status"},
    ),
    r.FINALIZE_ERROR: _spec({"investigation_id", "request", "run", "errors"}, {"status"}),
}
"""Reads, writes and agent output key of every node. The keys of this mapping are the node names."""

CLOSING_NODES: Final[frozenset[str]] = frozenset(
    {r.VALIDATE_EVIDENCE, r.GENERATE_REPORT, r.PERSIST_INVESTIGATION, r.FINALIZE_ERROR}
)
"""Nodes that may use the reserved part of the step budget."""

RECURSION_LIMIT: Final = len(NODE_SPECS) + 5
"""LangGraph recursion limit. The graph is acyclic, so supersteps never exceed the node count."""

_BRANCHES: Final = (r.INVESTIGATE_CODE, r.RETRIEVE_KNOWLEDGE)

_SLOTS_AHEAD: Final[Mapping[str, int]] = {name: index for index, name in enumerate(_BRANCHES)}
"""Siblings ordered before each parallel branch node (``investigate_code`` first)."""

InvestigationGraph = Any
"""A compiled LangGraph graph (``CompiledStateGraph``). Typed loosely to keep LangGraph generics
out of the public signatures."""


def _as_node(fn: WrappedNode) -> WrappedNode:
    """Give the node a known annotation, so LangGraph reads the right input schema."""

    def node(state: InvestigationState) -> InvestigationState:
        return fn(state)

    return node


def build_graph(
    nodes: Mapping[str, NodeFn],
    settings: Settings,
    *,
    wrapper: NodeWrapper | None = None,
) -> InvestigationGraph:
    """Build and compile the investigation graph from injected node functions.

    Args:
        nodes: One function per node name in :data:`NODE_SPECS`. Each receives only its declared
            read slice and returns a partial update limited to its declared writes.
        settings: Supplies ``max_steps`` and ``node_timeout_s`` when no ``wrapper`` is given.
        wrapper: Wrapper for the regular nodes. Defaults to one built from ``settings`` with the
            closing reserve removed from the budget. Pass it to inject clocks in tests. The
            closing nodes always use a wrapper with the full ``max_steps``.

    Raises:
        ValueError: ``nodes`` misses a node or has an unknown name.
    """
    missing = sorted(set(NODE_SPECS) - set(nodes))
    unknown = sorted(set(nodes) - set(NODE_SPECS))
    if missing or unknown:
        msg = f"node set mismatch: missing={missing}, unknown={unknown}"
        raise ValueError(msg)

    closing_wrapper = wrapper or NodeWrapper(settings)
    regular_wrapper = wrapper or NodeWrapper(
        settings.model_copy(update={"max_steps": max(0, settings.max_steps - CLOSING_STEP_RESERVE)})
    )

    graph: StateGraph[Any, Any, Any, Any] = StateGraph(InvestigationState)
    for name, spec in NODE_SPECS.items():
        active = closing_wrapper if name in CLOSING_NODES else regular_wrapper
        wrapped = active.node(
            name,
            reads=spec.reads,
            writes=spec.writes,
            agent_output_key=spec.agent_output_key,
            slots_ahead=_SLOTS_AHEAD.get(name, 0),
        )(nodes[name])
        graph.add_node(name, cast(Any, _as_node(wrapped)))  # LangGraph's node typing is stricter

    graph.add_edge(START, r.VALIDATE_REQUEST)
    graph.add_conditional_edges(
        r.VALIDATE_REQUEST,
        r.route_after_validate_request,
        path_map=[r.FETCH_RUN, r.FINALIZE_ERROR],
    )
    graph.add_conditional_edges(
        r.FETCH_RUN,
        r.route_after_fetch_run,
        path_map=[r.COLLECT_JOBS_AND_LOGS, r.FINALIZE_ERROR],
    )
    graph.add_conditional_edges(
        r.COLLECT_JOBS_AND_LOGS,
        r.route_after_collect,
        path_map=[r.PREPROCESS_LOGS, r.SYNTHESIZE_ROOT_CAUSES],
    )
    graph.add_edge(r.PREPROCESS_LOGS, r.CLASSIFY_FAILURES)
    graph.add_conditional_edges(
        r.CLASSIFY_FAILURES,
        r.route_after_classification,
        path_map=[r.ANALYZE_LOGS, r.SYNTHESIZE_ROOT_CAUSES],
    )
    graph.add_conditional_edges(
        r.ANALYZE_LOGS, r.route_to_evidence_branches, path_map=list(_BRANCHES)
    )
    for branch in _BRANCHES:
        graph.add_edge(branch, r.JOIN_EVIDENCE)
    graph.add_edge(r.JOIN_EVIDENCE, r.SYNTHESIZE_ROOT_CAUSES)
    graph.add_conditional_edges(
        r.SYNTHESIZE_ROOT_CAUSES,
        r.route_to_fix,
        path_map=[r.RECOMMEND_FIXES, r.VALIDATE_EVIDENCE],
    )
    graph.add_edge(r.RECOMMEND_FIXES, r.VALIDATE_EVIDENCE)
    graph.add_edge(r.VALIDATE_EVIDENCE, r.GENERATE_REPORT)
    graph.add_edge(r.GENERATE_REPORT, r.PERSIST_INVESTIGATION)
    graph.add_edge(r.FINALIZE_ERROR, r.PERSIST_INVESTIGATION)
    graph.add_edge(r.PERSIST_INVESTIGATION, END)

    return graph.compile()  # no checkpointer (OD-10)


def run_investigation(graph: InvestigationGraph, initial: InvestigationState) -> InvestigationState:
    """Run the graph once and return the final state.

    Node failures never raise (the wrapper converts them to errors). The recursion limit is
    :data:`RECURSION_LIMIT`.
    """
    final = graph.invoke(initial, {"recursion_limit": RECURSION_LIMIT})
    return cast(InvestigationState, dict(final))
