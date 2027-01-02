"""Node wrapper applied to every graph node (design: "Node Wrapper", FR-15.7, 15.9, 15.10, 15.12).

A wrapped node:

1. checks ``step_count`` against ``Settings.max_steps``. When the budget is spent the node does not
   run. A node that shares a superstep with siblings declares ``slots_ahead``, the number of
   siblings ordered before it. It is admitted only if ``step_count + slots_ahead < max_steps``,
   because concurrent siblings cannot see each other's step count. The wrapper returns a budget
   error (and a failed ``AgentOutput`` for agent nodes). It adds no
   step record and does not count a step, because the node did not execute;
2. calls the node function with only the declared ``reads`` slice of the state (FR-15.12);
3. runs the function under ``Settings.node_timeout_s``;
4. turns any ``BuildSageError`` or unexpected exception into an ``ErrorInfo``, and rejects writes
   outside the declared ``writes`` (a programming error, reported as ``ErrorInfo``, not raised);
5. returns only a partial state update: ``step_records`` (one record), ``step_count`` (+1) and
   ``errors`` (appended), plus the node's own declared writes when the node succeeded.

No exception escapes a wrapped node (FR-15.7). When a node fails, its own writes are discarded.

Timeout limits: the function runs in a daemon worker thread and the caller waits up to the
deadline. Python cannot kill a thread. A node that times out keeps running in the background, its
late result and late exception are discarded, and it may still use CPU or I/O until it returns.
Nodes must therefore not have side effects that matter after the deadline. Clients inside nodes
have their own bounded timeouts (design), so the leaked thread ends on its own.

Error messages are built from fixed text, node names, state key names and exception class names.
Raw exception text of unexpected exceptions is never copied, so secrets and log content stay out.
``BuildSageError`` messages are already redacted at creation.
"""

from __future__ import annotations

import contextvars
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from functools import wraps
from typing import Any, Final, cast

from pydantic import BaseModel

from buildsage.common.errors import BuildSageError
from buildsage.common.settings import Settings
from buildsage.contracts.agents import AgentOutput
from buildsage.contracts.enums import AgentStatus
from buildsage.contracts.observability import ErrorInfo, StepRecord
from buildsage.orchestration.state import InvestigationState, merge_evidence

__all__ = [
    "InvalidNodeResultError",
    "NodeFn",
    "NodeTimeoutError",
    "NodeWrapper",
    "StepBudgetExceededError",
    "UndeclaredStateWriteError",
    "WrappedNode",
]

NodeFn = Callable[[InvestigationState], Mapping[str, Any]]
"""A node function: receives the declared state slice, returns a partial update."""

WrappedNode = Callable[[InvestigationState], InvestigationState]
"""A wrapped node: takes the full state, returns a partial update. Never raises."""

JobIdsFn = Callable[[InvestigationState], Sequence[int]]

_WRAPPER_KEYS: Final[frozenset[str]] = frozenset({"step_records", "errors", "step_count"})
_STATE_KEYS: Final[frozenset[str]] = frozenset(InvestigationState.__annotations__)
_UNEXPECTED_CODE: Final = "orchestration.node_unexpected_error"
_COMPONENT: Final = "orchestration"


# --------------------------------------------------------------------------- errors


class _OrchestrationError(BuildSageError):
    default_code = "orchestration.error"
    component = _COMPONENT


class StepBudgetExceededError(_OrchestrationError):
    """``step_count`` reached ``max_steps``; the node was not run."""

    default_code = "orchestration.step_budget_exceeded"


class NodeTimeoutError(_OrchestrationError):
    """The node did not finish within ``node_timeout_s``."""

    default_code = "orchestration.node_timeout"
    retryable = True


class UndeclaredStateWriteError(_OrchestrationError):
    """The node returned a key it did not declare in ``writes`` (programming error)."""

    default_code = "orchestration.undeclared_write"


class InvalidNodeResultError(_OrchestrationError):
    """The node returned something other than a valid partial state update."""

    default_code = "orchestration.invalid_node_result"


# --------------------------------------------------------------------------- helpers


def _default_now() -> datetime:
    return datetime.now(UTC)


def _failed_outputs(
    agent: str, job_ids: Iterable[int], error: ErrorInfo, duration_ms: int
) -> dict[int, AgentOutput[BaseModel]]:
    return {
        job_id: AgentOutput[BaseModel](
            agent=agent, status=AgentStatus.FAILED, error=error, duration_ms=duration_ms
        )
        for job_id in job_ids
    }


def _unexpected_error_info(name: str, exc: BaseException) -> ErrorInfo:
    return ErrorInfo(
        code=_UNEXPECTED_CODE,
        message=f"Node '{name}' failed with an unexpected {type(exc).__name__}.",
        component=_COMPONENT,
        retryable=False,
    )


def _to_error_info(name: str, exc: BaseException) -> ErrorInfo:
    if isinstance(exc, BuildSageError):
        try:
            return exc.to_error_info()
        except Exception:  # a broken subclass must not escape either
            return _unexpected_error_info(name, exc)
    return _unexpected_error_info(name, exc)


def _run_with_deadline(
    fn: Callable[[], Mapping[str, Any]], timeout_s: float, name: str
) -> Mapping[str, Any]:
    """Run ``fn`` in a daemon thread and wait at most ``timeout_s`` seconds.

    Raises:
        NodeTimeoutError: The deadline passed. The thread is left running and its outcome is
            ignored.
    """
    outcome: list[Mapping[str, Any]] = []
    failure: list[BaseException] = []
    done = threading.Event()
    context = contextvars.copy_context()

    def target() -> None:
        try:
            outcome.append(context.run(fn))
        except BaseException as exc:  # carried to the caller, never lost
            failure.append(exc)
        finally:
            done.set()

    threading.Thread(target=target, name=f"node-{name}", daemon=True).start()
    if not done.wait(timeout_s):
        raise NodeTimeoutError(
            f"Node '{name}' exceeded the node timeout of {timeout_s:g} s.",
            details={"node": name},
        )
    if failure:
        raise failure[0]
    return outcome[0]


def _status_of(updates: Mapping[str, Any], agent_key: str | None) -> AgentStatus:
    """Worst agent status in the node's output, or ``ok`` for non-agent nodes."""
    if agent_key is None:
        return AgentStatus.OK
    outputs = updates.get(agent_key)
    if not isinstance(outputs, Mapping):
        return AgentStatus.OK
    statuses = {o.status for o in outputs.values() if isinstance(o, AgentOutput)}
    if AgentStatus.FAILED in statuses:
        return AgentStatus.FAILED
    if AgentStatus.DEGRADED in statuses:
        return AgentStatus.DEGRADED
    return AgentStatus.OK


def _default_job_ids(state: InvestigationState) -> tuple[int, ...]:
    return tuple(sorted(state.get("jobs", {})))


# --------------------------------------------------------------------------- wrapper


class NodeWrapper:
    """Factory of node decorators bound to one ``Settings`` object.

    Args:
        settings: Supplies ``max_steps`` and ``node_timeout_s``.
        now: Clock for ``StepRecord.started_at`` (injectable for tests).
        monotonic: Monotonic clock in seconds for durations (injectable for tests).

    Example:
        >>> wrap = NodeWrapper(settings)
        >>> @wrap.node("analyze_logs", reads={"jobs", "processed"}, writes={"log_analysis"},
        ...            agent_output_key="log_analysis")
        ... def analyze_logs(state): ...
    """

    def __init__(
        self,
        settings: Settings,
        *,
        now: Callable[[], datetime] = _default_now,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_steps = settings.max_steps
        self._timeout_s = settings.node_timeout_s
        self._now = now
        self._monotonic = monotonic

    def node(
        self,
        name: str,
        *,
        reads: Iterable[str],
        writes: Iterable[str],
        agent_output_key: str | None = None,
        agent: str | None = None,
        job_ids: JobIdsFn = _default_job_ids,
        slots_ahead: int = 0,
    ) -> Callable[[NodeFn], WrappedNode]:
        """Build the decorator for one node.

        Args:
            name: Node name, used in the ``StepRecord`` and in messages.
            reads: State keys the node may read. Only these keys are passed to it.
            writes: State keys the node may write. ``step_records``, ``errors`` and ``step_count``
                belong to the wrapper and cannot be declared.
            agent_output_key: For agent nodes, the key (a member of ``writes``) that holds
                ``dict[job_id, AgentOutput]``. On failure the wrapper writes a failed
                ``AgentOutput`` with an ``ErrorInfo`` for each job.
            agent: Agent name in the failed output. Defaults to ``name``.
            job_ids: Jobs handled by the node. Defaults to the keys of ``state["jobs"]``.
            slots_ahead: Siblings that run in the same superstep and are ordered before this node.
                The node is refused unless all of them fit in the budget as well, so concurrent
                nodes never overshoot the budget together. Defaults to 0.

        Raises:
            ValueError: A declared key is unknown or reserved, or ``agent_output_key`` is not in
                ``writes``. These are errors in the graph definition and surface at build time.
        """
        read_keys = frozenset(reads)
        write_keys = frozenset(writes)
        unknown = (read_keys | write_keys) - _STATE_KEYS
        if unknown:
            msg = f"node '{name}' declares unknown state keys: {sorted(unknown)}"
            raise ValueError(msg)
        reserved = write_keys & _WRAPPER_KEYS
        if reserved:
            msg = f"node '{name}' cannot write wrapper-owned keys: {sorted(reserved)}"
            raise ValueError(msg)
        if agent_output_key is not None and agent_output_key not in write_keys:
            msg = f"node '{name}': agent_output_key must be declared in writes"
            raise ValueError(msg)
        if slots_ahead < 0:
            msg = f"node '{name}': slots_ahead must not be negative"
            raise ValueError(msg)
        agent_name = agent or name

        def decorate(fn: NodeFn) -> WrappedNode:
            @wraps(fn)
            def wrapped(state: InvestigationState) -> InvestigationState:
                return self._execute(
                    fn,
                    state,
                    name,
                    read_keys,
                    write_keys,
                    agent_output_key,
                    agent_name,
                    job_ids,
                    slots_ahead,
                )

            return wrapped

        return decorate

    # ------------------------------------------------------------------ execution

    def _execute(
        self,
        fn: NodeFn,
        state: InvestigationState,
        name: str,
        read_keys: frozenset[str],
        write_keys: frozenset[str],
        agent_key: str | None,
        agent_name: str,
        job_ids_fn: JobIdsFn,
        slots_ahead: int = 0,
    ) -> InvestigationState:
        try:
            jobs = tuple(job_ids_fn(state))
        except Exception:  # a broken selector must not break the node
            jobs = ()

        if state.get("step_count", 0) + slots_ahead >= self._max_steps:
            error = StepBudgetExceededError(
                f"Step budget of {self._max_steps} reached; node '{name}' was not run.",
                details={"node": name},
            ).to_error_info()
            update: dict[str, Any] = {"errors": (error,)}
            if agent_key is not None:
                update[agent_key] = _failed_outputs(agent_name, jobs, error, 0)
            return cast(InvestigationState, update)

        started_at = self._now()
        t0 = self._monotonic()
        updates: Mapping[str, Any] = {}
        error_info: ErrorInfo | None = None
        try:
            view = InvestigationState(**{k: v for k, v in state.items() if k in read_keys})  # type: ignore[typeddict-item]
            result = _run_with_deadline(lambda: fn(view), self._timeout_s, name)
            updates = self._check_result(name, result, write_keys)
        except Exception as exc:  # FR-15.7: nothing escapes a node
            error_info = _to_error_info(name, exc)
        duration_ms = max(0, round((self._monotonic() - t0) * 1000))

        if error_info is not None:
            status = AgentStatus.FAILED
            out: dict[str, Any] = {"errors": (error_info,)}
            if agent_key is not None:
                out[agent_key] = _failed_outputs(agent_name, jobs, error_info, duration_ms)
        else:
            status = _status_of(updates, agent_key)
            out = dict(updates)
        out["step_records"] = (
            StepRecord(
                name=name,
                status=status,
                started_at=started_at,
                duration_ms=duration_ms,
                job_ids=jobs,
            ),
        )
        out["step_count"] = 1
        return cast(InvestigationState, out)

    @staticmethod
    def _check_result(name: str, result: object, write_keys: frozenset[str]) -> dict[str, Any]:
        if not isinstance(result, Mapping):
            raise InvalidNodeResultError(
                f"Node '{name}' returned {type(result).__name__}, not a state update.",
                details={"node": name},
            )
        extra = sorted(str(k) for k in result if k not in write_keys)
        if extra:
            raise UndeclaredStateWriteError(
                f"Node '{name}' wrote undeclared state keys: {', '.join(extra)}.",
                details={"node": name},
            )
        updates = dict(result)
        if "evidence" in updates:
            merge_evidence({}, updates["evidence"])  # catches key mismatch and conflicts now
        return updates
