"""State of one investigation graph run (design: "Investigation State", OD-10, FR-15.2, FR-15.8).

The state is a ``TypedDict`` whose value types are the shared contract types. LangGraph builds its
channels from the ``Annotated`` reducers. A key without a reducer is a "last value" channel:
LangGraph raises if two parallel nodes write it in the same step, which enforces disjoint keys.

Reducers (design table):

* ``evidence``: merge. Identical IDs with identical content merge (same rules as
  :class:`~buildsage.validation.registry.EvidenceRegistry`). The same ID with different content
  raises :class:`~buildsage.common.errors.EvidenceValidationError`.
* ``step_records`` and ``errors``: append.
* ``step_count``: sum.

The state lives in memory for one investigation. It is never checkpointed (OD-10). This module
does not import LangGraph, so importing ``buildsage`` stays light.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Annotated, Final, TypedDict

from buildsage.common.errors import EvidenceValidationError
from buildsage.contracts.agents import (
    AgentOutput,
    CodeInvestigationOutput,
    FixRecommendationOutput,
    KnowledgeRetrievalOutput,
    LogAnalysisOutput,
)
from buildsage.contracts.enums import InvestigationStatus
from buildsage.contracts.evidence import EvidenceItem
from buildsage.contracts.findings import SynthesisOutput
from buildsage.contracts.observability import ErrorInfo, StepRecord
from buildsage.contracts.pipeline import (
    FailedJob,
    FailureClassification,
    MissingLog,
    PipelineLog,
    ProcessedLog,
    WorkflowRun,
)
from buildsage.contracts.report import (
    InvestigationReport,
    InvestigationRequest,
    ValidatedClaims,
    ValidationSummary,
)
from buildsage.contracts.report import InvestigationState as ContractState
from buildsage.validation.registry import EvidenceRegistry

# --------------------------------------------------------------------------- reducers


def merge_evidence(
    left: Mapping[str, EvidenceItem] | None, right: Mapping[str, EvidenceItem] | None
) -> dict[str, EvidenceItem]:
    """Merge two evidence maps. The result is keyed and sorted by evidence ID.

    Commutative, associative, and ``{}`` (or ``None``) is the identity.

    Raises:
        EvidenceValidationError: A key differs from its item's ID, or two items share an ID but
            differ in content.
    """
    items: list[EvidenceItem] = []
    for side in (left, right):
        for key, item in (side or {}).items():
            if key != item.evidence_id:
                raise EvidenceValidationError(
                    "evidence key must equal evidence_id",
                    code="validation.evidence_key_mismatch",
                    details={"evidence_id": item.evidence_id},
                )
            items.append(item)
    registry, _ = EvidenceRegistry.from_items(items)
    return dict(registry)


def append_step_records(
    left: Sequence[StepRecord] | None, right: Sequence[StepRecord] | None
) -> tuple[StepRecord, ...]:
    """Append ``right`` to ``left`` (associative, ``()`` is the identity)."""
    return (*(left or ()), *(right or ()))


def append_errors(
    left: Sequence[ErrorInfo] | None, right: Sequence[ErrorInfo] | None
) -> tuple[ErrorInfo, ...]:
    """Append ``right`` to ``left`` (associative, ``()`` is the identity)."""
    return (*(left or ()), *(right or ()))


def sum_steps(left: int | None, right: int | None) -> int:
    """Add two step counts (commutative, associative, ``0`` is the identity).

    Raises:
        ValueError: A count is negative.
    """
    total = (left or 0), (right or 0)
    if min(total) < 0:
        msg = "step counts cannot be negative"
        raise ValueError(msg)
    return total[0] + total[1]


# --------------------------------------------------------------------------- state


class InvestigationState(TypedDict, total=False):
    """The graph state. Every key is optional: nodes return partial updates.

    Keys without a reducer are replaced. Parallel branches write disjoint keys
    (:data:`CODE_BRANCH_KEYS` and :data:`KNOWLEDGE_BRANCH_KEYS`). Both branches also write
    ``evidence``, ``step_records``, ``errors`` and ``step_count``, which have reducers.
    """

    investigation_id: str
    request: InvestigationRequest
    status: InvestigationStatus
    run: WorkflowRun
    jobs: dict[int, FailedJob]
    logs: dict[int, PipelineLog]
    missing_logs: tuple[MissingLog, ...]
    processed: dict[int, ProcessedLog]
    classifications: dict[int, FailureClassification]
    log_analysis: dict[int, AgentOutput[LogAnalysisOutput]]
    code_investigation: dict[int, AgentOutput[CodeInvestigationOutput]]
    knowledge: dict[int, AgentOutput[KnowledgeRetrievalOutput]]
    synthesis: SynthesisOutput
    fixes: dict[int, AgentOutput[FixRecommendationOutput]]
    validated: ValidatedClaims
    validation_summary: ValidationSummary
    report: InvestigationReport
    evidence: Annotated[dict[str, EvidenceItem], merge_evidence]
    step_records: Annotated[tuple[StepRecord, ...], append_step_records]
    errors: Annotated[tuple[ErrorInfo, ...], append_errors]
    step_count: Annotated[int, sum_steps]


CODE_BRANCH_KEYS: Final[frozenset[str]] = frozenset({"code_investigation"})
"""Keys only ``investigate_code`` writes, besides the reducer keys."""

KNOWLEDGE_BRANCH_KEYS: Final[frozenset[str]] = frozenset({"knowledge"})
"""Keys only ``retrieve_knowledge`` writes, besides the reducer keys."""

REDUCER_KEYS: Final[frozenset[str]] = frozenset(
    {"evidence", "step_records", "errors", "step_count"}
)
"""Keys that merge, append or sum instead of being replaced."""


def initial_state(investigation_id: str, request: InvestigationRequest) -> InvestigationState:
    """The state a run starts with: the request, ``queued`` status, and empty reducer keys."""
    return InvestigationState(
        investigation_id=investigation_id,
        request=request,
        status=InvestigationStatus.QUEUED,
        evidence={},
        step_records=(),
        errors=(),
        step_count=0,
    )


def to_contract_state(state: InvestigationState) -> ContractState:
    """Validate a state against the frozen contract model (used for tests and persistence)."""
    return ContractState.model_validate(dict(state))
