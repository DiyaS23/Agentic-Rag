"""Fixture factories: valid, internally consistent instances of the shared contracts.

All factories build a tiny synthetic scenario from the product overview (a ``NullPointerException``
in a unit test of ``OrderService``). The data is invented. It is not one of the Phase 2 datasets.

Every factory takes keyword overrides, so a test changes only what it cares about.
Developer B can build a complete ``FixRecommendationInput`` (``make_fix_recommendation_input``)
without importing any of Developer A's code.
"""

from __future__ import annotations

from collections.abc import Collection
from datetime import UTC, datetime
from typing import Any, Final, cast

from pydantic import BaseModel

from buildsage.contracts.agents import (
    AgentInput,
    AgentOutput,
    CodeInvestigationInput,
    CodeInvestigationOutput,
    FixInputName,
    FixRecommendationInput,
    KnowledgeRetrievalInput,
    KnowledgeRetrievalOutput,
    LogAnalysisInput,
    LogAnalysisOutput,
)
from buildsage.contracts.enums import (
    AgentStatus,
    CitationRole,
    ClassificationOutcome,
    EpistemicStatus,
    FailureCategory,
    RetrievalStatus,
    SourceType,
    SupportLevel,
)
from buildsage.contracts.evidence import (
    Citation,
    CodeRef,
    EvidenceItem,
    KnowledgeRef,
    content_sha256,
)
from buildsage.contracts.findings import (
    CodeLocation,
    FixRecommendation,
    InsufficientEvidence,
    InvestigationFinding,
    JobSynthesis,
    KnowledgeItem,
    RootCause,
    SynthesisOutput,
)
from buildsage.contracts.pipeline import (
    FailedJob,
    FailedStep,
    FailureClassification,
    JobStep,
    LogFacts,
    LogSegment,
    ProcessedLog,
    RepositoryRef,
    StackFrame,
    WorkflowJob,
    WorkflowRun,
)
from buildsage.contracts.retrieval import (
    CodeResultMetadata,
    KnowledgeResultMetadata,
)
from buildsage.contracts.synthesis import SynthesisInput
from buildsage.contracts.testing.stub_retrievers import CorpusEntry

REPOSITORY: Final = RepositoryRef.parse("acme/order-service")
COMMIT_SHA: Final = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
RUN_ID: Final = 1001
JOB_ID: Final = 2002
INVESTIGATION_ID: Final = "inv-0001"
NOW: Final = datetime(2025, 1, 15, 12, 0, 0, tzinfo=UTC)

LOG_TEXT: Final = (
    'java.lang.NullPointerException: Cannot invoke "Customer.getId()" because "customer" is null\n'
    "\tat com.acme.order.OrderService.createOrder(OrderService.java:42)\n"
    "\tat com.acme.order.OrderServiceTest.createOrder_ShouldReturnOrder(OrderServiceTest.java:27)"
)
LOG_EXCERPT: Final = 'Cannot invoke "Customer.getId()" because "customer" is null'
LOG_SHA256: Final = content_sha256("synthetic raw log for job 2002")
CODE_TEXT: Final = (
    "public Order createOrder(Customer customer) {\n"
    "    return repository.save(new Order(customer.getId()));\n"
    "}"
)
KNOWLEDGE_TEXT: Final = (
    "A NullPointerException in a unit test usually means a collaborator was not initialized or "
    "a mock was not configured. Initialize the object in the test setup."
)


def make_workflow_run(**overrides: Any) -> WorkflowRun:
    """A failed workflow run."""
    values: dict[str, Any] = {
        "run_id": RUN_ID,
        "repository": REPOSITORY,
        "workflow_name": "CI",
        "branch": "main",
        "head_sha": COMMIT_SHA,
        "event": "push",
        "status": "completed",
        "conclusion": "failure",
        "created_at": NOW,
        "updated_at": NOW,
        "html_url": f"https://github.com/acme/order-service/actions/runs/{RUN_ID}",
        "run_attempt": 1,
    }
    return WorkflowRun(**{**values, **overrides})


def make_workflow_job(**overrides: Any) -> WorkflowJob:
    """A completed job. Override ``conclusion`` for a successful, cancelled or skipped job."""
    values: dict[str, Any] = {
        "job_id": JOB_ID,
        "run_id": RUN_ID,
        "name": "build-and-test",
        "status": "completed",
        "conclusion": "failure",
        "started_at": NOW,
        "completed_at": NOW,
        "steps": (
            JobStep(name="Set up job", number=1, status="completed", conclusion="success"),
            JobStep(name="Run mvn test", number=5, status="completed", conclusion="failure"),
        ),
        "html_url": f"https://github.com/acme/order-service/actions/runs/{RUN_ID}/job/{JOB_ID}",
    }
    return WorkflowJob(**{**values, **overrides})


def make_failed_job(**overrides: Any) -> FailedJob:
    """A failed job with one failed step."""
    values: dict[str, Any] = {
        "job_id": JOB_ID,
        "run_id": RUN_ID,
        "name": "build-and-test",
        "started_at": NOW,
        "completed_at": NOW,
        "failed_steps": (FailedStep(name="Run mvn test", number=5),),
        "html_url": f"https://github.com/acme/order-service/actions/runs/{RUN_ID}/job/{JOB_ID}",
    }
    return FailedJob(**{**values, **overrides})


def make_log_segment(**overrides: Any) -> LogSegment:
    """A stack-trace segment of the job's log."""
    values: dict[str, Any] = {
        "run_id": RUN_ID,
        "job_id": JOB_ID,
        "start_line": 120,
        "end_line": 122,
        "log_sha256": LOG_SHA256,
        "text": LOG_TEXT,
        "kind": "stack_trace",
        "step_name": "Run mvn test",
        "matched_rules": ("java.exception",),
    }
    return LogSegment.create(**{**values, **overrides})


def make_processed_log(**overrides: Any) -> ProcessedLog:
    """A processed log whose line index maps normalized lines 1..60 to original lines 101..160."""
    line_index = tuple(range(101, 161))
    values: dict[str, Any] = {
        "run_id": RUN_ID,
        "job_id": JOB_ID,
        "log_sha256": LOG_SHA256,
        "status": "ok",
        "line_count": len(line_index),
        "line_index": line_index,
        "segments": (make_log_segment(),),
    }
    return ProcessedLog(**{**values, **overrides})


def make_failure_classification(**overrides: Any) -> FailureClassification:
    """A ``unit_test`` classification backed by the default segment."""
    values: dict[str, Any] = {
        "job_id": JOB_ID,
        "outcome": ClassificationOutcome.CLASSIFIED,
        "category": FailureCategory.UNIT_TEST,
        "support_level": SupportLevel.STRONG,
        "rationale": "A test failed with an exception in the Maven surefire output.",
        "evidence_ids": (make_log_segment().segment_id,),
        "method": "rules",
    }
    return FailureClassification(**{**values, **overrides})


def make_log_facts(**overrides: Any) -> LogFacts:
    """Facts extracted from the default log."""
    values: dict[str, Any] = {
        "exception_type": "java.lang.NullPointerException",
        "message": LOG_EXCERPT,
        "failing_test": "createOrder_ShouldReturnOrder",
        "stack_frames": (
            StackFrame(file="OrderService.java", line=42, symbol="OrderService.createOrder"),
            StackFrame(
                file="OrderServiceTest.java", line=27, symbol="createOrder_ShouldReturnOrder"
            ),
        ),
    }
    return LogFacts(**{**values, **overrides})


def log_evidence_item() -> EvidenceItem:
    """The evidence item registered for the default log segment."""
    return make_log_segment().to_evidence_item()


def code_evidence_item() -> EvidenceItem:
    """Evidence for the code excerpt of ``OrderService.createOrder``."""
    ref = CodeRef(
        repository=REPOSITORY.full_name,
        commit_sha=COMMIT_SHA,
        path="src/main/java/com/acme/order/OrderService.java",
        start_line=40,
        end_line=44,
        symbol="OrderService.createOrder",
    )
    return EvidenceItem.create(
        reference=ref, content=CODE_TEXT, registered_by="code_retrieval", relevance=0.9
    )


def knowledge_evidence_item() -> EvidenceItem:
    """Evidence for a troubleshooting document excerpt."""
    ref = KnowledgeRef(doc_id="kb-npe-unit-test", section="Common causes", version="1")
    return EvidenceItem.create(
        reference=ref, content=KNOWLEDGE_TEXT, registered_by="knowledge_retrieval", relevance=0.8
    )


def make_log_finding(**overrides: Any) -> InvestigationFinding:
    """A confirmed log observation that cites the default segment with a contained excerpt."""
    values: dict[str, Any] = {
        "finding_id": "f-log-1",
        "job_id": JOB_ID,
        "source": SourceType.LOG,
        "statement": "The test failed with a NullPointerException because a customer was null.",
        "status": EpistemicStatus.CONFIRMED_OBSERVATION,
        "citations": (
            Citation(
                evidence_id=log_evidence_item().evidence_id,
                role=CitationRole.SUPPORTS,
                observed_excerpt=LOG_EXCERPT,
            ),
        ),
        "produced_by": "log_analysis",
    }
    return InvestigationFinding(**{**values, **overrides})


def make_log_analysis_output(**overrides: Any) -> LogAnalysisOutput:
    """Log analysis output with one finding and extracted facts."""
    values: dict[str, Any] = {
        "findings": (make_log_finding(),),
        "extracted": make_log_facts(),
    }
    return LogAnalysisOutput(**{**values, **overrides})


def make_code_location(**overrides: Any) -> CodeLocation:
    """The relevant location in ``OrderService``."""
    values: dict[str, Any] = {
        "evidence_id": code_evidence_item().evidence_id,
        "path": "src/main/java/com/acme/order/OrderService.java",
        "start_line": 40,
        "end_line": 44,
        "class_name": "OrderService",
        "method_name": "createOrder",
        "is_test": False,
        "reason": "The stack trace names this method.",
    }
    return CodeLocation(**{**values, **overrides})


def make_code_investigation_output(**overrides: Any) -> CodeInvestigationOutput:
    """Code investigation output with one location and one hypothesis."""
    finding = InvestigationFinding(
        finding_id="f-code-1",
        job_id=JOB_ID,
        source=SourceType.CODE,
        statement="createOrder dereferences the customer argument without a null check.",
        status=EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS,
        citations=(
            Citation(
                evidence_id=code_evidence_item().evidence_id,
                role=CitationRole.SUPPORTS,
                observed_excerpt="customer.getId()",
            ),
        ),
        produced_by="code_investigation",
    )
    values: dict[str, Any] = {
        "relevant_locations": (make_code_location(),),
        "findings": (finding,),
        "retrieval_status": RetrievalStatus.SUCCESS,
    }
    return CodeInvestigationOutput(**{**values, **overrides})


def make_knowledge_item(**overrides: Any) -> KnowledgeItem:
    """A knowledge excerpt that states a cause and a fix."""
    values: dict[str, Any] = {
        "evidence_id": knowledge_evidence_item().evidence_id,
        "doc_id": "kb-npe-unit-test",
        "section": "Common causes",
        "doc_type": "doc",
        "relevance": 0.8,
        "excerpt": KNOWLEDGE_TEXT,
        "stated_cause": "A collaborator was not initialized or a mock was not configured.",
        "stated_fix": "Initialize the object in the test setup.",
        "stated_verification": "Re-run the failing unit test.",
    }
    return KnowledgeItem(**{**values, **overrides})


def make_knowledge_retrieval_output(**overrides: Any) -> KnowledgeRetrievalOutput:
    """Knowledge retrieval output with one item."""
    finding = InvestigationFinding(
        finding_id="f-kb-1",
        job_id=JOB_ID,
        source=SourceType.KNOWLEDGE,
        statement="Document kb-npe-unit-test says an uninitialized collaborator causes this.",
        status=EpistemicStatus.CONFIRMED_OBSERVATION,
        citations=(
            Citation(
                evidence_id=knowledge_evidence_item().evidence_id,
                role=CitationRole.SUPPORTS,
                observed_excerpt="a collaborator was not initialized",
            ),
        ),
        produced_by="knowledge_retrieval",
    )
    values: dict[str, Any] = {
        "items": (make_knowledge_item(),),
        "findings": (finding,),
        "retrieval_status": (RetrievalStatus.SUCCESS,),
    }
    return KnowledgeRetrievalOutput(**{**values, **overrides})


def make_root_cause(**overrides: Any) -> RootCause:
    """A root-cause hypothesis with log and code support."""
    values: dict[str, Any] = {
        "root_cause_id": "rc-1",
        "job_ids": (JOB_ID,),
        "statement": "The customer passed to createOrder is not initialized in the test.",
        "status": EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS,
        "support_level": SupportLevel.MODERATE,
        "citations": (
            Citation(evidence_id=log_evidence_item().evidence_id, role=CitationRole.SUPPORTS),
            Citation(evidence_id=code_evidence_item().evidence_id, role=CitationRole.SUPPORTS),
        ),
    }
    return RootCause(**{**values, **overrides})


def make_synthesis_output(*, insufficient: bool = False) -> SynthesisOutput:
    """A synthesis result with one root cause, or an insufficient-evidence result."""
    if insufficient:
        job = JobSynthesis(
            job_id=JOB_ID,
            insufficient_evidence=InsufficientEvidence(missing=("No code evidence was found.",)),
        )
    else:
        job = JobSynthesis(job_id=JOB_ID, root_causes=(make_root_cause(),))
    return SynthesisOutput(per_job=(job,))


def make_fix_recommendation(**overrides: Any) -> FixRecommendation:
    """An evidence-backed recommendation."""
    values: dict[str, Any] = {
        "recommendation_id": "fix-1",
        "title": "Initialize the customer in the test setup",
        "description": "Create a Customer fixture before calling createOrder.",
        "rationale": "The stack trace shows customer is null at OrderService.java:42.",
        "status": EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS,
        "citations": (
            Citation(evidence_id=log_evidence_item().evidence_id, role=CitationRole.SUPPORTS),
        ),
        "verification_steps": (
            "Re-run the test createOrder_ShouldReturnOrder and expect it to pass.",
        ),
    }
    return FixRecommendation(**{**values, **overrides})


# --------------------------------------------------------------------------- agent inputs
def make_log_analysis_input(**overrides: Any) -> LogAnalysisInput:
    """Input of the Log Analysis Agent."""
    values: dict[str, Any] = {
        "job": make_failed_job(),
        "classification": make_failure_classification(),
        "segments": (make_log_segment(),),
        "run": make_workflow_run(),
    }
    return LogAnalysisInput(**{**values, **overrides})


def make_log_evidence_view() -> tuple[EvidenceItem, ...]:
    """The log evidence view that backs the default log output (schema 1.2)."""
    return (log_evidence_item(),)


def make_code_investigation_input(**overrides: Any) -> CodeInvestigationInput:
    """Input of the Code Investigation Agent."""
    values: dict[str, Any] = {
        "job": make_failed_job(),
        "classification": make_failure_classification(),
        "log_output": make_log_analysis_output(),
        "repository": REPOSITORY,
        "commit_sha": COMMIT_SHA,
    }
    return CodeInvestigationInput(**{**values, **overrides})


def make_knowledge_retrieval_input(**overrides: Any) -> KnowledgeRetrievalInput:
    """Input of the Knowledge Retrieval Agent."""
    values: dict[str, Any] = {
        "job": make_failed_job(),
        "classification": make_failure_classification(),
        "log_facts": make_log_facts(),
        "log_findings_summary": (make_log_finding().statement,),
    }
    return KnowledgeRetrievalInput(**{**values, **overrides})


def make_fix_recommendation_input(
    *, absent: Collection[FixInputName] = (), **overrides: Any
) -> FixRecommendationInput:
    """Input of the Fix Recommendation Agent, with any optional input left out.

    Args:
        absent: Names of optional inputs to omit: ``log_output``, ``code_output``,
            ``knowledge_output``, ``root_causes``.
        **overrides: Field overrides.

    The ``evidence_view`` holds exactly the evidence of the inputs that are present.
    """
    present: dict[str, BaseModel] = {
        "log_output": make_log_analysis_output(),
        "code_output": make_code_investigation_output(),
        "knowledge_output": make_knowledge_retrieval_output(),
        "root_causes": make_synthesis_output(),
    }
    evidence_by_input: dict[str, tuple[EvidenceItem, ...]] = {
        "log_output": (log_evidence_item(),),
        "code_output": (code_evidence_item(),),
        "knowledge_output": (knowledge_evidence_item(),),
        "root_causes": (log_evidence_item(), code_evidence_item()),
    }
    values: dict[str, Any] = {"classification": make_failure_classification()}
    view: dict[str, EvidenceItem] = {log_evidence_item().evidence_id: log_evidence_item()}
    for name, model in present.items():
        if name in absent:
            continue
        values[name] = model
        for item in evidence_by_input[name]:
            view[item.evidence_id] = item
    values["evidence_view"] = tuple(view.values())
    return FixRecommendationInput(**{**values, **overrides})


def make_synthesis_input(**overrides: Any) -> SynthesisInput:
    """Input of the root-cause synthesizer for one job."""
    values: dict[str, Any] = {
        "job_id": JOB_ID,
        "classification": make_failure_classification(),
        "log_output": make_log_analysis_output(),
        "code_output": make_code_investigation_output(),
        "knowledge_output": make_knowledge_retrieval_output(),
        "evidence_view": (log_evidence_item(), code_evidence_item(), knowledge_evidence_item()),
    }
    return SynthesisInput(**{**values, **overrides})


def wrap_agent_input[P: BaseModel](
    payload: P,
    *,
    job_id: int | None = JOB_ID,
    investigation_id: str = INVESTIGATION_ID,
    context_budget: int = 3000,
) -> AgentInput[P]:
    """Wrap a payload in the ``AgentInput`` envelope."""
    envelope: Any = AgentInput[type(payload)]  # type: ignore[misc]
    return cast(
        "AgentInput[P]",
        envelope(
            investigation_id=investigation_id,
            job_id=job_id,
            payload=payload,
            context_budget=context_budget,
        ),
    )


def make_agent_output[P: BaseModel](
    agent: str, payload: P, *, status: AgentStatus = AgentStatus.OK
) -> AgentOutput[P]:
    """Wrap a payload in the ``AgentOutput`` envelope."""
    envelope: Any = AgentOutput[type(payload)]  # type: ignore[misc]
    return cast("AgentOutput[P]", envelope(agent=agent, status=status, payload=payload))


# --------------------------------------------------------------------------- stub corpora
def make_code_corpus_entry(
    entry_id: str,
    content: str,
    *,
    path: str = "src/main/java/com/acme/order/OrderService.java",
    start_line: int = 1,
    end_line: int = 10,
    with_reference: bool = True,
    is_test: bool = False,
    class_name: str | None = "OrderService",
    method_name: str | None = None,
) -> CorpusEntry:
    """A code chunk for ``StubCodeRetriever``."""
    ref = (
        CodeRef(
            repository=REPOSITORY.full_name,
            commit_sha=COMMIT_SHA,
            path=path,
            start_line=start_line,
            end_line=end_line,
            symbol=class_name,
        )
        if with_reference
        else None
    )
    return CorpusEntry(
        entry_id=entry_id,
        content=content,
        evidence_ref=ref,
        metadata=CodeResultMetadata(
            chunk_id=entry_id,
            repository=REPOSITORY.full_name,
            commit_sha=COMMIT_SHA,
            path=path,
            language="java",
            chunk_kind="test" if is_test else "method",
            class_name=class_name,
            method_name=method_name,
            start_line=start_line,
            end_line=end_line,
            is_test=is_test,
        ),
    )


def make_knowledge_corpus_entry(
    entry_id: str,
    content: str,
    *,
    category: FailureCategory | None = FailureCategory.UNIT_TEST,
    doc_type: str = "doc",
    with_reference: bool = True,
) -> CorpusEntry:
    """A knowledge chunk for ``StubKnowledgeRetriever``."""
    ref = KnowledgeRef(doc_id=entry_id, section="Overview") if with_reference else None
    return CorpusEntry(
        entry_id=entry_id,
        content=content,
        evidence_ref=ref,
        metadata=KnowledgeResultMetadata(
            doc_id=entry_id,
            title=entry_id,
            category=category,
            doc_type="incident" if doc_type == "incident" else "doc",
            section="Overview",
        ),
    )
