"""Hypothesis strategies for every shared contract model (task 2.8).

``contract_strategies()`` maps each contract model class to a strategy that builds only *valid*
instances, so the round-trip property (P16) and the contract suites can use them directly.

Generic envelopes (``AgentInput``, ``AgentOutput``) map to strategies that build instances
parametrized with one of the agent payload types.
"""

from __future__ import annotations

import string
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from hypothesis import strategies as st
from hypothesis.strategies import DrawFn, SearchStrategy, composite

from buildsage.contracts import agents, evidence, findings, pipeline, protocols, report, retrieval
from buildsage.contracts import observability as obs
from buildsage.contracts.base import ContractModel
from buildsage.contracts.enums import (
    AgentStatus,
    CitationRole,
    ClassificationOutcome,
    EpistemicStatus,
    FailureCategory,
    InvestigationStatus,
    RetrievalStatus,
    SectionAvailability,
    SourceType,
    SupportLevel,
    ValidationOutcome,
)
from buildsage.contracts.synthesis import SynthesisInput
from buildsage.contracts.testing.stub_retrievers import CorpusEntry

# --------------------------------------------------------------------------- leaves
_CHARS = st.characters(blacklist_categories=("Cs",))
_LOWER = string.ascii_lowercase


def text(min_size: int = 1, max_size: int = 20) -> SearchStrategy[str]:
    """Arbitrary unicode text (no surrogates)."""
    return st.text(_CHARS, min_size=min_size, max_size=max_size)


def words(min_size: int = 1, max_size: int = 8) -> SearchStrategy[str]:
    """Lowercase ASCII words. Used for retrieval content so embeddings overlap."""
    return st.text(_LOWER, min_size=min_size, max_size=max_size)


def non_blank_text(max_size: int = 20) -> SearchStrategy[str]:
    """Text that is not blank after stripping."""
    return st.text(st.characters(categories=("L", "N")), min_size=1, max_size=max_size)


def optional(strategy: SearchStrategy[Any]) -> SearchStrategy[Any]:
    """The strategy or ``None``."""
    return st.none() | strategy


def tuples_of(
    strategy: SearchStrategy[Any], *, min_size: int = 0, max_size: int = 2
) -> SearchStrategy[tuple[Any, ...]]:
    """A tuple of generated items."""
    return st.lists(strategy, min_size=min_size, max_size=max_size).map(tuple)


ident = st.from_regex(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,15}", fullmatch=True)
github_id = st.integers(min_value=1, max_value=10**10)
line_no = st.integers(min_value=1, max_value=10**6)
non_negative = st.integers(min_value=0, max_value=10**9)
unit_float = st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)
sha256 = st.text("0123456789abcdef", min_size=64, max_size=64)
commit_sha = st.text("0123456789abcdef", min_size=7, max_size=40)
evidence_id_text = st.from_regex(r"ev_[0-9a-f]{24}", fullmatch=True)
https_url = st.from_regex(r"https://[a-z]{1,10}\.com/[a-z0-9]{0,10}", fullmatch=True)
aware_datetime = st.datetimes(
    min_value=datetime(2000, 1, 1), max_value=datetime(2100, 1, 1), timezones=st.just(UTC)
)
repo_full_name = st.builds(
    lambda owner, name: f"{owner}/{name}",
    st.from_regex(r"[A-Za-z0-9-]{1,10}", fullmatch=True),
    st.from_regex(r"[A-Za-z0-9._-]{1,10}", fullmatch=True).filter(lambda n: n not in {".", ".."}),
)
rel_path = st.from_regex(r"[a-z]{1,6}(/[a-z]{1,6}){0,3}\.java", fullmatch=True)
failure_category = st.sampled_from(FailureCategory)
epistemic_status = st.sampled_from(EpistemicStatus)
support_level = st.sampled_from(SupportLevel)
citation_role = st.sampled_from(CitationRole)
agent_status = st.sampled_from(AgentStatus)
retrieval_status = st.sampled_from(RetrievalStatus)
doc_type = st.sampled_from(("doc", "incident"))


@composite
def ordered_lines(draw: DrawFn) -> tuple[int, int]:
    """A valid ``(start_line, end_line)`` pair."""
    start = draw(line_no)
    return start, start + draw(st.integers(min_value=0, max_value=500))


@composite
def ordered_datetimes(draw: DrawFn) -> tuple[datetime, datetime]:
    """Two aware datetimes with ``first <= second``."""
    first, second = sorted([draw(aware_datetime), draw(aware_datetime)])
    return first, second


# --------------------------------------------------------------------------- observability
error_infos = st.builds(
    obs.ErrorInfo,
    code=text(1, 30),
    message=text(0, 60),
    component=text(1, 30),
    retryable=st.booleans(),
)
step_records = st.builds(
    obs.StepRecord,
    name=text(1, 30),
    status=agent_status,
    started_at=aware_datetime,
    duration_ms=non_negative,
    job_ids=tuples_of(github_id),
    notes=tuples_of(text(0, 30)),
)


# --------------------------------------------------------------------------- evidence
@composite
def log_refs(draw: DrawFn) -> evidence.LogRef:
    start, end = draw(ordered_lines())
    return evidence.LogRef(
        run_id=draw(github_id),
        job_id=draw(github_id),
        step_name=draw(optional(text())),
        start_line=start,
        end_line=end,
        log_sha256=draw(sha256),
    )


@composite
def code_refs(draw: DrawFn) -> evidence.CodeRef:
    start, end = draw(ordered_lines())
    return evidence.CodeRef(
        repository=draw(repo_full_name),
        commit_sha=draw(commit_sha),
        path=draw(rel_path),
        start_line=start,
        end_line=end,
        symbol=draw(optional(text())),
    )


knowledge_refs = st.builds(
    evidence.KnowledgeRef,
    doc_id=text(1, 20),
    section=optional(text()),
    version=optional(text()),
)
evidence_references = st.one_of(log_refs(), code_refs(), knowledge_refs)


@composite
def evidence_items(draw: DrawFn) -> evidence.EvidenceItem:
    return evidence.EvidenceItem.create(
        reference=draw(evidence_references),
        content=draw(text(0, 60)),
        registered_by=draw(text(1, 20)),
        relevance=draw(optional(unit_float)),
    )


def citations(ids: Sequence[str] | None = None) -> SearchStrategy[evidence.Citation]:
    """Citations. With ``ids`` they reference only those evidence IDs."""
    id_strategy = evidence_id_text if ids is None else st.sampled_from(list(ids))
    return st.builds(
        evidence.Citation,
        evidence_id=id_strategy,
        role=citation_role,
        observed_excerpt=optional(text(1, 30)),
    )


def citation_tuples(
    ids: Sequence[str] | None = None, *, min_size: int = 0, max_size: int = 2
) -> SearchStrategy[tuple[evidence.Citation, ...]]:
    """Tuples of citations. Empty if ``ids`` is an empty sequence."""
    if ids is not None and not ids:
        return st.just(())
    return tuples_of(
        citations(ids), min_size=min_size if ids or ids is None else 0, max_size=max_size
    )


def supports_citation_tuples(
    ids: Sequence[str] | None = None,
) -> SearchStrategy[tuple[evidence.Citation, ...]]:
    """Citation tuples that contain at least one ``supports`` citation."""
    id_strategy = evidence_id_text if ids is None else st.sampled_from(list(ids))
    supports = st.builds(
        evidence.Citation,
        evidence_id=id_strategy,
        role=st.just(CitationRole.SUPPORTS),
        observed_excerpt=optional(text(1, 30)),
    )
    return st.builds(lambda first, rest: (first, *rest), supports, tuples_of(citations(ids)))


# --------------------------------------------------------------------------- retrieval
code_filters = st.builds(
    retrieval.CodeFilters,
    is_test=optional(st.booleans()),
    chunk_kinds=tuples_of(text(1, 10)),
    path_prefix=optional(text(1, 20)),
    repository=optional(repo_full_name),
    commit_sha=optional(commit_sha),
)
knowledge_filters = st.builds(
    retrieval.KnowledgeFilters,
    categories=tuples_of(failure_category),
    doc_types=tuples_of(doc_type),
)
retrieval_queries = st.builds(
    retrieval.RetrievalQuery,
    text=non_blank_text(40),
    top_k=st.integers(min_value=1, max_value=100),
    min_relevance=optional(unit_float),
    filters=optional(st.one_of(code_filters, knowledge_filters)),
    investigation_id=optional(text(1, 20)),
    purpose=optional(text(1, 30)),
)


@composite
def code_metadata(draw: DrawFn) -> retrieval.CodeResultMetadata:
    start, end = draw(ordered_lines())
    return retrieval.CodeResultMetadata(
        chunk_id=draw(text(1, 20)),
        repository=draw(repo_full_name),
        commit_sha=draw(commit_sha),
        path=draw(rel_path),
        language=draw(optional(text(1, 10))),
        chunk_kind=draw(text(1, 10)),
        class_name=draw(optional(text())),
        method_name=draw(optional(text())),
        signature=draw(optional(text())),
        start_line=start,
        end_line=end,
        is_test=draw(st.booleans()),
    )


knowledge_metadata = st.builds(
    retrieval.KnowledgeResultMetadata,
    doc_id=text(1, 20),
    title=optional(text()),
    category=optional(failure_category),
    doc_type=doc_type,
    section=optional(text()),
    source=optional(text()),
)


@composite
def retrieval_results(
    draw: DrawFn, source: SourceType | None = None, relevance: float | None = None, rank: int = 1
) -> retrieval.RetrievalResult:
    chosen = source or draw(st.sampled_from((SourceType.CODE, SourceType.KNOWLEDGE)))
    if chosen is SourceType.CODE:
        ref: Any = draw(code_refs())
        meta: Any = draw(code_metadata())
    else:
        ref = draw(knowledge_refs)
        meta = draw(knowledge_metadata)
    return retrieval.RetrievalResult(
        result_id=draw(text(1, 20)),
        source_type=chosen,
        content=draw(text(1, 60)),
        evidence_ref=ref,
        relevance=draw(unit_float) if relevance is None else relevance,
        rank=rank,
        metadata=meta,
    )


@composite
def applied_thresholds(draw: DrawFn) -> retrieval.AppliedThresholds:
    rel = draw(optional(unit_float))
    conf = draw(optional(unit_float))
    if rel is not None and conf is not None and conf < rel:
        rel, conf = conf, rel
    return retrieval.AppliedThresholds(
        top_k=draw(st.integers(min_value=1, max_value=100)), tau_rel=rel, tau_conf=conf
    )


@composite
def retrieval_responses(draw: DrawFn) -> retrieval.RetrievalResponse:
    source = draw(st.sampled_from((SourceType.CODE, SourceType.KNOWLEDGE)))
    query = draw(retrieval_queries.map(lambda q: q.model_copy(update={"top_k": 4})))
    omitted = draw(non_negative)
    if draw(st.booleans()):
        info = draw(error_infos)
        return retrieval.RetrievalResponse(
            status=RetrievalStatus.ERROR,
            query_echo=query,
            thresholds_applied=retrieval.AppliedThresholds(top_k=4),
            omitted_without_reference=omitted,
            error=info,
        )
    n = draw(st.integers(min_value=0, max_value=4))
    relevances = sorted(draw(st.lists(unit_float, min_size=n, max_size=n)), reverse=True)
    results = []
    for rank, rel in enumerate(relevances, start=1):
        results.append(draw(retrieval_results(source=source, relevance=rel, rank=rank)))
    results = _unique_result_ids(results)
    tau_rel = min(relevances) if relevances else draw(optional(unit_float))
    tau_rel = draw(st.sampled_from([None, tau_rel]))
    tau_conf = None if tau_rel is None else draw(st.floats(tau_rel, 1.0))
    status = RetrievalStatus.NO_RELEVANT_RESULTS
    if results:
        low = tau_conf is not None and results[0].relevance < tau_conf
        status = RetrievalStatus.LOW_CONFIDENCE if low else RetrievalStatus.SUCCESS
    return retrieval.RetrievalResponse(
        status=status,
        results=tuple(results),
        query_echo=query,
        embedding_model=draw(text(1, 20)),
        index_version=draw(text(1, 20)),
        thresholds_applied=retrieval.AppliedThresholds(top_k=4, tau_rel=tau_rel, tau_conf=tau_conf),
        omitted_without_reference=omitted,
    )


def _unique_result_ids(results: list[retrieval.RetrievalResult]) -> list[retrieval.RetrievalResult]:
    return [r.model_copy(update={"result_id": f"{r.result_id}-{i}"}) for i, r in enumerate(results)]


# --------------------------------------------------------------------------- pipeline
@composite
def repository_refs(draw: DrawFn) -> pipeline.RepositoryRef:
    return pipeline.RepositoryRef.parse(draw(repo_full_name))


@composite
def workflow_runs(draw: DrawFn, run_id: int | None = None) -> pipeline.WorkflowRun:
    created, updated = draw(ordered_datetimes())
    return pipeline.WorkflowRun(
        run_id=run_id if run_id is not None else draw(github_id),
        repository=draw(repository_refs()),
        workflow_name=draw(text(0, 20)),
        branch=draw(optional(text())),
        head_sha=draw(commit_sha),
        event=draw(text(1, 10)),
        status=draw(text(1, 10)),
        conclusion=draw(optional(text())),
        created_at=created,
        updated_at=updated,
        html_url=draw(https_url),
        run_attempt=draw(st.integers(min_value=1, max_value=10)),
    )


failed_steps = st.builds(
    pipeline.FailedStep, name=text(1, 20), number=st.integers(min_value=1, max_value=100)
)


job_steps = st.builds(
    pipeline.JobStep,
    name=text(1, 20),
    number=st.integers(min_value=1, max_value=100),
    status=text(1, 10),
    conclusion=optional(text(1, 10)),
)


@composite
def workflow_jobs(draw: DrawFn) -> pipeline.WorkflowJob:
    started, completed = draw(ordered_datetimes())
    has_times = draw(st.booleans())
    return pipeline.WorkflowJob(
        job_id=draw(github_id),
        run_id=draw(github_id),
        name=draw(text(1, 20)),
        status=draw(text(1, 10)),
        conclusion=draw(optional(st.sampled_from(("success", "failure", "cancelled", "skipped")))),
        started_at=started if has_times else None,
        completed_at=completed if has_times else None,
        steps=draw(tuples_of(job_steps)),
        html_url=draw(https_url),
    )


@composite
def failed_jobs(
    draw: DrawFn, job_id: int | None = None, run_id: int | None = None
) -> pipeline.FailedJob:
    started, completed = draw(ordered_datetimes())
    has_times = draw(st.booleans())
    return pipeline.FailedJob(
        job_id=job_id if job_id is not None else draw(github_id),
        run_id=run_id if run_id is not None else draw(github_id),
        name=draw(text(1, 20)),
        started_at=started if has_times else None,
        completed_at=completed if has_times else None,
        failed_steps=draw(tuples_of(failed_steps)),
        html_url=draw(https_url),
    )


@composite
def byte_ranges_within(draw: DrawFn, size: int) -> pipeline.ByteRange:
    start = draw(st.integers(min_value=0, max_value=size - 1))
    return pipeline.ByteRange(
        start=start, end=draw(st.integers(min_value=start + 1, max_value=size))
    )


@composite
def pipeline_logs(draw: DrawFn) -> pipeline.PipelineLog:
    truncated = draw(st.booleans())
    size = draw(st.integers(min_value=1, max_value=10**9))
    ranges = draw(tuples_of(byte_ranges_within(size), min_size=1)) if truncated else ()
    return pipeline.PipelineLog(
        run_id=draw(github_id),
        job_id=draw(github_id),
        storage_key=draw(text(1, 30)),
        sha256=draw(sha256),
        size_bytes=size,
        truncated=truncated,
        kept_ranges=ranges,
        fetched_at=draw(aware_datetime),
    )


missing_logs = st.builds(
    pipeline.MissingLog,
    job_id=github_id,
    reason=st.sampled_from(("expired", "unavailable", "empty", "error")),
    detail=optional(text(0, 30)),
)


@composite
def log_segments(
    draw: DrawFn,
    job_id: int | None = None,
    log_sha: str | None = None,
    run_id: int | None = None,
) -> pipeline.LogSegment:
    start, end = draw(ordered_lines())
    return pipeline.LogSegment.create(
        run_id=run_id if run_id is not None else draw(github_id),
        job_id=job_id if job_id is not None else draw(github_id),
        start_line=start,
        end_line=end,
        log_sha256=log_sha if log_sha is not None else draw(sha256),
        text=draw(text(1, 60)),
        kind=draw(st.sampled_from(("error", "stack_trace", "failure_message"))),
        step_name=draw(optional(text())),
        matched_rules=draw(tuples_of(text(1, 10))),
    )


@composite
def processed_logs(draw: DrawFn) -> pipeline.ProcessedLog:
    run_id, job_id, log_sha = draw(github_id), draw(github_id), draw(sha256)
    segments = draw(
        st.lists(
            log_segments(job_id=job_id, log_sha=log_sha, run_id=run_id),
            max_size=3,
            unique_by=lambda s: s.segment_id,
        )
    )
    # The index must contain both end lines of every segment, plus some other lines.
    needed = {line for s in segments for line in (s.start_line, s.end_line)}
    extra = set(draw(st.lists(line_no, max_size=5)))
    line_index = tuple(sorted(needed | extra))
    return pipeline.ProcessedLog(
        run_id=run_id,
        job_id=job_id,
        log_sha256=log_sha,
        status="ok" if segments else "no_segments",
        reason=draw(optional(text(0, 30))),
        line_count=len(line_index),
        line_index=line_index,
        segments=tuple(segments),
    )


category_candidates = st.builds(
    pipeline.CategoryCandidate,
    category=failure_category,
    evidence_ids=tuples_of(evidence_id_text),
)


@composite
def failure_classifications(
    draw: DrawFn, job_id: int | None = None
) -> pipeline.FailureClassification:
    outcome = draw(st.sampled_from(ClassificationOutcome))
    category = draw(failure_category) if outcome is ClassificationOutcome.CLASSIFIED else None
    candidates: tuple[pipeline.CategoryCandidate, ...] = ()
    if outcome is ClassificationOutcome.AMBIGUOUS:
        candidates = tuple(
            draw(
                st.lists(
                    category_candidates, min_size=2, max_size=3, unique_by=lambda c: c.category
                )
            )
        )
    elif outcome in {ClassificationOutcome.CLASSIFIED, ClassificationOutcome.UNSUPPORTED}:
        candidates = draw(tuples_of(category_candidates))
    return pipeline.FailureClassification(
        job_id=job_id if job_id is not None else draw(github_id),
        outcome=outcome,
        category=category,
        candidates=candidates,
        support_level=draw(support_level),
        rationale=draw(text(0, 40)),
        evidence_ids=tuple(draw(st.lists(evidence_id_text, max_size=2, unique=True))),
        method=draw(st.sampled_from(("rules", "rules+llm"))),
    )


stack_frames = st.builds(
    pipeline.StackFrame, file=optional(text()), line=optional(line_no), symbol=optional(text())
)
log_facts = st.builds(
    pipeline.LogFacts,
    exception_type=optional(text()),
    message=optional(text(1, 40)),
    failing_test=optional(text()),
    stack_frames=tuples_of(stack_frames),
    missing_artifact=optional(text()),
    missing_version=optional(text()),
    docker_instruction=optional(text()),
    docker_stage=optional(text()),
    variable_name=optional(text()),
)


# --------------------------------------------------------------------------- findings
def investigation_findings(
    *,
    source: SourceType | None = None,
    status: EpistemicStatus | None = None,
    job_id: int | None = None,
    ids: Sequence[str] | None = None,
) -> SearchStrategy[findings.InvestigationFinding]:
    """Findings, optionally pinned to a source, status, job and set of evidence IDs."""
    return st.builds(
        findings.InvestigationFinding,
        finding_id=ident,
        job_id=github_id if job_id is None else st.just(job_id),
        source=st.sampled_from(SourceType) if source is None else st.just(source),
        statement=text(1, 40),
        status=epistemic_status if status is None else st.just(status),
        citations=citation_tuples(ids),
        limitations=tuples_of(text(0, 20)),
        produced_by=text(1, 20),
    )


def finding_tuples(
    source: SourceType, ids: Sequence[str] | None = None
) -> SearchStrategy[tuple[findings.InvestigationFinding, ...]]:
    """Findings of one source with unique IDs."""
    return st.lists(
        investigation_findings(source=source, ids=ids), max_size=2, unique_by=lambda f: f.finding_id
    ).map(tuple)


@composite
def code_locations(draw: DrawFn) -> findings.CodeLocation:
    start, end = draw(ordered_lines())
    return findings.CodeLocation(
        evidence_id=draw(evidence_id_text),
        path=draw(rel_path),
        start_line=start,
        end_line=end,
        class_name=draw(optional(text())),
        method_name=draw(optional(text())),
        is_test=draw(st.booleans()),
        reason=draw(text(1, 30)),
    )


code_relationships = st.builds(
    findings.CodeRelationship,
    kind=st.sampled_from(("test_to_subject", "caller_to_callee")),
    from_symbol=text(1, 20),
    to_symbol=text(1, 20),
    citations=citation_tuples(),
)
location_mismatches = st.builds(
    findings.LocationMismatch,
    description=text(1, 30),
    path=optional(text()),
    line=optional(line_no),
    log_evidence_ids=tuples_of(evidence_id_text),
)
knowledge_items = st.builds(
    findings.KnowledgeItem,
    evidence_id=evidence_id_text,
    doc_id=text(1, 20),
    section=optional(text()),
    doc_type=doc_type,
    relevance=unit_float,
    excerpt=text(1, 40),
    stated_cause=optional(text()),
    stated_fix=optional(text()),
    stated_verification=optional(text()),
)
cause_groups = st.builds(
    findings.CauseGroup,
    group_id=ident,
    cause=text(1, 30),
    item_evidence_ids=tuples_of(evidence_id_text, min_size=1),
)
knowledge_conflicts = st.builds(
    findings.KnowledgeConflict,
    group_ids=st.lists(ident, min_size=2, max_size=2, unique=True).map(tuple),
    reason=text(1, 30),
)


@composite
def fix_recommendations(
    draw: DrawFn,
    *,
    status: EpistemicStatus | None = None,
    ids: Sequence[str] | None = None,
    with_support: bool = False,
    no_direct_evidence: bool | None = None,
) -> findings.FixRecommendation:
    """Fix recommendations (never ``confirmed_observation``).

    ``no_direct_evidence`` is only ever set on unverified recommendations without a ``supports``
    citation, as the contract requires.
    """
    chosen = status or draw(
        st.sampled_from(
            (EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS, EpistemicStatus.UNVERIFIED_POSSIBILITY)
        )
    )
    flag = draw(st.booleans()) if no_direct_evidence is None else no_direct_evidence
    flag = flag and chosen is EpistemicStatus.UNVERIFIED_POSSIBILITY
    if flag:
        cited = tuple(c for c in draw(citation_tuples(ids)) if c.role is not CitationRole.SUPPORTS)
    elif with_support:
        cited = draw(supports_citation_tuples(ids))
    else:
        cited = draw(citation_tuples(ids))
    return findings.FixRecommendation(
        recommendation_id=draw(ident),
        title=draw(text(1, 20)),
        description=draw(text(1, 30)),
        rationale=draw(text(1, 30)),
        status=chosen,
        citations=cited,
        verification_steps=draw(tuples_of(text(1, 30), min_size=1)),
        caveats=draw(tuples_of(text(0, 20))),
        addresses_root_cause_id=draw(optional(ident)),
        risk_notes=draw(tuples_of(text(0, 20))),
        no_direct_evidence=flag,
    )


def root_causes(
    *, status: EpistemicStatus | None = None, ids: Sequence[str] | None = None
) -> SearchStrategy[findings.RootCause]:
    """Root-cause candidates."""
    return st.builds(
        findings.RootCause,
        root_cause_id=ident,
        job_ids=tuples_of(github_id, min_size=1),
        statement=text(1, 40),
        status=epistemic_status if status is None else st.just(status),
        support_level=support_level,
        citations=citation_tuples(ids),
        distinguishing_evidence=tuples_of(text(0, 20)),
        conflict_group=optional(ident),
    )


insufficient_evidence = st.builds(
    findings.InsufficientEvidence, missing=tuples_of(text(1, 30), min_size=1)
)


@composite
def job_syntheses(
    draw: DrawFn, job_id: int | None = None, ids: Sequence[str] | None = None
) -> findings.JobSynthesis:
    insufficient = draw(st.booleans())
    status = EpistemicStatus.UNVERIFIED_POSSIBILITY if insufficient else None
    causes = draw(
        st.lists(
            root_causes(status=status, ids=ids), max_size=2, unique_by=lambda c: c.root_cause_id
        )
    )
    return findings.JobSynthesis(
        job_id=job_id if job_id is not None else draw(github_id),
        root_causes=tuple(causes),
        insufficient_evidence=draw(insufficient_evidence) if insufficient else None,
    )


cross_job_links = st.builds(
    findings.CrossJobLink,
    job_ids=tuples_of(github_id, min_size=2),
    reason=text(1, 30),
    evidence_ids=tuples_of(evidence_id_text, min_size=1),
)


@composite
def synthesis_outputs(draw: DrawFn) -> findings.SynthesisOutput:
    jobs = draw(st.lists(job_syntheses(), max_size=2, unique_by=lambda j: j.job_id))
    known = sorted({rc.root_cause_id for j in jobs for rc in j.root_causes})
    conflicts: tuple[findings.RootCauseConflict, ...] = ()
    if len(known) >= 2 and draw(st.booleans()):
        conflicts = (
            findings.RootCauseConflict(conflict_group=draw(ident), root_cause_ids=tuple(known[:2])),
        )
    return findings.SynthesisOutput(
        per_job=tuple(jobs),
        cross_job_links=draw(tuples_of(cross_job_links)),
        conflicts=conflicts,
        limitations=draw(tuples_of(text(0, 20))),
    )


# --------------------------------------------------------------------------- agents
@composite
def log_analysis_inputs(draw: DrawFn) -> agents.LogAnalysisInput:
    run = draw(workflow_runs())
    job = draw(failed_jobs(run_id=run.run_id))
    return agents.LogAnalysisInput(
        job=job,
        classification=draw(failure_classifications(job_id=job.job_id)),
        segments=tuple(draw(st.lists(log_segments(job_id=job.job_id), max_size=2))),
        run=run,
    )


log_analysis_outputs = st.builds(
    agents.LogAnalysisOutput,
    findings=finding_tuples(SourceType.LOG),
    extracted=log_facts,
    missing_information=tuples_of(text(0, 20)),
)


@composite
def code_investigation_inputs(draw: DrawFn) -> agents.CodeInvestigationInput:
    job = draw(failed_jobs())
    return agents.CodeInvestigationInput(
        job=job,
        classification=draw(failure_classifications(job_id=job.job_id)),
        log_output=draw(log_analysis_outputs),
        repository=draw(repository_refs()),
        commit_sha=draw(commit_sha),
    )


code_investigation_outputs = st.builds(
    agents.CodeInvestigationOutput,
    relevant_locations=tuples_of(code_locations()),
    relationships=tuples_of(code_relationships),
    findings=finding_tuples(SourceType.CODE),
    mismatches=tuples_of(location_mismatches),
    retrieval_status=retrieval_status,
)


@composite
def knowledge_retrieval_inputs(draw: DrawFn) -> agents.KnowledgeRetrievalInput:
    job = draw(failed_jobs())
    return agents.KnowledgeRetrievalInput(
        job=job,
        classification=draw(failure_classifications(job_id=job.job_id)),
        log_facts=draw(log_facts),
        log_findings_summary=draw(tuples_of(text(1, 30))),
    )


@composite
def knowledge_retrieval_outputs(draw: DrawFn) -> agents.KnowledgeRetrievalOutput:
    items = draw(st.lists(knowledge_items, max_size=3, unique_by=lambda i: i.evidence_id))
    item_ids = [i.evidence_id for i in items]
    groups: list[findings.CauseGroup] = []
    if item_ids:
        groups = draw(
            st.lists(
                st.builds(
                    findings.CauseGroup,
                    group_id=ident,
                    cause=text(1, 30),
                    item_evidence_ids=tuples_of(st.sampled_from(item_ids), min_size=1),
                ),
                max_size=2,
                unique_by=lambda g: g.group_id,
            )
        )
    conflicts: tuple[findings.KnowledgeConflict, ...] = ()
    if len(groups) == 2 and draw(st.booleans()):
        conflicts = (
            findings.KnowledgeConflict(
                group_ids=(groups[0].group_id, groups[1].group_id), reason=draw(text(1, 20))
            ),
        )
    return agents.KnowledgeRetrievalOutput(
        items=tuple(items),
        cause_groups=tuple(groups),
        conflicts=conflicts,
        findings=draw(finding_tuples(SourceType.KNOWLEDGE)),
        retrieval_status=draw(tuples_of(retrieval_status)),
    )


@composite
def fix_recommendation_inputs(draw: DrawFn) -> agents.FixRecommendationInput:
    view = draw(st.lists(evidence_items(), max_size=2, unique_by=lambda e: e.evidence_id))
    return agents.FixRecommendationInput(
        classification=draw(failure_classifications()),
        log_output=draw(optional(log_analysis_outputs)),
        code_output=draw(optional(code_investigation_outputs)),
        knowledge_output=draw(optional(knowledge_retrieval_outputs())),
        root_causes=draw(optional(synthesis_outputs())),
        evidence_view=tuple(view),
    )


@composite
def fix_recommendation_outputs(draw: DrawFn) -> agents.FixRecommendationOutput:
    backed = draw(
        st.lists(
            fix_recommendations(
                status=EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS, with_support=True
            ),
            max_size=2,
        )
    )
    unverified = draw(
        st.lists(
            fix_recommendations(
                status=EpistemicStatus.UNVERIFIED_POSSIBILITY, no_direct_evidence=True
            ),
            max_size=2,
        )
    )
    combined: list[findings.FixRecommendation] = []
    for index, rec in enumerate([*backed, *unverified]):
        combined.append(rec.model_copy(update={"recommendation_id": f"fix-{index}"}))
    backed_out = tuple(combined[: len(backed)])
    unverified_out = tuple(combined[len(backed) :])
    alternatives: tuple[findings.AlternativeGroup, ...] = ()
    if len(combined) >= 2 and draw(st.booleans()):
        alternatives = (
            findings.AlternativeGroup(
                group_id=draw(ident),
                recommendation_ids=(combined[0].recommendation_id, combined[1].recommendation_id),
                reason=draw(text(1, 20)),
            ),
        )
    insufficient = not backed_out and draw(st.booleans())
    return agents.FixRecommendationOutput(
        evidence_backed=backed_out,
        unverified=unverified_out,
        alternatives=alternatives,
        missing_inputs=tuple(
            draw(st.lists(st.sampled_from(agents.FIX_INPUT_NAMES), max_size=4, unique=True))
        ),
        insufficient_evidence=insufficient,
        evidence_needed=draw(tuples_of(text(1, 20), min_size=1 if insufficient else 0)),
    )


@composite
def synthesis_inputs(draw: DrawFn) -> SynthesisInput:
    job_id = draw(github_id)
    return SynthesisInput(
        job_id=job_id,
        classification=draw(failure_classifications(job_id=job_id)),
        log_output=draw(optional(log_analysis_outputs)),
        code_output=draw(optional(code_investigation_outputs)),
        knowledge_output=draw(optional(knowledge_retrieval_outputs())),
        evidence_view=tuple(
            draw(st.lists(evidence_items(), max_size=2, unique_by=lambda e: e.evidence_id))
        ),
    )


_PAYLOAD_INPUTS: tuple[SearchStrategy[Any], ...] = (
    log_analysis_inputs(),
    code_investigation_inputs(),
    knowledge_retrieval_inputs(),
    fix_recommendation_inputs(),
    synthesis_inputs(),
)
_PAYLOAD_OUTPUTS: tuple[SearchStrategy[Any], ...] = (
    log_analysis_outputs,
    code_investigation_outputs,
    knowledge_retrieval_outputs(),
    fix_recommendation_outputs(),
)


@composite
def agent_inputs(draw: DrawFn) -> Any:
    payload = draw(st.one_of(*_PAYLOAD_INPUTS))
    envelope: Any = agents.AgentInput[type(payload)]  # type: ignore[misc]
    return envelope(
        investigation_id=draw(text(1, 20)),
        job_id=draw(optional(github_id)),
        payload=payload,
        context_budget=draw(st.integers(min_value=1, max_value=100_000)),
    )


@composite
def agent_outputs(draw: DrawFn) -> Any:
    payload = draw(st.one_of(*_PAYLOAD_OUTPUTS))
    status = draw(agent_status)
    envelope: Any = agents.AgentOutput[type(payload)]  # type: ignore[misc]
    failed = status is AgentStatus.FAILED
    return envelope(
        agent=draw(text(1, 20)),
        status=status,
        payload=None if failed else payload,
        limitations=draw(tuples_of(text(0, 20))),
        missing_inputs=draw(tuples_of(text(1, 20))),
        error=draw(error_infos)
        if failed or (status is AgentStatus.DEGRADED and draw(st.booleans()))
        else None,
        model=draw(optional(text(1, 20))),
        prompt_version=draw(optional(text(1, 10))),
        duration_ms=draw(non_negative),
    )


# --------------------------------------------------------------------------- report
_STATUS_RANK = {
    EpistemicStatus.UNVERIFIED_POSSIBILITY: 0,
    EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS: 1,
    EpistemicStatus.CONFIRMED_OBSERVATION: 2,
}


@composite
def validation_entries(draw: DrawFn) -> report.ValidationEntry:
    original = draw(epistemic_status)
    lower = [s for s in EpistemicStatus if _STATUS_RANK[s] < _STATUS_RANK[original]]
    options: list[tuple[ValidationOutcome, EpistemicStatus | None]] = [
        (ValidationOutcome.ACCEPTED, original),
        (ValidationOutcome.UNSUPPORTED_CONCLUSION, None),
    ]
    options += [(ValidationOutcome.DOWNGRADED, s) for s in lower]
    if original is EpistemicStatus.UNVERIFIED_POSSIBILITY:
        options.append((ValidationOutcome.KEPT_UNVERIFIED, original))
    outcome, final = draw(st.sampled_from(options))
    return report.ValidationEntry(
        claim_id=draw(ident),
        claim_kind=draw(st.sampled_from(("finding", "root_cause", "fix_recommendation"))),
        outcome=outcome,
        reason=draw(text(0, 30)),
        original_status=original,
        final_status=final,
    )


@composite
def validation_summaries(draw: DrawFn) -> report.ValidationSummary:
    entries = draw(
        st.lists(validation_entries(), max_size=3, unique_by=lambda e: (e.claim_kind, e.claim_id))
    )
    return report.ValidationSummary.from_entries(tuple(entries))


validated_claims = st.builds(
    report.ValidatedClaims,
    findings=tuples_of(investigation_findings()),
    root_causes=tuples_of(root_causes()),
    fix_recommendations=tuples_of(fix_recommendations()),
)


@composite
def report_section(
    draw: DrawFn, key: report.ReportSectionKey, ids: Sequence[str] | None = None
) -> report.ReportSection:
    availability = draw(st.sampled_from(SectionAvailability))
    answered = availability is SectionAvailability.ANSWERED
    return report.ReportSection(
        key=key,
        question=report.SECTION_QUESTIONS[key],
        availability=availability,
        content=draw(non_blank_text(40)) if answered else draw(text(0, 20)),
        citations=draw(citation_tuples(ids)),
        missing=() if answered else draw(tuples_of(text(1, 20), min_size=1)),
    )


@composite
def report_sections(
    draw: DrawFn, ids: Sequence[str] | None = None
) -> tuple[report.ReportSection, ...]:
    return tuple(draw(report_section(key, ids)) for key in report.SECTION_ORDER)


@composite
def job_reports(
    draw: DrawFn, ids: Sequence[str] | None = None, job_id: int | None = None
) -> report.JobReport:
    job = draw(failed_jobs(job_id=job_id))

    def group(status: EpistemicStatus) -> SearchStrategy[tuple[findings.InvestigationFinding, ...]]:
        return tuples_of(investigation_findings(status=status, job_id=job.job_id, ids=ids))

    return report.JobReport(
        job=job,
        classification=draw(failure_classifications(job_id=job.job_id)),
        missing_log=draw(optional(missing_logs)),
        sections=draw(report_sections(ids)),
        confirmed_observations=draw(group(EpistemicStatus.CONFIRMED_OBSERVATION)),
        hypotheses=draw(group(EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS)),
        unverified_possibilities=draw(group(EpistemicStatus.UNVERIFIED_POSSIBILITY)),
        root_causes=draw(
            tuples_of(root_causes(status=EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS, ids=ids))
        ),
        possibilities_to_investigate=draw(
            tuples_of(root_causes(status=EpistemicStatus.UNVERIFIED_POSSIBILITY, ids=ids))
        ),
        insufficient_evidence=draw(optional(insufficient_evidence)),
        fixes_evidence_backed=draw(
            tuples_of(
                fix_recommendations(status=EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS, ids=ids)
            )
        ),
        fixes_unverified=draw(
            tuples_of(fix_recommendations(status=EpistemicStatus.UNVERIFIED_POSSIBILITY, ids=ids))
        ),
    )


@composite
def run_summaries(draw: DrawFn) -> report.RunSummary:
    failed = draw(st.integers(min_value=0, max_value=10))
    return report.RunSummary(
        summary=draw(text(0, 40)),
        failed_job_count=failed,
        investigated_job_count=draw(st.integers(min_value=0, max_value=failed)),
        cross_job_links=draw(tuples_of(cross_job_links)),
    )


@composite
def investigation_reports(draw: DrawFn) -> report.InvestigationReport:
    items = draw(st.lists(evidence_items(), max_size=3, unique_by=lambda e: e.evidence_id))
    ids = [e.evidence_id for e in items]
    jobs = draw(st.lists(job_reports(ids), max_size=2, unique_by=lambda j: j.job.job_id))
    components = draw(tuples_of(text(1, 20)))
    return report.InvestigationReport(
        investigation_id=draw(text(1, 20)),
        generated_at=draw(aware_datetime),
        run=draw(workflow_runs()),
        jobs=tuple(jobs),
        run_summary=draw(run_summaries()),
        sections=draw(report_sections(ids)),
        partial=True if components else draw(st.booleans()),
        failed_components=components,
        validation_summary=draw(validation_summaries()),
        evidence=tuple(items),
        limits_applied=draw(tuples_of(text(0, 20))),
    )


investigation_requests = st.builds(
    report.InvestigationRequest, repository=repository_refs(), run_id=github_id
)


@composite
def investigation_states(draw: DrawFn) -> report.InvestigationState:
    items = draw(st.lists(evidence_items(), max_size=2, unique_by=lambda e: e.evidence_id))
    job_id = draw(github_id)
    log_out = agents.AgentOutput[agents.LogAnalysisOutput](
        agent="log_analysis", status=AgentStatus.OK, payload=draw(log_analysis_outputs)
    )
    return report.InvestigationState(
        investigation_id=draw(text(1, 20)),
        request=draw(investigation_requests),
        status=draw(st.sampled_from(InvestigationStatus)),
        run=draw(optional(workflow_runs())),
        jobs={job_id: draw(failed_jobs(job_id=job_id))},
        logs=draw(st.dictionaries(github_id, pipeline_logs(), max_size=1)),
        missing_logs=draw(tuples_of(missing_logs)),
        processed=draw(st.dictionaries(github_id, processed_logs(), max_size=1)),
        classifications={job_id: draw(failure_classifications(job_id=job_id))},
        log_analysis={job_id: log_out},
        synthesis=draw(optional(synthesis_outputs())),
        validated=draw(optional(validated_claims)),
        validation_summary=draw(optional(validation_summaries())),
        report=draw(optional(investigation_reports())),
        evidence={e.evidence_id: e for e in items},
        step_records=draw(tuples_of(step_records)),
        errors=draw(tuples_of(error_infos)),
        step_count=draw(non_negative),
    )


# --------------------------------------------------------------------------- protocols and testing
source_file_infos = st.builds(protocols.SourceFileInfo, path=text(1, 30), size_bytes=non_negative)


@composite
def code_lookup_queries(draw: DrawFn) -> protocols.CodeLookupQuery:
    return protocols.CodeLookupQuery(
        repository=draw(repository_refs()),
        commit_sha=draw(commit_sha),
        class_name=draw(text(1, 20)),
        method_name=draw(optional(text(1, 20))),
        path=draw(optional(rel_path)),
        top_k=draw(st.integers(min_value=1, max_value=100)),
    )


index_build_results = st.builds(
    protocols.IndexBuildResult,
    repository=repository_refs(),
    commit_sha=commit_sha,
    index_version=text(1, 20),
    embedding_model=text(1, 20),
    chunk_count=non_negative,
    built=st.booleans(),
    skipped_files=tuples_of(text(1, 20)),
)


@composite
def corpus_entries(draw: DrawFn, source: SourceType | None = None) -> CorpusEntry:
    chosen = source or draw(st.sampled_from((SourceType.CODE, SourceType.KNOWLEDGE)))
    if chosen is SourceType.CODE:
        ref: Any = draw(optional(code_refs()))
        meta: Any = draw(code_metadata())
    else:
        ref = draw(optional(knowledge_refs))
        meta = draw(knowledge_metadata)
    return CorpusEntry(
        entry_id=draw(text(1, 20)), content=draw(text(1, 60)), evidence_ref=ref, metadata=meta
    )


# --------------------------------------------------------------------------- registry
def contract_strategies() -> dict[type[ContractModel], SearchStrategy[Any]]:
    """Every contract model class mapped to a strategy that builds valid instances."""
    return {
        obs.ErrorInfo: error_infos,
        obs.StepRecord: step_records,
        evidence.LogRef: log_refs(),
        evidence.CodeRef: code_refs(),
        evidence.KnowledgeRef: knowledge_refs,
        evidence.EvidenceItem: evidence_items(),
        evidence.Citation: citations(),
        retrieval.CodeFilters: code_filters,
        retrieval.KnowledgeFilters: knowledge_filters,
        retrieval.RetrievalQuery: retrieval_queries,
        retrieval.CodeResultMetadata: code_metadata(),
        retrieval.KnowledgeResultMetadata: knowledge_metadata,
        retrieval.RetrievalResult: retrieval_results(),
        retrieval.AppliedThresholds: applied_thresholds(),
        retrieval.RetrievalResponse: retrieval_responses(),
        pipeline.RepositoryRef: repository_refs(),
        pipeline.WorkflowRun: workflow_runs(),
        pipeline.FailedStep: failed_steps,
        pipeline.FailedJob: failed_jobs(),
        pipeline.WorkflowJob: workflow_jobs(),
        pipeline.JobStep: job_steps,
        pipeline.ByteRange: byte_ranges_within(1000),
        pipeline.PipelineLog: pipeline_logs(),
        pipeline.MissingLog: missing_logs,
        pipeline.LogSegment: log_segments(),
        pipeline.ProcessedLog: processed_logs(),
        pipeline.CategoryCandidate: category_candidates,
        pipeline.FailureClassification: failure_classifications(),
        pipeline.StackFrame: stack_frames,
        pipeline.LogFacts: log_facts,
        findings.InvestigationFinding: investigation_findings(),
        findings.CodeLocation: code_locations(),
        findings.CodeRelationship: code_relationships,
        findings.LocationMismatch: location_mismatches,
        findings.KnowledgeItem: knowledge_items,
        findings.CauseGroup: cause_groups,
        findings.KnowledgeConflict: knowledge_conflicts,
        findings.FixRecommendation: fix_recommendations(),
        findings.AlternativeGroup: st.builds(
            findings.AlternativeGroup,
            group_id=ident,
            recommendation_ids=st.lists(ident, min_size=2, max_size=3).map(tuple),
            reason=text(1, 20),
        ),
        findings.RootCause: root_causes(),
        findings.InsufficientEvidence: insufficient_evidence,
        findings.JobSynthesis: job_syntheses(),
        findings.CrossJobLink: cross_job_links,
        findings.RootCauseConflict: st.builds(
            findings.RootCauseConflict,
            conflict_group=ident,
            root_cause_ids=st.lists(ident, min_size=2, max_size=3).map(tuple),
        ),
        findings.SynthesisOutput: synthesis_outputs(),
        agents.AgentInput: agent_inputs(),
        agents.AgentOutput: agent_outputs(),
        agents.LogAnalysisInput: log_analysis_inputs(),
        agents.LogAnalysisOutput: log_analysis_outputs,
        agents.CodeInvestigationInput: code_investigation_inputs(),
        agents.CodeInvestigationOutput: code_investigation_outputs,
        agents.KnowledgeRetrievalInput: knowledge_retrieval_inputs(),
        agents.KnowledgeRetrievalOutput: knowledge_retrieval_outputs(),
        agents.FixRecommendationInput: fix_recommendation_inputs(),
        agents.FixRecommendationOutput: fix_recommendation_outputs(),
        SynthesisInput: synthesis_inputs(),
        report.ValidationEntry: validation_entries(),
        report.ValidationSummary: validation_summaries(),
        report.ValidatedClaims: validated_claims,
        report.ReportSection: report_section(report.ReportSectionKey.WHAT_FAILED),
        report.JobReport: job_reports(),
        report.RunSummary: run_summaries(),
        report.InvestigationReport: investigation_reports(),
        report.InvestigationRequest: investigation_requests,
        report.InvestigationState: investigation_states(),
        protocols.SourceFileInfo: source_file_infos,
        protocols.CodeLookupQuery: code_lookup_queries(),
        protocols.IndexBuildResult: index_build_results,
        CorpusEntry: corpus_entries(),
    }
