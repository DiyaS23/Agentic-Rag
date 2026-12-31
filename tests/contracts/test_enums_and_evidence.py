"""Unit tests for enumerations, the schema version and the evidence contracts (tasks 2.1, 2.2)."""

from __future__ import annotations

import hashlib

import pytest
from pydantic import ValidationError

from buildsage.contracts import enums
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
from buildsage.contracts.evidence import (
    Citation,
    CodeRef,
    EvidenceItem,
    KnowledgeRef,
    LogRef,
    derive_evidence_id,
)
from buildsage.contracts.version import SCHEMA_VERSION

SHA = "ab" * 32


@pytest.mark.parametrize(
    ("enum", "values"),
    [
        (
            FailureCategory,
            {
                "compilation_build",
                "unit_test",
                "missing_dependency",
                "docker_build",
                "config_env",
            },
        ),
        (
            ClassificationOutcome,
            {"classified", "ambiguous", "unsupported", "unclassified"},
        ),
        (
            EpistemicStatus,
            {"confirmed_observation", "evidence_supported_hypothesis", "unverified_possibility"},
        ),
        (
            ValidationOutcome,
            {"accepted", "downgraded", "kept_unverified", "unsupported_conclusion"},
        ),
        (CitationRole, {"supports", "contradicts", "context"}),
        (SourceType, {"log", "code", "knowledge"}),
        (
            RetrievalStatus,
            {"success", "no_relevant_results", "low_confidence", "error"},
        ),
        (SupportLevel, {"strong", "moderate", "weak", "none"}),
        (AgentStatus, {"ok", "degraded", "failed"}),
        (
            InvestigationStatus,
            {"queued", "running", "completed", "completed_partial", "failed"},
        ),
        (
            SectionAvailability,
            {"answered", "insufficient_evidence", "unavailable_due_to_failure"},
        ),
    ],
)
def test_enum_values_match_the_design_table(enum: type, values: set[str]) -> None:
    assert {member.value for member in enum} == values


def test_failure_category_has_exactly_five_members() -> None:
    assert len(FailureCategory) == 5


def test_unsupported_conclusion_is_not_an_epistemic_status() -> None:
    assert "unsupported_conclusion" not in {s.value for s in EpistemicStatus}
    assert ValidationOutcome.UNSUPPORTED_CONCLUSION.value == "unsupported_conclusion"


def test_every_enum_is_exported_by_the_module() -> None:
    names = {
        "FailureCategory",
        "ClassificationOutcome",
        "EpistemicStatus",
        "ValidationOutcome",
        "CitationRole",
        "SourceType",
        "RetrievalStatus",
        "SupportLevel",
        "AgentStatus",
        "InvestigationStatus",
        "SectionAvailability",
    }
    assert names <= set(dir(enums))


def test_schema_version() -> None:
    assert SCHEMA_VERSION == "1.1"


# --------------------------------------------------------------------------- evidence
def _log_ref(**kw: object) -> LogRef:
    values = {
        "run_id": 1,
        "job_id": 7,
        "step_name": "test",
        "start_line": 3,
        "end_line": 5,
        "log_sha256": SHA,
    }
    return LogRef(**{**values, **kw})  # type: ignore[arg-type]


def test_the_same_reference_gives_the_same_id() -> None:
    assert derive_evidence_id(_log_ref()) == derive_evidence_id(_log_ref())
    assert derive_evidence_id(_log_ref()).startswith("ev_")
    assert len(derive_evidence_id(_log_ref())) == 27


def test_different_references_give_different_ids() -> None:
    refs = [
        _log_ref(),
        _log_ref(start_line=4),
        _log_ref(end_line=6),
        _log_ref(job_id=8),
        _log_ref(run_id=2),
        _log_ref(step_name="other"),
        _log_ref(log_sha256="cd" * 32),
        CodeRef(
            repository="acme/app",
            commit_sha="abcdef1",
            path="a/B.java",
            start_line=1,
            end_line=2,
        ),
        CodeRef(
            repository="acme/app",
            commit_sha="abcdef1",
            path="a/C.java",
            start_line=1,
            end_line=2,
        ),
        KnowledgeRef(doc_id="d1", section="s"),
        KnowledgeRef(doc_id="d1", section="t"),
        KnowledgeRef(doc_id="d2"),
    ]
    ids = {derive_evidence_id(r) for r in refs}
    assert len(ids) == len(refs)


def test_a_log_and_a_knowledge_reference_never_share_an_id_even_with_similar_fields() -> None:
    assert derive_evidence_id(KnowledgeRef(doc_id="7")) != derive_evidence_id(_log_ref(job_id=7))


def test_evidence_id_is_pinned_so_it_cannot_drift_silently() -> None:
    """If this changes, stored evidence IDs change: bump SCHEMA_VERSION and add a migration note."""
    assert derive_evidence_id(KnowledgeRef(doc_id="kb-1", section="Causes", version="1")) == (
        "ev_"
        + hashlib.sha256(
            b'{"doc_id":"kb-1","kind":"knowledge","section":"Causes","version":"1"}'
        ).hexdigest()[:24]
    )


def test_models_are_frozen_and_forbid_extra_fields() -> None:
    ref = _log_ref()
    with pytest.raises(ValidationError, match="frozen"):
        ref.job_id = 9  # type: ignore[misc]
    with pytest.raises(ValidationError, match="extra"):
        LogRef(**{**ref.model_dump(), "unexpected": 1})
    item = EvidenceItem.create(reference=ref, content="x", registered_by="t")
    with pytest.raises(ValidationError, match="frozen"):
        item.content = "y"  # type: ignore[misc]
    with pytest.raises(ValidationError, match="extra"):
        Citation(evidence_id=item.evidence_id, role=CitationRole.SUPPORTS, extra=1)  # type: ignore[call-arg]


def test_line_ranges_must_be_ordered() -> None:
    with pytest.raises(ValidationError, match="end_line"):
        _log_ref(start_line=5, end_line=4)


@pytest.mark.parametrize("path", ["/etc/passwd", "../x.java", "a/../../x", "a\\b.java", ""])
def test_code_reference_rejects_unsafe_paths(path: str) -> None:
    with pytest.raises(ValidationError):
        CodeRef(repository="acme/app", commit_sha="abcdef1", path=path, start_line=1, end_line=1)


@pytest.mark.parametrize("repo", ["noslash", "a/b/c", "-/..", "a/", "/b", "o w/n", "x/.."])
def test_code_reference_rejects_bad_repositories(repo: str) -> None:
    with pytest.raises(ValidationError):
        CodeRef(repository=repo, commit_sha="abcdef1", path="a.java", start_line=1, end_line=1)


def test_tagged_union_selects_the_right_type() -> None:
    items = [
        EvidenceItem.create(reference=_log_ref(), content="a", registered_by="t"),
        EvidenceItem.create(reference=KnowledgeRef(doc_id="d"), content="b", registered_by="t"),
    ]
    for item in items:
        restored = EvidenceItem.model_validate_json(item.model_dump_json())
        assert type(restored.reference) is type(item.reference)
    assert [i.source_type for i in items] == [SourceType.LOG, SourceType.KNOWLEDGE]


def test_evidence_item_rejects_inconsistent_derived_fields() -> None:
    good = EvidenceItem.create(reference=_log_ref(), content="hello", registered_by="t")
    data = good.model_dump()
    for field, value in (
        ("evidence_id", "ev_" + "0" * 24),
        ("source_type", SourceType.CODE),
        ("content_hash", "0" * 64),
    ):
        with pytest.raises(ValidationError):
            EvidenceItem(**{**data, field: value})


def test_relevance_is_bounded() -> None:
    with pytest.raises(ValidationError):
        EvidenceItem.create(reference=_log_ref(), content="x", registered_by="t", relevance=1.5)


def test_citation_requires_a_well_formed_evidence_id() -> None:
    with pytest.raises(ValidationError):
        Citation(evidence_id="not-an-id", role=CitationRole.SUPPORTS)
    assert (
        Citation(evidence_id="ev_" + "a" * 24, role=CitationRole.CONTEXT).observed_excerpt is None
    )
