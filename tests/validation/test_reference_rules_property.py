"""Property 19: evidence validator reference rules.

Feature: buildsage, Property 19: Evidence validator reference rules

**Validates: Requirements 16.3, 16.4, 16.5, 16.6, 16.14**

The oracle below restates the documented rules independently of ``validator.py``. It works on plain
tuples, so it shares no code with the implementation.
"""

from __future__ import annotations

from dataclasses import dataclass

from hypothesis import given
from hypothesis import strategies as st

from buildsage.contracts.enums import (
    CitationRole,
    EpistemicStatus,
    SourceType,
    SupportLevel,
    ValidationOutcome,
)
from buildsage.contracts.evidence import Citation, EvidenceItem, KnowledgeRef
from buildsage.contracts.findings import FixRecommendation, InvestigationFinding, RootCause
from buildsage.contracts.report import ValidatedClaims
from buildsage.validation import EvidenceRegistry, validate

CO = EpistemicStatus.CONFIRMED_OBSERVATION
ESH = EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS
UP = EpistemicStatus.UNVERIFIED_POSSIBILITY
_RANK = {UP: 0, ESH: 1, CO: 2}

_UNKNOWN_IDS = tuple("ev_" + c * 24 for c in "abc")
_ROLES = (CitationRole.SUPPORTS, CitationRole.CONTEXT, CitationRole.CONTRADICTS)


def _content(i: int) -> str:
    return f"alpha beta gamma delta {i}"


def _items(count: int) -> tuple[EvidenceItem, ...]:
    return tuple(
        EvidenceItem.create(
            reference=KnowledgeRef(doc_id=f"doc-{i}", section="s", version="1"),
            content=_content(i),
            registered_by="test",
        )
        for i in range(count)
    )


@dataclass(frozen=True)
class _Cite:
    """A citation in the oracle's terms: ``target`` is a known index or an unknown ID."""

    target: int | str
    role: CitationRole
    excerpt: str  # "good" (contained), "bad" (absent) or "none"


@st.composite
def _cites(draw: st.DrawFn, known: int) -> tuple[_Cite, ...]:
    target = st.one_of(st.integers(0, known - 1), st.sampled_from(_UNKNOWN_IDS))
    cite = st.builds(
        _Cite, target, st.sampled_from(_ROLES), st.sampled_from(("good", "bad", "none"))
    )
    # Bias towards valid citations so that all outcomes are reached often.
    valid = st.builds(
        _Cite, st.integers(0, known - 1), st.sampled_from(_ROLES), st.sampled_from(("good", "bad"))
    )
    return tuple(draw(st.lists(st.one_of(valid, valid, cite), max_size=4)))


def _citation(c: _Cite, items: tuple[EvidenceItem, ...]) -> Citation:
    if isinstance(c.target, int):
        evidence_id, own = items[c.target].evidence_id, _content(c.target)
    else:
        evidence_id, own = c.target, ""
    excerpt = {"good": "alpha beta" if own else "alpha", "bad": "zzz not there", "none": None}[
        c.excerpt
    ]
    return Citation(evidence_id=evidence_id, role=c.role, observed_excerpt=excerpt)


def _oracle(
    status: EpistemicStatus, cites: tuple[_Cite, ...]
) -> tuple[ValidationOutcome, EpistemicStatus | None]:
    if any(isinstance(c.target, str) for c in cites):
        return ValidationOutcome.UNSUPPORTED_CONCLUSION, None
    supports = [c for c in cites if c.role is CitationRole.SUPPORTS]
    if status is UP:
        return ValidationOutcome.KEPT_UNVERIFIED, UP
    if not supports:
        return ValidationOutcome.UNSUPPORTED_CONCLUSION, None
    if status is CO and not any(c.excerpt == "good" for c in supports):
        return ValidationOutcome.DOWNGRADED, ESH
    return ValidationOutcome.ACCEPTED, status


@st.composite
def _scenario(draw: st.DrawFn):
    known = draw(st.integers(1, 4))
    statuses = st.sampled_from((CO, ESH, UP))
    claim = st.tuples(statuses, _cites(known))
    rec_claim = st.tuples(st.sampled_from((ESH, UP)), _cites(known))
    return (
        known,
        draw(st.lists(claim, max_size=5)),
        draw(st.lists(claim, max_size=4)),
        draw(st.lists(rec_claim, max_size=4)),
    )


@given(_scenario())
def test_reference_rules(scenario) -> None:
    known, findings, causes, recs = scenario
    items = _items(known)
    registry, _ = EvidenceRegistry.from_items(items)
    claims = ValidatedClaims(
        findings=tuple(
            InvestigationFinding(
                finding_id=f"f{i}",
                job_id=1,
                source=SourceType.LOG,
                statement="s",
                status=status,
                citations=tuple(_citation(c, items) for c in cites),
                produced_by="t",
            )
            for i, (status, cites) in enumerate(findings)
        ),
        root_causes=tuple(
            RootCause(
                root_cause_id=f"rc{i}",
                job_ids=(1,),
                statement="s",
                status=status,
                support_level=SupportLevel.MODERATE,
                citations=tuple(_citation(c, items) for c in cites),
            )
            for i, (status, cites) in enumerate(causes)
        ),
        fix_recommendations=tuple(
            FixRecommendation(
                recommendation_id=f"fx{i}",
                title="t",
                description="d",
                rationale="r",
                status=status,
                citations=tuple(_citation(c, items) for c in cites),
                verification_steps=("v",),
            )
            for i, (status, cites) in enumerate(recs)
        ),
    )

    result = validate(claims, registry)

    expected = {}
    for kind, prefix, group in (
        ("finding", "f", findings),
        ("root_cause", "rc", causes),
        ("fix_recommendation", "fx", recs),
    ):
        for i, (status, cites) in enumerate(group):
            expected[(kind, f"{prefix}{i}")] = (status, *_oracle(status, cites))

    # One summary entry per input claim: no claim is missing, none is listed twice.
    keys = [(e.claim_kind, e.claim_id) for e in result.summary.entries]
    assert len(keys) == len(set(keys)) == len(expected)
    assert set(keys) == set(expected)

    kept_ids: dict[str, dict[str, EpistemicStatus]] = {
        "finding": {c.finding_id: c.status for c in result.claims.findings},
        "root_cause": {c.root_cause_id: c.status for c in result.claims.root_causes},
        "fix_recommendation": {
            c.recommendation_id: c.status for c in result.claims.fix_recommendations
        },
    }
    for entry in result.summary.entries:
        original, outcome, final = expected[(entry.claim_kind, entry.claim_id)]
        assert entry.outcome is outcome
        assert entry.original_status is original
        assert entry.final_status is final
        surviving = kept_ids[entry.claim_kind]
        if final is None:  # unknown IDs and missing support: excluded
            assert entry.claim_id not in surviving
        else:  # unverified possibilities are kept; statuses only go down
            assert surviving[entry.claim_id] is final
            assert _RANK[final] <= _RANK[original]
    assert sum(len(v) for v in kept_ids.values()) == sum(
        1 for _, _, f in expected.values() if f is not None
    )

    # Counts in the summary match the oracle.
    for outcome, count in (
        (ValidationOutcome.ACCEPTED, result.summary.accepted),
        (ValidationOutcome.DOWNGRADED, result.summary.downgraded),
        (ValidationOutcome.KEPT_UNVERIFIED, result.summary.kept_unverified),
        (ValidationOutcome.UNSUPPORTED_CONCLUSION, result.summary.unsupported_conclusion),
    ):
        assert count == sum(1 for _, o, _ in expected.values() if o is outcome)
