"""Deterministic evidence validator (FR-16.3 to 16.8, 16.14 to 16.16).

:func:`validate` is a pure function of the claims and the registry. It never calls the LLM, does
no I/O and does not log. Summary reasons name evidence IDs and statuses, never evidence content.

Each claim (finding, root cause, fix recommendation) goes through the design steps in order:

1. **Reference existence.** A citation (any role) to an ID not in the registry excludes the claim
   as ``unsupported_conclusion``. This applies to every status, including an
   ``unverified_possibility`` (TS-39).
2. **Missing support.** ``confirmed_observation`` or ``evidence_supported_hypothesis`` without a
   ``supports`` citation is excluded as ``unsupported_conclusion``.
3. **Excerpt check.** A ``confirmed_observation`` needs a ``supports`` citation whose
   ``observed_excerpt`` occurs in the cited evidence content. Both sides are normalized by
   collapsing every whitespace run to one space and trimming. Matching is otherwise exact
   (case-sensitive). Without such a citation the claim is lowered to
   ``evidence_supported_hypothesis``.
4. **Unverified possibilities.** An ``unverified_possibility`` that passed step 1 is kept
   (``kept_unverified``), with or without citations. Step-3 style caps that lower a claim to
   ``unverified_possibility`` end as ``downgraded``.
5. **Monotonicity.** The final status is the minimum of the original status and every cap
   applied. Nothing raises a status.
6. **Dependent claims.** A fix recommendation whose ``addresses_root_cause_id`` names a root
   cause that was excluded in the same run loses that link (set to ``None``).
7. **Root-cause guard.** A root cause whose final status is ``unverified_possibility`` is never a
   cause: its ``support_level`` is set to ``none`` and it stays in ``root_causes`` with the
   ``unverified_possibility`` status, which is how the report generator routes it to
   "possibilities to investigate" (``ValidatedClaims`` has no separate field for them). A root
   cause of a job that has insufficient evidence (``insufficient_job_ids``) is capped at
   ``unverified_possibility``.

Additional caps: a fix recommendation is never ``confirmed_observation``, so it is capped at
``evidence_supported_hypothesis``. A recommendation that ends as ``unverified_possibility`` without
a ``supports`` citation gets ``no_direct_evidence=True`` (a label, not a status).

Code locations are checked with ``CodeInvestigationOutput.location_problems``. A location that has
a problem is dropped from the returned output, and the problem is listed in
``ValidationResult.location_problems``. Locations are not claims (no ID, no kind), so they do not
appear in the ``ValidationSummary``.

The summary has one entry per claim: ``accepted``, ``downgraded``, ``kept_unverified`` or
``unsupported_conclusion``. Excluded claims are absent from the returned claims. Output order
follows input order.

Design and contract notes:

* Design step 6 adds "if it then has no supports citation, it moves to unverified". Step 2 has
  already excluded every ``evidence_supported_hypothesis`` recommendation without a ``supports``
  citation and removing the link never removes a citation, so that branch cannot occur and is not
  implemented.
* The task text says unknown IDs are "removed from citations". Requirement 16.4 and TS-39 say the
  claim is excluded, so the claim is excluded.
* A recommendation with status ``unverified_possibility`` that keeps a ``supports`` citation
  cannot be placed in the ``FixRecommendationOutput`` ``unverified`` group (``no_direct_evidence``
  forbids ``supports``). The validator changes the role of each such citation to ``context``,
  sets ``no_direct_evidence=True`` and notes the change in the entry reason. The status is not
  raised and the outcome stays ``kept_unverified``.
* Claim IDs should be unique per claim kind. ``ValidationSummary`` allows one entry per
  ``(kind, id)``, so the first occurrence in input order is validated normally and every later
  occurrence is excluded. Each excluded duplicate is listed in ``ValidationResult.duplicates``
  (it has no summary entry). Nothing is raised for duplicates.
* Rewrites that are not status changes (link removal, ``support_level`` forced to ``none``,
  ``no_direct_evidence`` added, citation role change) are named in the entry ``reason``.
* Relationships of a code output that cite an unknown evidence ID are dropped and listed in
  ``ValidationResult.location_problems`` (FR-16.3).
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from typing import Final

from buildsage.contracts.agents import CodeInvestigationOutput
from buildsage.contracts.enums import (
    CitationRole,
    EpistemicStatus,
    SupportLevel,
    ValidationOutcome,
)
from buildsage.contracts.evidence import Citation, CodeRef, EvidenceItem
from buildsage.contracts.findings import FixRecommendation, InvestigationFinding, RootCause
from buildsage.contracts.report import ValidatedClaims, ValidationEntry, ValidationSummary

_RANK: Final[Mapping[EpistemicStatus, int]] = {
    EpistemicStatus.UNVERIFIED_POSSIBILITY: 0,
    EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS: 1,
    EpistemicStatus.CONFIRMED_OBSERVATION: 2,
}
_MAX_LISTED_IDS: Final = 5


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """Result of :func:`validate`.

    Attributes:
        claims: Claims that survived, with final statuses. Excluded claims are absent.
        summary: One entry per input claim.
        code_outputs: The code outputs with invalid locations dropped, in input order.
        location_problems: One message per dropped location or relationship, prefixed
            ``code_output <n>:``.
        duplicates: One message per claim excluded because its ID repeats an earlier claim of the
            same kind. The first occurrence is validated and appears in the summary.
    """

    claims: ValidatedClaims
    summary: ValidationSummary
    code_outputs: tuple[CodeInvestigationOutput, ...] = ()
    location_problems: tuple[str, ...] = ()
    duplicates: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class _Decision:
    final: EpistemicStatus | None
    outcome: ValidationOutcome
    reason: str


def normalize_excerpt(text: str) -> str:
    """Collapse every whitespace run to one space and trim both ends."""
    return " ".join(text.split())


def excerpt_is_contained(excerpt: str | None, content: str) -> bool:
    """Whether ``excerpt`` occurs in ``content`` after whitespace normalization."""
    if excerpt is None:
        return False
    needle = normalize_excerpt(excerpt)
    return bool(needle) and needle in normalize_excerpt(content)


def _lower(a: EpistemicStatus, b: EpistemicStatus) -> EpistemicStatus:
    return a if _RANK[a] <= _RANK[b] else b


def _ids(values: Iterable[str]) -> str:
    ordered = sorted(set(values))
    shown = ", ".join(ordered[:_MAX_LISTED_IDS])
    extra = len(ordered) - _MAX_LISTED_IDS
    return shown if extra <= 0 else f"{shown} and {extra} more"


def _assess(
    status: EpistemicStatus,
    citations: tuple[Citation, ...],
    registry: Mapping[str, EvidenceItem],
    *,
    max_status: EpistemicStatus = EpistemicStatus.CONFIRMED_OBSERVATION,
    cap_reason: str = "",
) -> _Decision:
    """Apply steps 1 to 5 to one claim's status and citations."""
    unknown = [c.evidence_id for c in citations if c.evidence_id not in registry]
    if unknown:  # step 1
        return _Decision(
            None,
            ValidationOutcome.UNSUPPORTED_CONCLUSION,
            f"cites non-existent evidence: {_ids(unknown)}",
        )
    supports = [c for c in citations if c.role is CitationRole.SUPPORTS]
    if status is not EpistemicStatus.UNVERIFIED_POSSIBILITY and not supports:  # step 2
        return _Decision(
            None,
            ValidationOutcome.UNSUPPORTED_CONCLUSION,
            f"status {status.value} needs at least one supports citation",
        )
    final = status
    reasons: list[str] = []
    if final is EpistemicStatus.CONFIRMED_OBSERVATION and not any(  # step 3
        excerpt_is_contained(c.observed_excerpt, registry[c.evidence_id].content) for c in supports
    ):
        final = EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS
        reasons.append("no supports citation has an observed_excerpt contained in its evidence")
    capped = _lower(final, max_status)  # step 5 (caps can only lower)
    if capped is not final:
        final = capped
        reasons.append(cap_reason)
    if final is status:
        if status is EpistemicStatus.UNVERIFIED_POSSIBILITY:  # step 4
            return _Decision(
                final,
                ValidationOutcome.KEPT_UNVERIFIED,
                "kept as an unverified possibility: no direct evidence required",
            )
        return _Decision(final, ValidationOutcome.ACCEPTED, "all evidence rules satisfied")
    return _Decision(
        final,
        ValidationOutcome.DOWNGRADED,
        f"lowered from {status.value} to {final.value}: " + "; ".join(reasons),
    )


def _entry(claim_id: str, kind: str, status: EpistemicStatus, d: _Decision) -> ValidationEntry:
    return ValidationEntry(
        claim_id=claim_id,
        claim_kind=kind,
        outcome=d.outcome,
        reason=d.reason,
        original_status=status,
        final_status=d.final,
    )


def _first_occurrences[T](
    items: Iterable[T], key: Callable[[T], str], kind: str, duplicates: list[str]
) -> list[T]:
    """Keep the first claim of each ID in input order. Record every later one in ``duplicates``."""
    kept: list[T] = []
    seen: set[str] = set()
    for item in items:
        claim_id = key(item)
        if claim_id in seen:
            duplicates.append(
                f"{kind} {claim_id}: duplicate {kind} id, excluded "
                "(the first occurrence in input order is kept)"
            )
            continue
        seen.add(claim_id)
        kept.append(item)
    return kept


def _has_support(citations: tuple[Citation, ...]) -> bool:
    return any(c.role is CitationRole.SUPPORTS for c in citations)


def _with_note(d: _Decision, note: str) -> _Decision:
    return _Decision(d.final, d.outcome, f"{d.reason}; {note}")


def _finding(
    f: InvestigationFinding, registry: Mapping[str, EvidenceItem]
) -> tuple[InvestigationFinding | None, ValidationEntry]:
    d = _assess(f.status, f.citations, registry)
    entry = _entry(f.finding_id, "finding", f.status, d)
    if d.final is None:
        return None, entry
    return (f if d.final is f.status else f.model_copy(update={"status": d.final})), entry


def _root_cause(
    rc: RootCause, registry: Mapping[str, EvidenceItem], insufficient_jobs: Collection[int]
) -> tuple[RootCause | None, ValidationEntry]:
    insufficient = all(job in insufficient_jobs for job in rc.job_ids)
    d = _assess(
        rc.status,
        rc.citations,
        registry,
        max_status=(
            EpistemicStatus.UNVERIFIED_POSSIBILITY
            if insufficient
            else EpistemicStatus.CONFIRMED_OBSERVATION
        ),
        cap_reason="the job has insufficient evidence, so no root cause can be asserted",
    )
    entry = _entry(rc.root_cause_id, "root_cause", rc.status, d)
    if d.final is None:
        return None, entry
    update: dict[str, object] = {}
    if d.final is not rc.status:
        update["status"] = d.final
    if d.final is EpistemicStatus.UNVERIFIED_POSSIBILITY and rc.support_level is not (
        SupportLevel.NONE
    ):  # step 7
        update["support_level"] = SupportLevel.NONE
        d = _with_note(d, f"support_level set from {rc.support_level.value} to none")
        entry = _entry(rc.root_cause_id, "root_cause", rc.status, d)
    return (rc.model_copy(update=update) if update else rc), entry


def _recommendation(
    rec: FixRecommendation,
    registry: Mapping[str, EvidenceItem],
    excluded_root_causes: frozenset[str],
) -> tuple[FixRecommendation | None, ValidationEntry]:
    d = _assess(
        rec.status,
        rec.citations,
        registry,
        max_status=EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS,
        cap_reason="a fix recommendation is never a confirmed_observation",
    )
    if d.final is None:
        return None, _entry(rec.recommendation_id, "fix_recommendation", rec.status, d)
    update: dict[str, object] = {}
    citations = rec.citations
    if d.final is not rec.status:
        update["status"] = d.final
    if d.final is EpistemicStatus.UNVERIFIED_POSSIBILITY and _has_support(citations):
        update["citations"] = citations = tuple(
            c.model_copy(update={"role": CitationRole.CONTEXT})
            if c.role is CitationRole.SUPPORTS
            else c
            for c in citations
        )
        d = _with_note(d, "supports citations changed to context (no direct evidence)")
    if rec.addresses_root_cause_id in excluded_root_causes:  # step 6
        update["addresses_root_cause_id"] = None
        d = _with_note(d, f"link to excluded root cause {rec.addresses_root_cause_id} removed")
    if d.final is EpistemicStatus.UNVERIFIED_POSSIBILITY and not rec.no_direct_evidence:
        update["no_direct_evidence"] = True
        d = _with_note(d, "no_direct_evidence set")
    entry = _entry(rec.recommendation_id, "fix_recommendation", rec.status, d)
    return (rec.model_copy(update=update) if update else rec), entry


def _location_problems(
    n: int, output: CodeInvestigationOutput, registry: Mapping[str, EvidenceItem]
) -> tuple[list[str], list[bool]]:
    """Messages for code output ``n`` and, per location, whether it is valid.

    The checks restate ``CodeInvestigationOutput.location_problems`` with the index known here, so
    the messages do not depend on the wording of the contract.
    """
    problems: list[str] = []
    valid: list[bool] = []
    prefix = f"code_output {n}: location"
    for index, loc in enumerate(output.relevant_locations):
        found: list[str] = []
        item = registry.get(loc.evidence_id)
        if item is None:
            found.append(f"{prefix} {index} cites unknown evidence {loc.evidence_id}")
        elif not isinstance(item.reference, CodeRef):
            found.append(f"{prefix} {index} cites evidence that is not code")
        else:
            ref = item.reference
            if ref.path != loc.path:
                found.append(f"{prefix} {index} path differs from its evidence reference")
            if loc.start_line < ref.start_line or loc.end_line > ref.end_line:
                found.append(f"{prefix} {index} lines lie outside its evidence reference")
        problems.extend(found)
        valid.append(not found)
    return problems, valid


def _check_outputs(
    outputs: tuple[CodeInvestigationOutput, ...], registry: Mapping[str, EvidenceItem]
) -> tuple[tuple[CodeInvestigationOutput, ...], tuple[str, ...]]:
    cleaned: list[CodeInvestigationOutput] = []
    problems: list[str] = []
    for n, output in enumerate(outputs):
        found, valid = _location_problems(n, output, registry)
        problems.extend(found)
        relationships = []
        for index, rel in enumerate(output.relationships):
            unknown = [c.evidence_id for c in rel.citations if c.evidence_id not in registry]
            if unknown:
                problems.append(
                    f"code_output {n}: relationship {index} cites unknown evidence {_ids(unknown)}"
                )
            else:
                relationships.append(rel)
        cleaned.append(
            output.model_copy(
                update={
                    "relevant_locations": tuple(
                        loc for loc, ok in zip(output.relevant_locations, valid, strict=True) if ok
                    ),
                    "relationships": tuple(relationships),
                }
            )
        )
    return tuple(cleaned), tuple(problems)


def validate(
    claims: ValidatedClaims,
    registry: Mapping[str, EvidenceItem],
    *,
    code_outputs: Iterable[CodeInvestigationOutput] = (),
    insufficient_job_ids: Collection[int] = (),
) -> ValidationResult:
    """Validate every claim against the evidence registry.

    Args:
        claims: Draft claims. ``ValidatedClaims`` is used as the container type because it holds
            exactly the three claim kinds. The claims have not been validated yet.
        registry: Evidence by ID (an ``EvidenceRegistry`` or any mapping).
        code_outputs: Code investigation outputs whose locations are checked.
        insufficient_job_ids: Jobs whose synthesis reported insufficient evidence. Root causes
            of those jobs are capped at ``unverified_possibility``.

    Returns:
        The surviving claims, the summary, and the code outputs without invalid locations or
        relationships.

    A claim whose ID repeats an earlier claim of the same kind is excluded and listed in
    ``ValidationResult.duplicates``. Nothing is raised.
    """
    duplicates: list[str] = []
    findings = [
        _finding(f, registry)
        for f in _first_occurrences(claims.findings, lambda f: f.finding_id, "finding", duplicates)
    ]
    causes = [
        _root_cause(rc, registry, frozenset(insufficient_job_ids))
        for rc in _first_occurrences(
            claims.root_causes, lambda r: r.root_cause_id, "root_cause", duplicates
        )
    ]
    excluded = frozenset(
        e.claim_id for _, e in causes if e.outcome is ValidationOutcome.UNSUPPORTED_CONCLUSION
    )
    recs = [
        _recommendation(r, registry, excluded)
        for r in _first_occurrences(
            claims.fix_recommendations,
            lambda r: r.recommendation_id,
            "fix_recommendation",
            duplicates,
        )
    ]
    cleaned, problems = _check_outputs(tuple(code_outputs), registry)

    entries = tuple(e for _, e in (*findings, *causes, *recs))
    return ValidationResult(
        claims=ValidatedClaims(
            findings=tuple(c for c, _ in findings if c is not None),
            root_causes=tuple(c for c, _ in causes if c is not None),
            fix_recommendations=tuple(c for c, _ in recs if c is not None),
        ),
        summary=ValidationSummary.from_entries(entries),
        code_outputs=cleaned,
        location_problems=problems,
        duplicates=tuple(duplicates),
    )


__all__ = ["ValidationResult", "excerpt_is_contained", "normalize_excerpt", "validate"]
