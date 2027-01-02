"""Property 20: validator determinism and idempotence.

Feature: buildsage-requirements, Property 20: Validator determinism and idempotence.

**Validates: Requirements 16.8**

"Identical" means model equality of the returned ``ValidationResult`` (claims, summary, code
outputs and location problems). For ``validate(validate(x).claims)`` the claims and code outputs
equal the first result, and the summary has no ``downgraded`` or ``unsupported_conclusion`` entry.
Every surviving claim keeps its status, so ``original_status == final_status`` for each entry.
"""

from __future__ import annotations

import random

from hypothesis import given, settings
from hypothesis import strategies as st

from buildsage.contracts.agents import CodeInvestigationOutput
from buildsage.contracts.enums import (
    CitationRole,
    EpistemicStatus,
    SourceType,
    SupportLevel,
    ValidationOutcome,
)
from buildsage.contracts.evidence import Citation
from buildsage.contracts.findings import FixRecommendation, InvestigationFinding, RootCause
from buildsage.contracts.report import ValidatedClaims
from buildsage.contracts.testing.factories import (
    LOG_EXCERPT,
    code_evidence_item,
    knowledge_evidence_item,
    log_evidence_item,
    make_code_investigation_output,
    make_code_location,
    make_fix_recommendation,
    make_log_finding,
    make_root_cause,
)
from buildsage.validation import EvidenceRegistry, validate

LOG_ID = log_evidence_item().evidence_id
CODE_ID = code_evidence_item().evidence_id
KB_ID = knowledge_evidence_item().evidence_id
MISSING_ID = "ev_" + "0" * 24
REGISTRY = EvidenceRegistry.from_items(
    [log_evidence_item(), code_evidence_item(), knowledge_evidence_item()]
)[0]
JOB_IDS = (2002, 7, 8)

statuses = st.sampled_from(list(EpistemicStatus))
excerpts = st.sampled_from(
    [None, LOG_EXCERPT, "  " + LOG_EXCERPT.replace(" ", " \n ") + " ", "not in evidence", "   "]
)
citations = st.builds(
    Citation,
    evidence_id=st.sampled_from([LOG_ID, CODE_ID, KB_ID, MISSING_ID]),
    role=st.sampled_from(list(CitationRole)),
    observed_excerpt=excerpts,
)
# Unknown IDs are rarer than known ones so that many claims survive.
citation_tuples = st.lists(citations, max_size=3).map(tuple)


@st.composite
def claim_sets(draw: st.DrawFn) -> ValidatedClaims:
    findings = tuple(
        make_log_finding(
            finding_id=f"f{i}",
            status=draw(statuses),
            source=draw(st.sampled_from(list(SourceType))),
            citations=draw(citation_tuples),
        )
        for i in range(draw(st.integers(0, 5)))
    )
    root_causes = tuple(
        make_root_cause(
            root_cause_id=f"rc{i}",
            job_ids=tuple(draw(st.lists(st.sampled_from(JOB_IDS), min_size=1, max_size=2))),
            status=draw(statuses),
            support_level=draw(st.sampled_from(list(SupportLevel))),
            citations=draw(citation_tuples),
        )
        for i in range(draw(st.integers(0, 4)))
    )
    link_targets = st.sampled_from([None, "rc-unknown", *(rc.root_cause_id for rc in root_causes)])
    recs: list[FixRecommendation] = []
    for i in range(draw(st.integers(0, 4))):
        status = draw(
            st.sampled_from(
                [
                    EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS,
                    EpistemicStatus.UNVERIFIED_POSSIBILITY,
                ]
            )
        )
        cites = draw(citation_tuples)
        has_support = any(c.role is CitationRole.SUPPORTS for c in cites)
        label = (
            status is EpistemicStatus.UNVERIFIED_POSSIBILITY
            and not has_support
            and draw(st.booleans())
        )
        recs.append(
            make_fix_recommendation(
                recommendation_id=f"fix{i}",
                status=status,
                citations=cites,
                no_direct_evidence=label,
                addresses_root_cause_id=draw(link_targets),
            )
        )
    return ValidatedClaims(
        findings=findings, root_causes=root_causes, fix_recommendations=tuple(recs)
    )


_LOCATIONS = [
    make_code_location(),
    make_code_location(start_line=41, end_line=43),
    make_code_location(evidence_id=MISSING_ID),
    make_code_location(evidence_id=LOG_ID),
    make_code_location(path="other/File.java"),
    make_code_location(start_line=1, end_line=2),
]
code_output_lists = st.lists(
    st.lists(st.sampled_from(_LOCATIONS), max_size=4).map(
        lambda locs: make_code_investigation_output(relevant_locations=tuple(locs))
    ),
    max_size=3,
).map(tuple)
insufficient_sets = st.lists(st.sampled_from(JOB_IDS), max_size=3)


def _ids(claims: ValidatedClaims) -> list[tuple[str, str]]:
    return [
        *(("finding", f.finding_id) for f in claims.findings),
        *(("root_cause", r.root_cause_id) for r in claims.root_causes),
        *(("fix_recommendation", r.recommendation_id) for r in claims.fix_recommendations),
    ]


@settings(max_examples=150)
@given(claims=claim_sets(), outputs=code_output_lists, insufficient=insufficient_sets)
def test_validate_is_deterministic_and_does_not_mutate_inputs(
    claims: ValidatedClaims,
    outputs: tuple[CodeInvestigationOutput, ...],
    insufficient: list[int],
) -> None:
    claims_before = claims.model_dump_json()
    outputs_before = [o.model_dump_json() for o in outputs]
    registry_before = {k: v.model_dump_json() for k, v in REGISTRY.items()}

    first = validate(claims, REGISTRY, code_outputs=outputs, insufficient_job_ids=insufficient)
    second = validate(claims, REGISTRY, code_outputs=outputs, insufficient_job_ids=insufficient)

    assert first == second
    assert first.claims.model_dump_json() == second.claims.model_dump_json()
    assert first.summary.model_dump_json() == second.summary.model_dump_json()
    # Inputs are untouched.
    assert claims.model_dump_json() == claims_before
    assert [o.model_dump_json() for o in outputs] == outputs_before
    assert {k: v.model_dump_json() for k, v in REGISTRY.items()} == registry_before
    # The container type of insufficient_job_ids does not matter.
    assert (
        validate(
            claims,
            REGISTRY,
            code_outputs=list(outputs),
            insufficient_job_ids=frozenset(insufficient),
        )
        == first
    )


@settings(max_examples=150)
@given(claims=claim_sets(), outputs=code_output_lists, insufficient=insufficient_sets)
def test_validating_the_output_again_changes_nothing(
    claims: ValidatedClaims,
    outputs: tuple[CodeInvestigationOutput, ...],
    insufficient: list[int],
) -> None:
    first = validate(claims, REGISTRY, code_outputs=outputs, insufficient_job_ids=insufficient)
    again = validate(
        first.claims, REGISTRY, code_outputs=first.code_outputs, insufficient_job_ids=insufficient
    )

    assert again.claims == first.claims
    # Outputs built with model_copy must still be valid models.
    assert ValidatedClaims.model_validate(first.claims.model_dump()) == first.claims
    for out in first.code_outputs:
        assert CodeInvestigationOutput.model_validate(out.model_dump()) == out
    assert again.claims.model_dump_json() == first.claims.model_dump_json()
    assert again.code_outputs == first.code_outputs
    assert again.location_problems == ()

    # No further changes: nothing is excluded or lowered, and every status is kept.
    assert again.summary.downgraded == 0
    assert again.summary.unsupported_conclusion == 0
    assert again.summary.accepted + again.summary.kept_unverified == len(again.summary.entries)
    assert len(again.summary.entries) == len(_ids(first.claims))
    first_final = {(e.claim_kind, e.claim_id): e.final_status for e in first.summary.entries}
    for entry in again.summary.entries:
        assert entry.original_status is entry.final_status
        assert entry.final_status is first_final[(entry.claim_kind, entry.claim_id)]
        assert entry.outcome in (ValidationOutcome.ACCEPTED, ValidationOutcome.KEPT_UNVERIFIED)

    # A third pass equals the second one (fixed point), summary included.
    third = validate(
        again.claims, REGISTRY, code_outputs=again.code_outputs, insufficient_job_ids=insufficient
    )
    assert third == again


@settings(max_examples=100)
@given(claims=claim_sets(), seed=st.integers(0, 10_000), insufficient=insufficient_sets)
def test_claim_results_do_not_depend_on_input_order(
    claims: ValidatedClaims, seed: int, insufficient: list[int]
) -> None:
    """Each claim is judged alone, and output order follows input order (see the module doc)."""
    rng = random.Random(seed)

    def shuffled[T](items: tuple[T, ...]) -> tuple[T, ...]:
        copy = list(items)
        rng.shuffle(copy)
        return tuple(copy)

    permuted = ValidatedClaims(
        findings=shuffled(claims.findings),
        root_causes=shuffled(claims.root_causes),
        fix_recommendations=shuffled(claims.fix_recommendations),
    )
    a = validate(claims, REGISTRY, insufficient_job_ids=insufficient)
    b = validate(permuted, REGISTRY, insufficient_job_ids=insufficient)

    def by_id(result_claims: ValidatedClaims) -> dict[tuple[str, str], str]:
        items: list[InvestigationFinding | RootCause | FixRecommendation] = [
            *result_claims.findings,
            *result_claims.root_causes,
            *result_claims.fix_recommendations,
        ]
        return dict(zip(_ids(result_claims), (i.model_dump_json() for i in items), strict=True))

    assert by_id(a.claims) == by_id(b.claims)
    assert sorted(e.model_dump_json() for e in a.summary.entries) == sorted(
        e.model_dump_json() for e in b.summary.entries
    )
    # Output order follows input order.
    surviving = set(_ids(b.claims))
    expected = [i for i in _ids(permuted) if i in surviving]
    assert _ids(b.claims) == expected
