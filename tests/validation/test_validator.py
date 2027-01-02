"""Fixture tests for the deterministic evidence validator (one or more per rule)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from buildsage.contracts.enums import (
    CitationRole,
    EpistemicStatus,
    SupportLevel,
    ValidationOutcome,
)
from buildsage.contracts.evidence import Citation
from buildsage.contracts.findings import CodeRelationship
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
from buildsage.validation import EvidenceRegistry, excerpt_is_contained, validate

CO = EpistemicStatus.CONFIRMED_OBSERVATION
ESH = EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS
UP = EpistemicStatus.UNVERIFIED_POSSIBILITY
LOG_ID = log_evidence_item().evidence_id
CODE_ID = code_evidence_item().evidence_id
MISSING_ID = "ev_" + "0" * 24


def _registry() -> EvidenceRegistry:
    return EvidenceRegistry.from_items(
        [log_evidence_item(), code_evidence_item(), knowledge_evidence_item()]
    )[0]


def _cite(evidence_id: str, role: CitationRole = CitationRole.SUPPORTS, excerpt: str | None = None):
    return Citation(evidence_id=evidence_id, role=role, observed_excerpt=excerpt)


def _finding(fid: str = "f1", status: EpistemicStatus = CO, citations=None):
    if citations is None:
        citations = (_cite(LOG_ID, excerpt=LOG_EXCERPT),)
    return make_log_finding(finding_id=fid, status=status, citations=citations)


def _run(**kwargs):
    return validate(ValidatedClaims(**kwargs), _registry())


def _only(result):
    (entry,) = result.summary.entries
    return entry


# ------------------------------------------------------------------ step 1
def test_unknown_citation_excludes_claim() -> None:
    result = _run(findings=(_finding(citations=(_cite(MISSING_ID),)),))
    entry = _only(result)
    assert entry.outcome is ValidationOutcome.UNSUPPORTED_CONCLUSION
    assert entry.final_status is None
    assert "non-existent" in entry.reason
    assert MISSING_ID in entry.reason
    assert result.claims.findings == ()


@pytest.mark.parametrize("role", [CitationRole.CONTEXT, CitationRole.CONTRADICTS])
def test_unknown_non_supporting_citation_still_excludes_unverified(role: CitationRole) -> None:
    claim = _finding(status=UP, citations=(_cite(LOG_ID), _cite(MISSING_ID, role)))
    entry = _only(_run(findings=(claim,)))
    assert entry.outcome is ValidationOutcome.UNSUPPORTED_CONCLUSION


# ------------------------------------------------------------------ step 2
@pytest.mark.parametrize("status", [CO, ESH])
@pytest.mark.parametrize("citations", [(), (CitationRole.CONTEXT,), (CitationRole.CONTRADICTS,)])
def test_no_supports_citation_excludes(status, citations) -> None:
    cites = tuple(_cite(LOG_ID, role) for role in citations)
    entry = _only(_run(findings=(_finding(status=status, citations=cites),)))
    assert entry.outcome is ValidationOutcome.UNSUPPORTED_CONCLUSION
    assert "supports" in entry.reason


# ------------------------------------------------------------------ step 3
def test_confirmed_with_contained_excerpt_is_accepted() -> None:
    result = _run(findings=(_finding(),))
    assert _only(result).outcome is ValidationOutcome.ACCEPTED
    assert result.claims.findings[0].status is CO


def test_excerpt_matches_after_whitespace_normalization() -> None:
    spaced = "  " + LOG_EXCERPT.replace(" ", " \n\t ") + " "
    result = _run(findings=(_finding(citations=(_cite(LOG_ID, excerpt=spaced),)),))
    assert result.claims.findings[0].status is CO


@pytest.mark.parametrize("excerpt", [None, "text that is not in the evidence", LOG_EXCERPT.upper()])
def test_confirmed_without_contained_excerpt_is_downgraded(excerpt) -> None:
    result = _run(findings=(_finding(citations=(_cite(LOG_ID, excerpt=excerpt),)),))
    entry = _only(result)
    assert entry.outcome is ValidationOutcome.DOWNGRADED
    assert (entry.original_status, entry.final_status) == (CO, ESH)
    assert result.claims.findings[0].status is ESH


def test_excerpt_is_checked_against_its_own_cited_evidence() -> None:
    # The excerpt exists in the log evidence, but the citation points at code evidence.
    result = _run(findings=(_finding(citations=(_cite(CODE_ID, excerpt=LOG_EXCERPT),)),))
    assert result.claims.findings[0].status is ESH


def test_one_contained_excerpt_among_several_supports_is_enough() -> None:
    cites = (_cite(CODE_ID, excerpt="nope"), _cite(LOG_ID, excerpt=LOG_EXCERPT))
    assert _run(findings=(_finding(citations=cites),)).claims.findings[0].status is CO


def test_excerpt_on_non_supports_citation_does_not_count() -> None:
    cites = (_cite(LOG_ID), _cite(LOG_ID, CitationRole.CONTEXT, LOG_EXCERPT))
    assert _run(findings=(_finding(citations=cites),)).claims.findings[0].status is ESH


def test_whitespace_only_excerpt_is_not_contained() -> None:
    assert not excerpt_is_contained("   \n", "anything")
    assert not excerpt_is_contained(None, "anything")


# ------------------------------------------------------------------ step 4
@pytest.mark.parametrize(
    "citations",
    [(), (CitationRole.CONTEXT,), (CitationRole.SUPPORTS,), (CitationRole.CONTRADICTS,)],
)
def test_unverified_possibility_is_kept(citations) -> None:
    cites = tuple(_cite(LOG_ID, role) for role in citations)
    result = _run(findings=(_finding(status=UP, citations=cites),))
    entry = _only(result)
    assert entry.outcome is ValidationOutcome.KEPT_UNVERIFIED
    assert entry.final_status is UP
    assert result.claims.findings[0].citations == cites


# ------------------------------------------------------------------ step 5
def test_status_is_never_raised() -> None:
    claims = ValidatedClaims(
        findings=(
            _finding("a", CO),
            _finding("b", ESH),
            _finding("c", UP),
            _finding("d", CO, (_cite(LOG_ID, excerpt="missing"),)),
        ),
        root_causes=(make_root_cause(status=ESH), make_root_cause(root_cause_id="rc-2", status=UP)),
        fix_recommendations=(make_fix_recommendation(),),
    )
    result = validate(claims, _registry())
    rank = {UP: 0, ESH: 1, CO: 2}
    for entry in result.summary.entries:
        assert entry.final_status is not None
        assert rank[entry.final_status] <= rank[entry.original_status]


# ------------------------------------------------------------------ step 6
def test_recommendation_loses_link_to_excluded_root_cause() -> None:
    bad_cause = make_root_cause(root_cause_id="rc-bad", citations=(_cite(MISSING_ID),))
    rec = make_fix_recommendation(addresses_root_cause_id="rc-bad")
    result = _run(root_causes=(bad_cause,), fix_recommendations=(rec,))
    kept = result.claims.fix_recommendations[0]
    assert kept.addresses_root_cause_id is None
    assert kept.status is ESH
    assert any(c.role is CitationRole.SUPPORTS for c in kept.citations)
    entry = next(e for e in result.summary.entries if e.claim_kind == "fix_recommendation")
    assert "rc-bad" in entry.reason
    assert "link to excluded root cause" in entry.reason
    assert entry.outcome is ValidationOutcome.ACCEPTED
    assert result.claims.root_causes == ()
    kept_model = result.claims.fix_recommendations[0]
    assert kept_model == type(kept_model).model_validate(kept_model.model_dump())


def test_recommendation_keeps_link_to_surviving_root_cause() -> None:
    rec = make_fix_recommendation(addresses_root_cause_id="rc-1")
    result = _run(root_causes=(make_root_cause(),), fix_recommendations=(rec,))
    assert result.claims.fix_recommendations[0].addresses_root_cause_id == "rc-1"


# ------------------------------------------------------------------ step 7
def test_unverified_root_cause_stays_unverified_with_support_none() -> None:
    rc = make_root_cause(status=UP, support_level=SupportLevel.WEAK, citations=())
    result = _run(root_causes=(rc,))
    assert _only(result).outcome is ValidationOutcome.KEPT_UNVERIFIED
    kept = result.claims.root_causes[0]
    assert (kept.status, kept.support_level) == (UP, SupportLevel.NONE)
    assert "support_level set from weak to none" in _only(result).reason
    assert kept == type(kept).model_validate(kept.model_dump())


def test_confirmed_root_cause_is_downgraded_on_bad_excerpt() -> None:
    rc = make_root_cause(status=CO, citations=(_cite(LOG_ID, excerpt="nope"),))
    result = _run(root_causes=(rc,))
    assert result.claims.root_causes[0].status is ESH
    assert result.claims.root_causes[0].support_level is rc.support_level


def test_insufficient_evidence_job_caps_root_cause_at_unverified() -> None:
    rc = make_root_cause()
    result = validate(ValidatedClaims(root_causes=(rc,)), _registry(), insufficient_job_ids={2002})
    entry = _only(result)
    assert entry.outcome is ValidationOutcome.DOWNGRADED
    assert entry.final_status is UP
    assert "insufficient evidence" in entry.reason
    assert result.claims.root_causes[0].support_level is SupportLevel.NONE


def test_insufficient_evidence_for_another_job_does_not_cap() -> None:
    result = validate(
        ValidatedClaims(root_causes=(make_root_cause(),)), _registry(), insufficient_job_ids={1}
    )
    assert result.claims.root_causes[0].status is ESH


# ------------------------------------------------------------------ fix recommendations
def test_evidence_backed_recommendation_is_accepted() -> None:
    result = _run(fix_recommendations=(make_fix_recommendation(),))
    assert _only(result).outcome is ValidationOutcome.ACCEPTED


def test_recommendation_without_support_is_excluded() -> None:
    rec = make_fix_recommendation(citations=())
    assert _only(_run(fix_recommendations=(rec,))).outcome is (
        ValidationOutcome.UNSUPPORTED_CONCLUSION
    )


def test_no_direct_evidence_recommendation_is_kept_unchanged() -> None:
    rec = make_fix_recommendation(status=UP, citations=(), no_direct_evidence=True)
    result = _run(fix_recommendations=(rec,))
    assert _only(result).outcome is ValidationOutcome.KEPT_UNVERIFIED
    assert result.claims.fix_recommendations == (rec,)


def test_unverified_recommendation_without_support_gets_the_label() -> None:
    rec = make_fix_recommendation(status=UP, citations=(_cite(LOG_ID, CitationRole.CONTEXT),))
    kept = _run(fix_recommendations=(rec,)).claims.fix_recommendations[0]
    assert kept.no_direct_evidence is True
    assert kept.status is UP


def test_unverified_recommendation_with_supports_citation_is_rewritten_and_noted() -> None:
    rec = make_fix_recommendation(
        status=UP,
        citations=(
            _cite(LOG_ID, CitationRole.SUPPORTS),
            _cite(CODE_ID, CitationRole.CONTRADICTS),
        ),
    )
    result = _run(fix_recommendations=(rec,))
    entry = _only(result)
    kept = result.claims.fix_recommendations[0]
    assert entry.outcome is ValidationOutcome.KEPT_UNVERIFIED
    assert entry.final_status is UP
    assert "context" in entry.reason
    assert "no_direct_evidence" in entry.reason
    assert kept.status is UP
    assert kept.no_direct_evidence is True
    assert [c.role for c in kept.citations] == [CitationRole.CONTEXT, CitationRole.CONTRADICTS]
    assert kept == type(kept).model_validate(kept.model_dump())
    assert _run(fix_recommendations=(kept,)).claims.fix_recommendations == (kept,)


def test_label_added_to_unverified_recommendation_is_noted() -> None:
    rec = make_fix_recommendation(status=UP, citations=())
    assert "no_direct_evidence set" in _only(_run(fix_recommendations=(rec,))).reason


def test_recommendation_never_confirmed_even_if_built_without_validation() -> None:
    rec = make_fix_recommendation().model_copy(
        update={"status": CO, "citations": (_cite(LOG_ID, excerpt=LOG_EXCERPT),)}
    )
    claims = ValidatedClaims.model_construct(
        findings=(), root_causes=(), fix_recommendations=(rec,)
    )
    result = validate(claims, _registry())
    assert _only(result).outcome is ValidationOutcome.DOWNGRADED
    assert result.claims.fix_recommendations[0].status is ESH


# ------------------------------------------------------------------ code locations
def test_valid_locations_are_kept() -> None:
    output = make_code_investigation_output()
    result = validate(ValidatedClaims(), _registry(), code_outputs=[output])
    assert result.code_outputs == (output,)
    assert result.location_problems == ()


def test_invalid_locations_are_dropped_and_reported() -> None:
    output = make_code_investigation_output(
        relevant_locations=(
            make_code_location(),
            make_code_location(evidence_id=MISSING_ID),
            make_code_location(evidence_id=LOG_ID),
            make_code_location(path="other/File.java"),
            make_code_location(start_line=1, end_line=2),
        )
    )
    result = validate(ValidatedClaims(), _registry(), code_outputs=(output,))
    assert result.code_outputs[0].relevant_locations == (make_code_location(),)
    assert len(result.location_problems) == 4
    assert [p.split(":")[1].split()[:2] for p in result.location_problems] == [
        ["location", str(i)] for i in (1, 2, 3, 4)
    ]
    assert all(p.startswith("code_output 0: location ") for p in result.location_problems)
    assert "location 1 cites unknown evidence" in result.location_problems[0]
    assert result.code_outputs[0] == type(result.code_outputs[0]).model_validate(
        result.code_outputs[0].model_dump()
    )
    # The validator agrees with the contract about which locations are invalid.
    assert len(output.location_problems(_registry())) == len(result.location_problems)


def test_second_output_messages_carry_the_output_index() -> None:
    bad = make_code_investigation_output(
        relevant_locations=(make_code_location(), make_code_location(evidence_id=MISSING_ID))
    )
    result = validate(
        ValidatedClaims(),
        _registry(),
        code_outputs=(make_code_investigation_output(), bad),
    )
    assert result.location_problems == (
        f"code_output 1: location 1 cites unknown evidence {MISSING_ID}",
    )


def test_relationship_with_unknown_citation_is_dropped_and_reported() -> None:
    good = CodeRelationship(
        kind="caller_to_callee",
        from_symbol="A.a",
        to_symbol="B.b",
        citations=(_cite(CODE_ID, CitationRole.CONTEXT),),
    )
    bad = CodeRelationship(
        kind="test_to_subject",
        from_symbol="T.t",
        to_symbol="S.s",
        citations=(_cite(CODE_ID, CitationRole.CONTEXT), _cite(MISSING_ID, CitationRole.CONTEXT)),
    )
    output = make_code_investigation_output(relationships=(good, bad))
    result = validate(ValidatedClaims(), _registry(), code_outputs=(output,))
    assert result.code_outputs[0].relationships == (good,)
    (message,) = result.location_problems
    assert message.startswith("code_output 0: relationship 1 cites unknown evidence")
    assert MISSING_ID in message
    assert result.code_outputs[0] == type(result.code_outputs[0]).model_validate(
        result.code_outputs[0].model_dump()
    )
    assert result.summary.entries == ()


# ------------------------------------------------------------------ summary, order, determinism
def test_summary_has_one_entry_per_claim_with_matching_counts() -> None:
    claims = ValidatedClaims(
        findings=(
            _finding("a"),
            _finding("b", CO, (_cite(LOG_ID, excerpt="not in evidence"),)),
            _finding("c", UP, ()),
            _finding("d", ESH, ()),
        ),
        root_causes=(make_root_cause(),),
        fix_recommendations=(make_fix_recommendation(),),
    )
    summary = validate(claims, _registry()).summary
    assert len(summary.entries) == 6
    assert (
        summary.accepted,
        summary.downgraded,
        summary.kept_unverified,
        summary.unsupported_conclusion,
    ) == (3, 1, 1, 1)


def test_step_order_unknown_reference_wins_over_missing_support() -> None:
    claim = _finding(status=ESH, citations=(_cite(MISSING_ID, CitationRole.CONTEXT),))
    assert "non-existent" in _only(_run(findings=(claim,))).reason


def test_step_order_support_check_wins_over_excerpt_downgrade() -> None:
    claim = _finding(citations=(_cite(LOG_ID, CitationRole.CONTEXT, LOG_EXCERPT),))
    assert _only(_run(findings=(claim,))).outcome is ValidationOutcome.UNSUPPORTED_CONCLUSION


def test_output_order_follows_input_order() -> None:
    claims = ValidatedClaims(findings=(_finding("z"), _finding("a"), _finding("m")))
    ids = [f.finding_id for f in validate(claims, _registry()).claims.findings]
    assert ids == ["z", "a", "m"]


def test_empty_inputs() -> None:
    result = validate(ValidatedClaims(), EvidenceRegistry())
    assert result.claims == ValidatedClaims()
    assert result.summary.entries == ()
    assert result.code_outputs == ()


def test_empty_registry_excludes_every_cited_claim() -> None:
    result = validate(ValidatedClaims(findings=(_finding(),)), EvidenceRegistry())
    assert _only(result).outcome is ValidationOutcome.UNSUPPORTED_CONCLUSION


def test_duplicate_claim_ids_exclude_later_occurrence_and_record_why() -> None:
    first = _finding("dup")
    second = _finding("dup", CO, (_cite(LOG_ID, excerpt="not in evidence"),))
    result = _run(findings=(first, second))
    assert result.claims.findings == (first,)
    (entry,) = result.summary.entries
    assert entry.outcome is ValidationOutcome.ACCEPTED
    (message,) = result.duplicates
    assert "duplicate finding id" in message
    assert "dup" in message


def test_duplicate_root_cause_id_across_jobs_keeps_first_in_input_order() -> None:
    first = make_root_cause(root_cause_id="rc-x", job_ids=(1,))
    second = make_root_cause(root_cause_id="rc-x", job_ids=(2,))
    result = _run(root_causes=(first, second))
    assert result.claims.root_causes == (first,)
    assert len(result.summary.entries) == 1
    assert "duplicate root_cause id" in result.duplicates[0]
    reversed_result = _run(root_causes=(second, first))
    assert reversed_result.claims.root_causes == (second,)


def test_duplicate_recommendation_ids_are_excluded() -> None:
    result = _run(fix_recommendations=(make_fix_recommendation(), make_fix_recommendation()))
    assert len(result.claims.fix_recommendations) == 1
    assert len(result.duplicates) == 1


def test_no_duplicates_gives_empty_tuple() -> None:
    assert _run(findings=(_finding("a"), _finding("b"))).duplicates == ()


def test_deterministic_and_idempotent_smoke() -> None:
    claims = ValidatedClaims(
        findings=(
            _finding("a"),
            _finding("b", CO, (_cite(LOG_ID, excerpt="not in evidence"),)),
            _finding("c", UP, ()),
        ),
        root_causes=(
            make_root_cause(status=CO, citations=(_cite(LOG_ID, excerpt="not in evidence"),)),
        ),
        fix_recommendations=(make_fix_recommendation(),),
    )
    first = validate(claims, _registry(), insufficient_job_ids={2002})
    assert validate(claims, _registry(), insufficient_job_ids={2002}) == first
    again = validate(first.claims, _registry(), insufficient_job_ids={2002})
    assert again.claims == first.claims


def test_inputs_are_not_mutated() -> None:
    claims = ValidatedClaims(
        findings=(_finding("b", CO, (_cite(LOG_ID, excerpt="not in evidence"),)),)
    )
    before = claims.model_copy(deep=True)
    validate(claims, _registry())
    assert claims == before


# ------------------------------------------------------------------ import boundary
def test_validation_package_import_boundary() -> None:
    forbidden = {"agents", "code_rag", "knowledge_rag", "pipeline", "orchestration"}
    package = Path(__file__).parents[2] / "src" / "buildsage" / "validation"
    for path in package.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            for name in names:
                parts = name.split(".")
                assert not (parts[0] == "buildsage" and len(parts) > 1 and parts[1] in forbidden), (
                    path.name,
                    name,
                )
