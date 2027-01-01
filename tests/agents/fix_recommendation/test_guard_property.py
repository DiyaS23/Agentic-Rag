"""Property 21: Fix recommendation invariants (task 17.3).

Feature: buildsage-requirements, Property 21: Fix recommendation invariants

For any ``FixRecommendationInput`` and any LLM draft, after the guard: evidence-backed
recommendations cite IDs from the input view with ``supports``, everything else is unverified,
nothing is ``confirmed_observation``, and every recommendation has a verification step.
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from buildsage.agents.fix_recommendation.guard import NO_DIRECT_EVIDENCE_NOTE, guard_recommendations
from buildsage.contracts.agents import FixRecommendationOutput
from buildsage.contracts.enums import CitationRole, EpistemicStatus
from tests.agents.fix_recommendation.strategies import drafts, fix_inputs


@settings(max_examples=150)
@given(data=st.data())
def test_guard_output_always_satisfies_property_21(data: st.DataObject) -> None:
    payload = data.draw(fix_inputs())
    draft = data.draw(drafts(payload))
    view = {e.evidence_id for e in payload.evidence_view}
    shown = data.draw(
        st.one_of(st.none(), st.sets(st.sampled_from(sorted(view)))) if view else st.none()
    )
    allowed = view if shown is None else view & shown

    output = guard_recommendations(draft, payload, shown_ids=shown).output

    # The output passes its own contract validation again after a JSON round trip.
    assert FixRecommendationOutput.model_validate_json(output.model_dump_json()) == output
    for rec in output.evidence_backed:
        assert rec.status is EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS
        supports = [c for c in rec.citations if c.role is CitationRole.SUPPORTS]
        assert supports
        assert all(c.evidence_id in allowed for c in rec.citations)
    for rec in output.unverified:
        assert rec.status is EpistemicStatus.UNVERIFIED_POSSIBILITY
        assert rec.no_direct_evidence
        assert not any(c.role is CitationRole.SUPPORTS for c in rec.citations)
        assert all(c.evidence_id in allowed for c in rec.citations)
        assert NO_DIRECT_EVIDENCE_NOTE in rec.rationale
    every = (*output.evidence_backed, *output.unverified)
    for rec in every:
        assert rec.status is not EpistemicStatus.CONFIRMED_OBSERVATION
        assert rec.verification_steps
        assert all(s.strip() for s in rec.verification_steps)
        assert "`" not in " ".join((rec.title, rec.description, *rec.verification_steps))
    ids = [r.recommendation_id for r in every]
    assert len(set(ids)) == len(ids)
    for group in output.alternatives:
        assert set(group.recommendation_ids) <= set(ids)
        assert len(group.recommendation_ids) >= 2
    assert output.missing_inputs == payload.absent_inputs()
    assert output.insufficient_evidence == (not output.evidence_backed)
