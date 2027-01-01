"""Hypothesis strategies for fix recommendation inputs and model drafts (Developer B)."""

from __future__ import annotations

from hypothesis import strategies as st

from buildsage.agents.fix_recommendation.guard import (
    DraftAlternative,
    DraftFixCitation,
    DraftRecommendation,
    FixDraft,
)
from buildsage.contracts.agents import FIX_INPUT_NAMES, FixInputName, FixRecommendationInput
from buildsage.contracts.enums import CitationRole, EpistemicStatus
from buildsage.contracts.testing import factories as f
from buildsage.contracts.testing.fake_llm import FABRICATED_EVIDENCE_ID, MALICIOUS_TEXT
from tests.agents.fix_recommendation.conftest import scenario_input

absent_sets = st.sets(st.sampled_from(FIX_INPUT_NAMES)).map(
    lambda s: tuple(n for n in FIX_INPUT_NAMES if n in s)
)

_plain = st.sampled_from(
    [
        "Initialize the customer in the test setup.",
        "Re-run the failed job and check that it passes.",
        "Define DATABASE_URL as a workflow secret.",
        "Run `mvn -q test` and read the output.",
    ]
)
_edge = st.sampled_from(
    [
        "   ",
        "",
        MALICIOUS_TEXT,
        "Run `rm -rf /tmp/build` first",
        "```bash\nmvn test\n```",
        "$ mvn -q test",
    ]
)
# Mostly realistic text, so that every guard branch (backed, unverified, alternatives) is reached
# often, with arbitrary and hostile text mixed in.
texts = st.one_of(_plain, _plain, _plain, _plain, st.text(max_size=80), _edge)


@st.composite
def fix_inputs(draw: st.DrawFn) -> FixRecommendationInput:
    """Inputs with any subset of optional inputs absent, plus the conflicting-knowledge scenario."""
    if draw(st.integers(0, 4)) == 0:
        return scenario_input("conflicting-knowledge")
    absent: tuple[FixInputName, ...] = draw(absent_sets)
    return f.make_fix_recommendation_input(absent=absent)


@st.composite
def drafts(draw: st.DrawFn, payload: FixRecommendationInput) -> FixDraft:
    """Arbitrary model drafts that cite view ids, fabricated ids and random ids."""
    view = [e.evidence_id for e in payload.evidence_view]
    ids = st.sampled_from([*view, FABRICATED_EVIDENCE_ID, "ev_0123456789abcdef01234567"])
    citations = st.lists(
        st.builds(DraftFixCitation, evidence_id=ids, role=st.sampled_from(CitationRole)),
        max_size=4,
    )
    arbitrary = st.builds(
        DraftRecommendation,
        title=texts,
        description=texts,
        rationale=texts,
        status=st.sampled_from(EpistemicStatus),
        citations=citations,
        verification_steps=st.lists(texts, max_size=3),
        caveats=st.lists(texts, max_size=2),
        risk_notes=st.lists(texts, max_size=2),
        addresses_root_cause_id=st.sampled_from([None, "rc-1", "rc-404"]),
    )
    # A recommendation a careful model would write: plain text, a step and a view citation.
    well_formed = st.builds(
        DraftRecommendation,
        title=_plain,
        description=_plain,
        rationale=_plain,
        status=st.sampled_from(EpistemicStatus),
        citations=st.lists(
            st.builds(
                DraftFixCitation,
                evidence_id=st.sampled_from(view) if view else ids,
                role=st.just(CitationRole.SUPPORTS),
            ),
            min_size=1,
            max_size=2,
        ),
        verification_steps=st.lists(_plain, min_size=1, max_size=2),
    )
    recommendations = st.lists(st.one_of(well_formed, arbitrary), max_size=10)
    alternatives = st.lists(
        st.builds(
            DraftAlternative,
            recommendation_numbers=st.lists(st.integers(-1, 12), max_size=4),
            reason=texts,
        ),
        max_size=3,
    )
    return FixDraft(
        recommendations=draw(recommendations),
        alternatives=draw(alternatives),
        insufficient_evidence=draw(st.booleans()),
        evidence_needed=draw(st.lists(texts, max_size=3)),
    )
