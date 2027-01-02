"""Property test for confirmed-observation excerpt containment (task 20.3).

Feature: buildsage-requirements, Property 18: Confirmed-observation excerpt containment

For any claim that leaves the Evidence Validator with status ``confirmed_observation``, at least one
of its ``supports`` citations has an ``observed_excerpt`` contained in the cited evidence content.
A claim whose excerpt is not contained is lowered, and no claim's status is ever raised.

The oracle below re-implements the design's normalization rule (collapse whitespace runs to one
space, trim, exact case-sensitive substring match) with ``re`` and does not call the validator's
helpers.

**Validates: Requirements 11.8, 11.9, 12.6, 12.7, 16.7, 16.15**
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from hypothesis import event, given, settings
from hypothesis import strategies as st

from buildsage.contracts.enums import CitationRole, EpistemicStatus, SupportLevel
from buildsage.contracts.evidence import Citation, EvidenceItem, KnowledgeRef
from buildsage.contracts.report import ValidatedClaims
from buildsage.contracts.testing.factories import (
    JOB_ID,
    make_fix_recommendation,
    make_log_finding,
    make_root_cause,
)
from buildsage.validation import EvidenceRegistry, validate

CO = EpistemicStatus.CONFIRMED_OBSERVATION
STATUSES = tuple(EpistemicStatus)
RANK = {
    EpistemicStatus.UNVERIFIED_POSSIBILITY: 0,
    EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS: 1,
    EpistemicStatus.CONFIRMED_OBSERVATION: 2,
}
MISSING_ID = "ev_" + "f" * 24


# --- Independent oracle -----------------------------------------------------------------------
def oracle_norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def oracle_contained(excerpt: str | None, content: str) -> bool:
    if excerpt is None:
        return False
    needle = oracle_norm(excerpt)
    return needle != "" and needle in oracle_norm(content)


def oracle_has_contained_support(citations: tuple[Citation, ...], contents: dict[str, str]) -> bool:
    return any(
        c.role is CitationRole.SUPPORTS
        and c.evidence_id in contents
        and oracle_contained(c.observed_excerpt, contents[c.evidence_id])
        for c in citations
    )


# --- Strategies -------------------------------------------------------------------------------
_WORD = st.text(alphabet="abcXYZ09_.():", min_size=1, max_size=6)
_GAP = st.sampled_from([" ", "  ", "\n", "\t", " \r\n ", "\n\n\t"])


@st.composite
def _spaced(draw: st.DrawFn, words: list[str]) -> str:
    """Join ``words`` with varied whitespace, with optional padding."""
    out = draw(st.sampled_from(["", " ", "\n"]))
    for i, word in enumerate(words):
        out += word if i == 0 else draw(_GAP) + word
    return out + draw(st.sampled_from(["", " ", "\t\n"]))


@dataclass(frozen=True)
class World:
    items: tuple[EvidenceItem, ...]
    words: tuple[tuple[str, ...], ...]


@st.composite
def _worlds(draw: st.DrawFn) -> World:
    # At least two items so that "wrong evidence" mutations have another item to point at.
    word_lists = draw(st.lists(st.lists(_WORD, min_size=1, max_size=12), min_size=2, max_size=4))
    items = tuple(
        EvidenceItem.create(
            reference=KnowledgeRef(doc_id=f"doc-{i}", section=None, version="1"),
            content=draw(_spaced(words)),
            registered_by="knowledge_retrieval",
            relevance=0.9,
        )
        for i, words in enumerate(word_lists)
    )
    return World(items, tuple(tuple(w) for w in word_lists))


MUTATIONS = (
    "none",
    "wrong_evidence",
    "altered_excerpt",
    "case_change",
    "missing_excerpt",
    "role_moved",
    "unknown_id",
    "drop_supports",
)


@st.composite
def _claim_citations(draw: st.DrawFn, world: World) -> tuple[str, tuple[Citation, ...]]:
    """Build a valid ``supports`` citation first, then apply one labelled mutation."""
    idx = draw(st.integers(0, len(world.items) - 1))
    words = world.words[idx]
    start = draw(st.integers(0, len(words) - 1))
    end = draw(st.integers(start + 1, len(words)))
    excerpt: str | None = draw(_spaced(list(words[start:end])))
    assert excerpt is not None
    evidence_id = world.items[idx].evidence_id
    role = CitationRole.SUPPORTS

    mutation = draw(st.sampled_from(("none", "none", "none", *MUTATIONS)))
    if mutation == "wrong_evidence":
        other = draw(st.integers(0, len(world.items) - 2))
        evidence_id = world.items[other if other < idx else other + 1].evidence_id
    elif mutation == "altered_excerpt":
        excerpt = draw(st.sampled_from([excerpt + " extra", "zz " + excerpt]))
    elif mutation == "case_change":
        excerpt = excerpt.upper()
    elif mutation == "missing_excerpt":
        excerpt = None
    elif mutation == "role_moved":
        role = draw(st.sampled_from([CitationRole.CONTEXT, CitationRole.CONTRADICTS]))
    elif mutation == "unknown_id":
        evidence_id = MISSING_ID

    if mutation == "drop_supports":
        cites: list[Citation] = []
    else:
        cites = [Citation(evidence_id=evidence_id, role=role, observed_excerpt=excerpt)]
    # Optional context citations to known evidence (never counted as support).
    for _ in range(draw(st.integers(0, 2))):
        extra = world.items[draw(st.integers(0, len(world.items) - 1))]
        cites.append(
            Citation(
                evidence_id=extra.evidence_id,
                role=CitationRole.CONTEXT,
                observed_excerpt=draw(st.sampled_from([None, "abc", extra.content.strip()])),
            )
        )
    draw(st.randoms(use_true_random=False)).shuffle(cites)
    return mutation, tuple(cites)


@dataclass(frozen=True)
class Scenario:
    world: World
    claims: ValidatedClaims
    insufficient: frozenset[int]
    # (attribute, claim id) -> mutation label
    labels: dict[tuple[str, str], str]


_CO_HEAVY = st.sampled_from([CO, CO, CO, *STATUSES])
_REC_STATUSES = st.sampled_from(
    [EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS, EpistemicStatus.UNVERIFIED_POSSIBILITY]
)


@st.composite
def _scenarios(draw: st.DrawFn) -> Scenario:
    world = draw(_worlds())
    cites = _claim_citations(world)
    labels: dict[tuple[str, str], str] = {}

    findings = []
    for i, (mutation, c) in enumerate(draw(st.lists(cites, min_size=1, max_size=5))):
        labels[("findings", f"f{i}")] = mutation
        findings.append(make_log_finding(finding_id=f"f{i}", status=draw(_CO_HEAVY), citations=c))
    causes = []
    for i, (mutation, c) in enumerate(draw(st.lists(cites, min_size=1, max_size=4))):
        labels[("root_causes", f"rc{i}")] = mutation
        causes.append(
            make_root_cause(
                root_cause_id=f"rc{i}",
                status=draw(_CO_HEAVY),
                support_level=draw(st.sampled_from(list(SupportLevel))),
                citations=c,
            )
        )
    recs = []
    for i, (mutation, c) in enumerate(draw(st.lists(cites, max_size=4))):
        labels[("fix_recommendations", f"fix{i}")] = mutation
        recs.append(
            make_fix_recommendation(
                recommendation_id=f"fix{i}", status=draw(_REC_STATUSES), citations=c
            )
        )
    insufficient = frozenset(draw(st.sampled_from([(), (), (), (), (), (), (JOB_ID,)])))
    claims = ValidatedClaims(
        findings=tuple(findings), root_causes=tuple(causes), fix_recommendations=tuple(recs)
    )
    return Scenario(world, claims, insufficient, labels)


PAIRS = (
    ("findings", "finding_id"),
    ("root_causes", "root_cause_id"),
    ("fix_recommendations", "recommendation_id"),
)

# Coverage counters, filled by the property test below (module-level, read by the coverage test).
STATS: Counter[str] = Counter()


def _check(scenario: Scenario, *, record: bool) -> None:
    world, claims, insufficient = scenario.world, scenario.claims, scenario.insufficient
    registry, _ = EvidenceRegistry.from_items(world.items)
    contents = {item.evidence_id: item.content for item in world.items}

    result = validate(claims, registry, insufficient_job_ids=insufficient)

    for attr, id_attr in PAIRS:
        before = {getattr(c, id_attr): c for c in getattr(claims, attr)}
        after = getattr(result.claims, attr)
        assert [getattr(c, id_attr) for c in after] == [
            k for k in before if k in {getattr(c, id_attr) for c in after}
        ]
        survivors = {getattr(c, id_attr): c for c in after}
        for key, original in before.items():
            out = survivors.get(key)
            if record and original.status is CO:
                mutation = scenario.labels[(attr, key)]
                valid = oracle_has_contained_support(original.citations, contents)
                STATS["confirmed_in"] += 1
                STATS[f"mutation:{mutation}"] += 1
                STATS["valid_in" if valid else "invalid_in"] += 1
                if out is None:
                    STATS["excluded"] += 1
                elif out.status is CO:
                    STATS["survived_confirmed"] += 1
                else:
                    STATS["lowered"] += 1
            if out is None:
                continue
            # Never raised.
            assert RANK[out.status] <= RANK[original.status]
            # Any confirmed_observation has a contained excerpt on a supports citation.
            if out.status is CO:
                assert original.status is CO
                assert oracle_has_contained_support(out.citations, contents)
            # A confirmed claim without a contained excerpt is lowered.
            if original.status is CO and not oracle_has_contained_support(
                original.citations, contents
            ):
                assert out.status is not CO
            # Findings with a contained excerpt are not lowered needlessly.
            if (
                attr == "findings"
                and original.status is CO
                and oracle_has_contained_support(original.citations, contents)
            ):
                assert out.status is CO
            # Root causes too, unless the job lacks sufficient evidence.
            if (
                attr == "root_causes"
                and not insufficient
                and original.status is CO
                and oracle_has_contained_support(original.citations, contents)
            ):
                assert out.status is CO


# --- Property ---------------------------------------------------------------------------------
@given(_scenarios())
def test_confirmed_observation_excerpt_containment(scenario: Scenario) -> None:
    """Feature: buildsage-requirements, Property 18: Confirmed-observation excerpt containment."""
    for mutation in set(scenario.labels.values()):
        event(f"mutation={mutation}")
    _check(scenario, record=False)


@settings(max_examples=100, derandomize=True)
@given(_scenarios())
def _collect(scenario: Scenario) -> None:
    _check(scenario, record=True)


def test_generator_reaches_surviving_and_every_mutation() -> None:
    """Coverage guard: the P18 generator must keep producing survivors and every mutation."""
    STATS.clear()
    _collect()
    total = STATS["confirmed_in"]
    assert total >= 100
    assert STATS["survived_confirmed"] / total >= 0.30, dict(STATS)
    assert STATS["lowered"] >= 10, dict(STATS)
    assert STATS["excluded"] >= 10, dict(STATS)
    for mutation in MUTATIONS:
        assert STATS[f"mutation:{mutation}"] >= 1, dict(STATS)
