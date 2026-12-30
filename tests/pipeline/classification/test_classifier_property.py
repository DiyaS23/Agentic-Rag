"""Property test for indicator-based classification (task 8.4).

Feature: buildsage-requirements, Property 8: Indicator-based classification

For any generated set of segments:

* indicators of exactly one category -> ``classified`` with that category;
* strong indicators of two or more categories without a dominance margin -> ``ambiguous``, and the
  candidates include every indicated category that reached ``min_candidate_score``;
* no failure indicator (noise, or only the non-indicative exit-code line) -> ``unclassified``;
* in every case each evidence ID refers to an input segment, and the result is deterministic.

The oracle recomputes the scores from ``DEFAULT_RULES`` and the documented dominance rules. The
classifier does not claim independence of the segment order (evidence IDs follow input order), so
only the outcome and categories are checked after a shuffle.

**Validates: Requirements 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7, 5.9**
"""

from __future__ import annotations

from collections import defaultdict

from hypothesis import assume, event, given
from hypothesis import strategies as st

from buildsage.contracts.enums import ClassificationOutcome, FailureCategory, SupportLevel
from buildsage.contracts.pipeline import FailureClassification, LogSegment
from buildsage.pipeline.classification.classifier import ClassifierConfig, classify_job
from buildsage.pipeline.classification.rules import DEFAULT_RULES

C = FailureCategory
CFG = ClassifierConfig()
SHA = "b" * 64
RUN_ID = 4200
JOB_ID = 4300
EXIT_LINE = "##[error]Process completed with exit code 1."

# Positive lines per category. Each line matches rules of its own category only.
STRONG_LINES: dict[FailureCategory, tuple[str, ...]] = {
    C.COMPILATION_BUILD: (
        "[ERROR] COMPILATION ERROR : ",
        "/w/src/App.java:3: error: ';' expected",
    ),
    C.UNIT_TEST: (
        "Tests run: 3, Failures: 1, Skipped: 0",
        "Tests run: 12, Failures: 2, Errors: 0",
    ),
    C.MISSING_DEPENDENCY: (
        "Could not resolve dependencies for project org.acme:app:jar:1.0",
        "Could not find artifact org.acme:lib:jar:2.1 in central",
    ),
    C.DOCKER_BUILD: (
        "#9 ERROR: failed to solve: process did not complete",
        "manifest unknown: manifest unknown",
    ),
    C.CONFIG_ENV: (
        "Could not resolve placeholder 'db.url' in value",
        "Failed to bind properties under 'app.mail'",
    ),
}
WEAK_LINES: dict[FailureCategory, tuple[str, ...]] = {
    C.COMPILATION_BUILD: ("cannot find symbol", "incompatible types"),
    C.UNIT_TEST: ("<<< FAILURE!", "org.opentest4j.AssertionFailedError"),
    C.MISSING_DEPENDENCY: (),
    C.DOCKER_BUILD: ("ERROR [build 3/5] RUN make",),
    C.CONFIG_ENV: ("a required property 'url' is missing",),
}
FIXED_NOISE = (
    "[INFO] Scanning for projects...",
    "Downloading from central: https://repo.maven.apache.org/maven2/x.pom",
    "Run actions/checkout@v4",
    "[INFO] Total time: 12.3 s",
    "Setting up JDK 21",
)
CATEGORIES = tuple(FailureCategory)[:5]


def _matched_rules(text: str) -> list:
    return [r for r in DEFAULT_RULES if r.pattern.search(text)]


def _is_noise(text: str) -> bool:
    return bool(text.strip()) and not _matched_rules(text)


def test_fixed_lines_belong_to_their_category_only() -> None:
    """Guards the generator: every positive line matches rules of its own category only."""
    for table in (STRONG_LINES, WEAK_LINES):
        for category, lines in table.items():
            for line in lines:
                cats = {r.category for r in _matched_rules(line) if r.category is not None}
                assert cats == {category}, line
    for line in FIXED_NOISE:
        assert _is_noise(line), line


noise_lines = st.one_of(
    st.sampled_from(FIXED_NOISE),
    st.text(alphabet="abcdefghij klmnop0123456789-_.", min_size=1, max_size=40).filter(_is_noise),
)


def _segments(lines: list[str]) -> list[LogSegment]:
    return [
        LogSegment.create(
            run_id=RUN_ID,
            job_id=JOB_ID,
            start_line=i,
            end_line=i,
            log_sha256=SHA,
            text=text,
            kind="error",
        )
        for i, text in enumerate(lines, start=1)
    ]


def _oracle_scores(lines: list[str]) -> dict[FailureCategory, int]:
    """Score per category: weights of distinct matching rules, only for categories with a match."""
    rules: dict[FailureCategory, dict[str, int]] = defaultdict(dict)
    for text in lines:
        for rule in _matched_rules(text):
            if rule.category is not None:
                rules[rule.category][rule.name] = rule.weight
    return {c: sum(w.values()) for c, w in rules.items()}


def _dominates(scores: dict[FailureCategory, int]) -> bool:
    ranked = sorted(scores.values(), reverse=True)
    if len(ranked) < 2:
        return True
    top, second = ranked[0], ranked[1]
    return top >= CFG.dominance_ratio * second and top - second >= CFG.dominance_margin


def _check_common(result: FailureClassification, segments: list[LogSegment]) -> None:
    ids = {s.segment_id for s in segments}
    assert set(result.evidence_ids) <= ids
    for cand in result.candidates:
        assert set(cand.evidence_ids) <= ids
    # The contract validator accepts the result (re-validation of the dumped model).
    FailureClassification.model_validate(result.model_dump())
    # Deterministic.
    assert classify_job(JOB_ID, segments) == result


@st.composite
def _single_category_case(draw: st.DrawFn) -> tuple[FailureCategory, list[str]]:
    category = draw(st.sampled_from(CATEGORIES))
    strong = draw(st.lists(st.sampled_from(STRONG_LINES[category]), min_size=1, max_size=3))
    weak_pool = WEAK_LINES[category]
    weak = draw(st.lists(st.sampled_from(weak_pool), max_size=2)) if weak_pool else []
    extra = draw(st.lists(st.one_of(noise_lines, st.just(EXIT_LINE)), max_size=4))
    lines = draw(st.permutations([*strong, *weak, *extra]))
    return category, list(lines)


@st.composite
def _ambiguous_case(draw: st.DrawFn) -> list[str]:
    cats = draw(st.lists(st.sampled_from(CATEGORIES), min_size=2, max_size=5, unique=True))
    lines: list[str] = []
    for category in cats:
        lines.extend(
            draw(st.lists(st.sampled_from(STRONG_LINES[category]), min_size=1, max_size=2))
        )
        pool = WEAK_LINES[category]
        if pool:
            lines.extend(draw(st.lists(st.sampled_from(pool), max_size=2)))
    lines.extend(draw(st.lists(noise_lines, max_size=3)))
    # The balance is computed from the actual rule weights: keep only cases without dominance.
    assume(not _dominates(_oracle_scores(lines)))
    return list(draw(st.permutations(lines)))


@st.composite
def _no_indicator_case(draw: st.DrawFn) -> list[tuple[str, tuple[str, ...]]]:
    items = draw(
        st.lists(
            st.one_of(
                noise_lines.map(lambda t: (t, ())),
                st.just((EXIT_LINE, ())),
                st.just((EXIT_LINE, ("generic.process_exit_code",))),
            ),
            min_size=1,
            max_size=6,
        )
    )
    return items


@given(_single_category_case())
def test_single_category_is_classified(case: tuple[FailureCategory, list[str]]) -> None:
    """Feature: buildsage-requirements, Property 8: Indicator-based classification.

    **Validates: Requirements 5.1, 5.2, 5.3, 5.4, 5.5, 5.6**
    """
    category, lines = case
    event("kind=single")
    event(f"category={category.value}")
    segments = _segments(lines)
    scores = _oracle_scores(lines)
    assert set(scores) == {category}
    assert scores[category] >= CFG.min_candidate_score

    result = classify_job(JOB_ID, segments)

    assert result.outcome == ClassificationOutcome.CLASSIFIED
    assert result.category == category
    assert result.support_level in {SupportLevel.STRONG, SupportLevel.MODERATE}
    assert result.evidence_ids, "a classified result cites evidence"
    expected = [
        s.segment_id
        for s, t in zip(segments, lines, strict=True)
        if _matched_rules(t) and any(r.category == category for r in _matched_rules(t))
    ]
    assert list(result.evidence_ids) == expected
    _check_common(result, segments)


@given(_ambiguous_case())
def test_multiple_categories_without_dominance_are_ambiguous(lines: list[str]) -> None:
    """Feature: buildsage-requirements, Property 8: Indicator-based classification.

    **Validates: Requirements 5.6, 5.7**
    """
    event("kind=ambiguous")
    segments = _segments(lines)
    scores = _oracle_scores(lines)
    indicated = {c for c, s in scores.items() if s >= CFG.min_candidate_score}
    assert len(indicated) >= 2

    result = classify_job(JOB_ID, segments)

    assert result.outcome == ClassificationOutcome.AMBIGUOUS
    assert result.category is None
    candidate_categories = {cand.category for cand in result.candidates}
    assert candidate_categories >= indicated
    assert all(cand.evidence_ids for cand in result.candidates)
    _check_common(result, segments)


@given(_no_indicator_case())
def test_no_failure_indicator_is_unclassified(items: list[tuple[str, tuple[str, ...]]]) -> None:
    """Feature: buildsage-requirements, Property 8: Indicator-based classification.

    **Validates: Requirements 5.9**
    """
    event("kind=none")
    segments = [
        LogSegment.create(
            run_id=RUN_ID,
            job_id=JOB_ID,
            start_line=i,
            end_line=i,
            log_sha256=SHA,
            text=text,
            kind="error",
            matched_rules=rules,
        )
        for i, (text, rules) in enumerate(items, start=1)
    ]

    result = classify_job(JOB_ID, segments)

    assert result.outcome == ClassificationOutcome.UNCLASSIFIED
    assert result.category is None
    assert result.support_level == SupportLevel.NONE
    assert not result.candidates
    _check_common(result, segments)
