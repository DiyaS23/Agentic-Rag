"""Rule-based failure classifier (task 8.2; FR-05.6 to FR-05.11).

The classifier turns one job's log segments into a :class:`FailureClassification`. It uses the
rule table of task 8.1 and nothing else: ``method`` is always ``"rules"`` (Q-1, the LLM tie-break,
is pending). Which later steps run for an ``unsupported`` job is a matter for orchestration
(OD-18), not for this module.

Scoring
-------
Each segment's text is matched against the rule table. A rule counts at most once per segment,
whatever the number of matches in it. The score of a category is the sum of the weights of the
**distinct rules** that matched in at least one segment of the job. A rule that matches in many
segments adds its weight once, so repeated stack frames or repeated error lines (for example
the same ``COMPILATION ERROR`` echoed by Maven twice) do not inflate a category. The evidence IDs
of a category are the IDs of all segments in which one of its rules matched, in input order.

Outcomes
--------
* Relevant categories are those with a score of at least ``min_candidate_score``. When none
  reaches it but some score above zero, all categories with a positive score are relevant, so
  weak evidence is still reported (with ``weak`` support) instead of being dropped.
* One relevant category: ``classified``.
* Several relevant categories, exactly one of them with a ``strong_indicator`` match: that
  category is ``classified``, even when symptom-level indicators of another category add up to a
  higher score. Example: ``Could not resolve placeholder`` (config_env) next to the test-failure
  markers that the failed Spring context causes (unit_test).
* Otherwise the top score must beat the runner-up by both ``dominance_ratio``
  (top >= ratio * second) and ``dominance_margin`` (top - second >= margin). If so the job is
  ``classified`` with the top category. If not it is ``ambiguous``, and every relevant category
  is a candidate. No category is forced.
* No category rule matched but a failure indicator is present: ``unsupported``.
* No failure indicator: ``unclassified`` with support ``none`` (FR-05.9).

Failure indicators
------------------
Every failed GitHub Actions job ends with ``##[error]Process completed with exit code N``. That
line only restates the job conclusion, which is already known, and says nothing about the
failure. The rule names in ``ClassifierConfig.non_indicative_rules`` (by default that line, in
both the rule table and the log segmenter) are therefore not failure indicators. A failure
indicator is a match of any other ``generic_failure`` rule of the table (for example
``BUILD FAILURE``), or a segment that the log segmenter selected through a pattern outside
``non_indicative_rules`` (``LogSegment.matched_rules``, for example a tool's own error line).
A step's own ``##[error]<message>`` line (``generic.actions_error``, which does not match the
exit-code restatement) is such a pattern, so ``##[error]Cannot find module 'foo'`` with no
category rule is ``unsupported``. A job whose log holds nothing but the exit-code line is
``unclassified``.

Support level (ordinal, Q-2; never a probability)
-------------------------------------------------
* ``classified``: ``strong`` when the winner has a ``strong_indicator`` match and a score of at
  least ``strong_min_score``. The margin is satisfied by construction (a sole category, or a
  dominating one). ``moderate`` when the score is at least ``moderate_min_score``. ``weak``
  otherwise.
* ``ambiguous``: ``moderate`` when the top candidate has a strong-indicator match, else ``weak``.
* ``unsupported``: ``weak`` (a failure is indicated, but no known category).
* ``unclassified``: ``none``.

The rationale names rules and categories only. It never contains log text, because logs are
untrusted input.

Determinism: categories are ordered by the ``FailureCategory`` declaration order, evidence IDs by
input order, so equal input gives equal output.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final

from buildsage.contracts.enums import ClassificationOutcome, FailureCategory, SupportLevel
from buildsage.contracts.pipeline import CategoryCandidate, FailureClassification, LogSegment
from buildsage.pipeline.classification.rules import RuleTable, default_rule_table

_MAX_RATIONALE: Final = 2000
_MAX_NAMES_IN_RATIONALE: Final = 12
_RULE_NAME: Final = re.compile(r"[A-Za-z0-9_.-]{1,64}")

_CATEGORY_ORDER: Final = {c: i for i, c in enumerate(FailureCategory)}


@dataclass(frozen=True, slots=True)
class ClassifierConfig:
    """Classification tuning. These are not system limits, so they are not in ``Settings``.

    Attributes:
        dominance_ratio: The top score must be at least this multiple of the runner-up
            (default 1.5).
        dominance_margin: The top score must exceed the runner-up by at least this much
            (default 4, above one strong indicator of weight 3).
        min_candidate_score: Minimum score for a category to count as a candidate
            (default 2, so a lone weight-1 indicator is not a candidate).
        strong_min_score: Minimum winning score for ``strong`` support (default 3).
        moderate_min_score: Minimum winning score for ``moderate`` support (default 2).
        non_indicative_rules: Rule names (rule table or log segmenter) whose match only restates
            that a step failed, so they are not failure indicators
            (default: the two GitHub Actions exit-code rules).
    """

    dominance_ratio: float = 1.5
    dominance_margin: int = 4
    min_candidate_score: int = 2
    strong_min_score: int = 3
    moderate_min_score: int = 2
    non_indicative_rules: frozenset[str] = frozenset(
        {"generic.process_exit_code", "generic.exit_code"}
    )

    def __post_init__(self) -> None:
        if self.dominance_ratio < 1.0:
            raise ValueError("dominance_ratio must be at least 1.0")
        for name in ("dominance_margin", "min_candidate_score", "strong_min_score"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must not be negative")
        if self.moderate_min_score < 0 or self.moderate_min_score > self.strong_min_score:
            raise ValueError("moderate_min_score must be between 0 and strong_min_score")


@dataclass(slots=True)
class _CategoryEvidence:
    rules: dict[str, int] = field(default_factory=dict)  # rule name -> weight
    segment_ids: list[str] = field(default_factory=list)
    has_strong: bool = False

    @property
    def score(self) -> int:
        return sum(self.rules.values())


def _names(rule_names: Iterable[str]) -> str:
    # Segmenter rule names come from LogSegment.matched_rules, so only well-formed names are shown.
    names = sorted(n for n in set(rule_names) if _RULE_NAME.fullmatch(n))
    if not names:
        return "unnamed rules"
    shown = ", ".join(names[:_MAX_NAMES_IN_RATIONALE])
    extra = len(names) - _MAX_NAMES_IN_RATIONALE
    return f"{shown} (+{extra} more)" if extra > 0 else shown


def _bounded(text: str) -> str:
    return text[:_MAX_RATIONALE]


def classify_job(
    job_id: int,
    segments: Sequence[LogSegment],
    *,
    rules: RuleTable | None = None,
    config: ClassifierConfig | None = None,
) -> FailureClassification:
    """Classify one job from its log segments. See the module docstring for the logic."""
    table = rules if rules is not None else _default_table()
    cfg = config if config is not None else ClassifierConfig()

    per_category: dict[FailureCategory, _CategoryEvidence] = {}
    generic_rules: set[str] = set()
    segmenter_rules: set[str] = set()
    generic_segments: list[str] = []
    for segment in segments:
        seen: set[str] = set()  # each rule counts at most once per segment
        selected_by = [r for r in segment.matched_rules if r not in cfg.non_indicative_rules]
        if selected_by:
            segmenter_rules.update(selected_by)
            if segment.segment_id not in generic_segments:
                generic_segments.append(segment.segment_id)
        for match in table.match(segment.text):
            rule = match.rule
            if rule.name in seen:
                continue
            seen.add(rule.name)
            if rule.category is None:
                if rule.name not in cfg.non_indicative_rules:
                    generic_rules.add(rule.name)
                    if segment.segment_id not in generic_segments:
                        generic_segments.append(segment.segment_id)
                continue
            ev = per_category.setdefault(rule.category, _CategoryEvidence())
            ev.rules.setdefault(rule.name, rule.weight)
            if segment.segment_id not in ev.segment_ids:
                ev.segment_ids.append(segment.segment_id)
            if rule.role == "strong_indicator":
                ev.has_strong = True

    if not per_category:
        if generic_rules or segmenter_rules:
            return FailureClassification(
                job_id=job_id,
                outcome=ClassificationOutcome.UNSUPPORTED,
                support_level=SupportLevel.WEAK,
                rationale=_bounded(
                    "A failure is indicated by generic rules ("
                    + _names(generic_rules | segmenter_rules)
                    + ") but no supported failure category rule matched."
                ),
                evidence_ids=tuple(generic_segments),
            )
        return FailureClassification(
            job_id=job_id,
            outcome=ClassificationOutcome.UNCLASSIFIED,
            support_level=SupportLevel.NONE,
            rationale=(
                "Evidence is insufficient: no failure indicator beyond the step exit code "
                "was found in the job's log."
            ),
        )

    ordered = sorted(per_category, key=lambda c: (-per_category[c].score, _CATEGORY_ORDER[c]))
    relevant = [c for c in ordered if per_category[c].score >= cfg.min_candidate_score]
    if not relevant:
        relevant = ordered

    strong = [c for c in relevant if per_category[c].has_strong]
    top = strong[0] if len(strong) == 1 else relevant[0]
    top_ev = per_category[top]
    if len(strong) == 1:
        dominates = True
    elif len(relevant) > 1:
        second = per_category[relevant[1]].score
        dominates = (
            top_ev.score >= cfg.dominance_ratio * second
            and top_ev.score - second >= cfg.dominance_margin
        )
    else:
        dominates = True

    if dominates:
        if top_ev.has_strong and top_ev.score >= cfg.strong_min_score:
            level = SupportLevel.STRONG
        elif top_ev.score >= cfg.moderate_min_score:
            level = SupportLevel.MODERATE
        else:
            level = SupportLevel.WEAK
        rationale = f"Category {top.value} matched by rules {_names(top_ev.rules)}."
        if len(relevant) > 1:
            others = ", ".join(c.value for c in relevant[1:])
            rationale += f" It dominates the weaker evidence for {others}."
        return FailureClassification(
            job_id=job_id,
            outcome=ClassificationOutcome.CLASSIFIED,
            category=top,
            support_level=level,
            rationale=_bounded(rationale),
            evidence_ids=tuple(top_ev.segment_ids),
        )

    candidates = tuple(
        CategoryCandidate(category=c, evidence_ids=tuple(per_category[c].segment_ids))
        for c in relevant
    )
    all_ids = dict.fromkeys(i for cand in candidates for i in cand.evidence_ids)
    parts = "; ".join(f"{c.value}: {_names(per_category[c].rules)}" for c in relevant)
    return FailureClassification(
        job_id=job_id,
        outcome=ClassificationOutcome.AMBIGUOUS,
        support_level=SupportLevel.MODERATE if top_ev.has_strong else SupportLevel.WEAK,
        rationale=_bounded(f"Several categories have evidence without a clear leader. {parts}."),
        candidates=candidates,
        evidence_ids=tuple(all_ids),
    )


def classify_jobs(
    segments_by_job: Mapping[int, Sequence[LogSegment]],
    *,
    rules: RuleTable | None = None,
    config: ClassifierConfig | None = None,
) -> tuple[FailureClassification, ...]:
    """Classify every job separately (FR-05.10), in the order of ``segments_by_job``."""
    table = rules if rules is not None else _default_table()
    return tuple(
        classify_job(job_id, segs, rules=table, config=config)
        for job_id, segs in segments_by_job.items()
    )


def _default_table() -> RuleTable:
    return _DEFAULT_TABLE


#: Shared default table. It is private and never registered on, so sharing it is safe.
_DEFAULT_TABLE: Final[RuleTable] = default_rule_table()
