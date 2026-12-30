"""Failure classification rule table (design.md, "Failure Classification Module"; FR-05).

The table is data. Each :class:`ClassificationRule` has a category, a compiled pattern, a weight and
an evidence role. :meth:`RuleTable.match` only reports which rules match which lines. It does not
decide an outcome. Outcome logic (classified, ambiguous, unsupported, unclassified) is the job of
the classifier (task 8.2).

Extension (NFR-28.9): new rules, including those of a future category, are added with
:meth:`RuleTable.register`. Existing rules are never edited, and matches of existing rules do not
change when rules are registered.

Safety: every pattern is compiled once at import. Patterns use bounded repetition (``{0,N}`` and
``[^\\n]`` classes, no nested quantifiers), so matching is linear in the size of the text.
The default table holds only the five MVP categories (NFR-28.10).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final, Literal

from buildsage.contracts.enums import FailureCategory

RuleRole = Literal["indicator", "strong_indicator", "generic_failure"]

_VALID_ROLES: Final[frozenset[str]] = frozenset(
    {"indicator", "strong_indicator", "generic_failure"}
)

#: Upper bound on matches reported per rule, so a huge log cannot blow up the result.
MAX_MATCHES_PER_RULE: Final = 50
#: Matched text is truncated to this many characters in a :class:`RuleMatch`.
MAX_MATCHED_TEXT: Final = 300

_FLAGS = re.MULTILINE


@dataclass(frozen=True, slots=True)
class ClassificationRule:
    """One indicator pattern.

    Attributes:
        name: Unique rule name. It is what ``LogSegment.matched_rules`` can refer to.
        category: The category the rule points to. ``None`` only for ``generic_failure`` rules.
        pattern: Compiled, bounded regex. It is searched over the whole text (multi-line mode).
        weight: Positive integer. A larger weight means stronger evidence.
        role: ``strong_indicator`` or ``indicator`` for category rules, ``generic_failure``
            for rules that only say a failure happened.
    """

    name: str
    category: FailureCategory | None
    pattern: re.Pattern[str]
    weight: int
    role: RuleRole


@dataclass(frozen=True, slots=True)
class RuleMatch:
    """One occurrence of a rule in a text.

    Attributes:
        rule: The rule that matched.
        line_number: 1-based line of the start of the match.
        matched_text: The matched text, truncated to ``MAX_MATCHED_TEXT`` characters.
    """

    rule: ClassificationRule
    line_number: int
    matched_text: str


def _rule(
    name: str,
    category: FailureCategory | None,
    pattern: str,
    weight: int,
    role: RuleRole,
) -> ClassificationRule:
    return ClassificationRule(name, category, re.compile(pattern, _FLAGS), weight, role)


def validate_rule(rule: ClassificationRule) -> None:
    """Raise ``ValueError`` when a rule breaks the registration contract."""
    if not rule.name or not rule.name.strip():
        raise ValueError("rule name must not be empty")
    if isinstance(rule.weight, bool) or not isinstance(rule.weight, int) or rule.weight < 1:
        raise ValueError(f"rule {rule.name!r}: weight must be an integer of at least 1")
    if rule.role not in _VALID_ROLES:
        raise ValueError(f"rule {rule.name!r}: unknown role {rule.role!r}")
    if not isinstance(rule.pattern, re.Pattern):
        raise ValueError(f"rule {rule.name!r}: pattern must be a compiled regular expression")
    if rule.role == "generic_failure":
        if rule.category is not None:
            raise ValueError(f"rule {rule.name!r}: generic_failure rules must have no category")
    else:
        if rule.category is None:
            raise ValueError(f"rule {rule.name!r}: only generic_failure rules may omit a category")
        if not isinstance(rule.category, FailureCategory):
            raise ValueError(f"rule {rule.name!r}: category must be a FailureCategory")


class RuleTable:
    """An ordered, validated collection of rules."""

    def __init__(self, rules: Iterable[ClassificationRule] = ()) -> None:
        self._rules: list[ClassificationRule] = []
        self._names: set[str] = set()
        self.register(rules)

    @property
    def rules(self) -> tuple[ClassificationRule, ...]:
        """All rules, in definition (registration) order."""
        return tuple(self._rules)

    def register(self, rules: Iterable[ClassificationRule]) -> None:
        """Append rules after the existing ones. All-or-nothing: one invalid rule adds none.

        Raises:
            ValueError: A rule is invalid or its name is already registered.
        """
        batch = list(rules)
        seen = set(self._names)
        for rule in batch:
            validate_rule(rule)
            if rule.name in seen:
                raise ValueError(f"duplicate rule name {rule.name!r}")
            seen.add(rule.name)
        self._rules.extend(batch)
        self._names = seen

    def match(self, text: str) -> tuple[RuleMatch, ...]:
        """Return every rule match in ``text``.

        The result is deterministic: ordered by rule definition order, then by position in the text.
        At most ``MAX_MATCHES_PER_RULE`` matches are reported per rule.
        """
        found: list[RuleMatch] = []
        for rule in self._rules:
            for count, m in enumerate(rule.pattern.finditer(text)):
                if count >= MAX_MATCHES_PER_RULE:
                    break
                found.append(
                    RuleMatch(
                        rule=rule,
                        line_number=text.count("\n", 0, m.start()) + 1,
                        matched_text=m.group(0)[:MAX_MATCHED_TEXT],
                    )
                )
        return tuple(found)


_C = FailureCategory

# Weights: strong_indicator 3, indicator 1 or 2, generic_failure 1.
# Task 8.2 changes: ``compilation.compilation_failure`` is the Maven summary of the same event as
# ``COMPILATION ERROR``, so it is an indicator of weight 1 (it was a strong indicator of weight 3
# and double-counted one event). ``missing_dependency.package_does_not_exist`` is the direct javac
# symptom of a missing dependency, so it is a strong indicator of weight 3 (it was an indicator
# of weight 2). Together they let ``package X does not exist`` plus ``COMPILATION ERROR`` come out
# as ambiguous between compilation_build and missing_dependency.
_COMPILATION_BUILD: Final = (
    _rule(
        "compilation.compilation_error",
        _C.COMPILATION_BUILD,
        r"COMPILATION ERROR",
        3,
        "strong_indicator",
    ),
    _rule(
        "compilation.compilation_failure",
        _C.COMPILATION_BUILD,
        r"\bCompilation failure\b",
        1,
        "indicator",
    ),
    _rule(
        "compilation.javac_error",
        _C.COMPILATION_BUILD,
        r"\.java:\d{1,7}:\s{0,4}error:",
        3,
        "strong_indicator",
    ),
    _rule(
        "compilation.error_colon", _C.COMPILATION_BUILD, r"\berror: [^\n]{1,200}", 1, "indicator"
    ),
    _rule(
        "compilation.cannot_find_symbol",
        _C.COMPILATION_BUILD,
        r"\bcannot find symbol\b",
        2,
        "indicator",
    ),
    _rule(
        "compilation.incompatible_types",
        _C.COMPILATION_BUILD,
        r"\bincompatible types\b",
        2,
        "indicator",
    ),
    _rule(
        "compilation.expected_token",
        _C.COMPILATION_BUILD,
        r"\.java:\[\d{1,7},\d{1,7}\] [^\n]{0,80}'[;)}\]]' expected",
        2,
        "indicator",
    ),
)

_UNIT_TEST: Final = (
    _rule(
        "unit_test.surefire_failures",
        _C.UNIT_TEST,
        r"Tests run: \d{1,7}, Failures: [1-9]\d{0,6}\b",
        3,
        "strong_indicator",
    ),
    _rule(
        "unit_test.surefire_errors",
        _C.UNIT_TEST,
        r"Tests run: \d{1,7}, Failures: \d{1,7}, Errors: [1-9]\d{0,6}\b",
        2,
        "indicator",
    ),
    _rule("unit_test.test_failure_marker", _C.UNIT_TEST, r"<<< (?:FAILURE|ERROR)!", 2, "indicator"),
    _rule("unit_test.assertion_failed", _C.UNIT_TEST, r"\bAssertionFailedError\b", 2, "indicator"),
    _rule(
        "unit_test.expected_but_was",
        _C.UNIT_TEST,
        r"expected: <[^\n]{0,200}> but was: <[^\n]{0,200}>",
        2,
        "indicator",
    ),
    _rule(
        "unit_test.test_stack_frame",
        _C.UNIT_TEST,
        r"^[ \t]{1,8}at [\w.$]{1,200}Tests?[\w$]{0,80}\.[\w$<>]{1,80}\(",
        1,
        "indicator",
    ),
)

_MISSING_DEPENDENCY: Final = (
    _rule(
        "missing_dependency.could_not_resolve_dependencies",
        _C.MISSING_DEPENDENCY,
        r"Could not resolve dependencies",
        3,
        "strong_indicator",
    ),
    _rule(
        "missing_dependency.could_not_find_artifact",
        _C.MISSING_DEPENDENCY,
        r"Could not find artifact [^\n]{1,300}",
        3,
        "strong_indicator",
    ),
    _rule(
        "missing_dependency.package_does_not_exist",
        _C.MISSING_DEPENDENCY,
        r"(?:\[ERROR\]|\.java)[^\n]{0,300}?\bpackage [\w.]{1,200} does not exist",
        3,
        "strong_indicator",
    ),
)

_DOCKER_BUILD: Final = (
    _rule(
        "docker_build.failed_to_solve",
        _C.DOCKER_BUILD,
        r"\bfailed to solve\b",
        3,
        "strong_indicator",
    ),
    _rule("docker_build.buildkit_error_step", _C.DOCKER_BUILD, r"\bERROR \[", 2, "indicator"),
    _rule("docker_build.buildkit_step_error", _C.DOCKER_BUILD, r"^#\d{1,4} ERROR:", 2, "indicator"),
    _rule(
        "docker_build.manifest_unknown",
        _C.DOCKER_BUILD,
        r"\bmanifest unknown\b",
        3,
        "strong_indicator",
    ),
    _rule("docker_build.copy_failed", _C.DOCKER_BUILD, r"\bCOPY failed\b", 3, "strong_indicator"),
    _rule(
        "docker_build.failed_to_compute_cache_key",
        _C.DOCKER_BUILD,
        r"\bfailed to compute cache key\b",
        3,
        "strong_indicator",
    ),
    _rule(
        "docker_build.pull_access_denied",
        _C.DOCKER_BUILD,
        r"\bpull access denied\b",
        3,
        "strong_indicator",
    ),
)

_CONFIG_ENV: Final = (
    _rule(
        "config_env.could_not_resolve_placeholder",
        _C.CONFIG_ENV,
        r"Could not resolve placeholder",
        3,
        "strong_indicator",
    ),
    _rule(
        "config_env.env_var_not_set",
        _C.CONFIG_ENV,
        r"(?i:environment variable)[^\n]{0,100}?\bnot set\b",
        3,
        "strong_indicator",
    ),
    _rule(
        "config_env.failed_to_bind_properties",
        _C.CONFIG_ENV,
        r"Failed to bind properties",
        3,
        "strong_indicator",
    ),
    _rule("config_env.required_property", _C.CONFIG_ENV, r"\brequired property\b", 2, "indicator"),
    _rule(
        "config_env.app_failed_to_start_placeholder",
        _C.CONFIG_ENV,
        r"APPLICATION FAILED TO START[\s\S]{0,600}?\bplaceholder\b",
        3,
        "strong_indicator",
    ),
)

_GENERIC: Final = (
    _rule(
        "generic.process_exit_code",
        None,
        r"##\[error\]Process completed with exit code [1-9]\d{0,4}",
        1,
        "generic_failure",
    ),
    _rule("generic.build_failure", None, r"\bBUILD FAILURE\b", 1, "generic_failure"),
    _rule("generic.failed", None, r"\bFAILED\b", 1, "generic_failure"),
    _rule(
        "generic.failed_to_execute_goal", None, r"\bFailed to execute goal\b", 1, "generic_failure"
    ),
)

#: Default rules in definition order: the five MVP categories, then generic indicators.
DEFAULT_RULES: Final[tuple[ClassificationRule, ...]] = (
    *_COMPILATION_BUILD,
    *_UNIT_TEST,
    *_MISSING_DEPENDENCY,
    *_DOCKER_BUILD,
    *_CONFIG_ENV,
    *_GENERIC,
)


def default_rule_table() -> RuleTable:
    """Return a new table holding the default MVP rules. Callers may register more on it."""
    return RuleTable(DEFAULT_RULES)
