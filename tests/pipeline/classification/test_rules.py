"""Unit tests for the classification rule table (task 8.1)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from buildsage.contracts.enums import FailureCategory
from buildsage.pipeline.classification.rules import (
    DEFAULT_RULES,
    ClassificationRule,
    RuleTable,
    default_rule_table,
)

C = FailureCategory
DATASET = Path(__file__).resolve().parents[3] / "datasets" / "dev_a"

# rule name -> (positive example, negative example)
EXAMPLES: dict[str, tuple[str, str]] = {
    "compilation.compilation_error": ("[ERROR] COMPILATION ERROR : ", "[INFO] Compiling 12 files"),
    "compilation.compilation_failure": (
        "maven-compiler-plugin:3.11.0:compile: Compilation failure",
        "[INFO] Compilation succeeded",
    ),
    "compilation.javac_error": (
        "src/Main.java:12: error: ';' expected",
        "Downloading from central: https://repo/error_prone/1.0/error_prone.jar",
    ),
    "compilation.error_colon": ("Main.java uses a bad call, error: bad call", "error_prone is on"),
    "compilation.cannot_find_symbol": ("[ERROR] ...:[18,13] cannot find symbol", "found symbol"),
    "compilation.incompatible_types": (
        "[ERROR] incompatible types: String cannot be converted to int",
        "compatible types",
    ),
    "compilation.expected_token": (
        "[ERROR] /w/OrderService.java:[29,43] ';' expected",
        "[ERROR] OrderService.java line 29 ok",
    ),
    "unit_test.surefire_failures": (
        "[ERROR] Tests run: 3, Failures: 1, Errors: 0, Skipped: 0",
        "[INFO] Tests run: 5, Failures: 0, Errors: 0, Skipped: 0",
    ),
    "unit_test.surefire_errors": (
        "[ERROR] Tests run: 3, Failures: 0, Errors: 2, Skipped: 0",
        "[INFO] Tests run: 5, Failures: 0, Errors: 0, Skipped: 0",
    ),
    "unit_test.test_failure_marker": (
        "t  Time elapsed: 0.019 s  <<< FAILURE!",
        "[INFO] Tests run: 5, Failures: 0, Errors: 0",
    ),
    "unit_test.assertion_failed": (
        "org.opentest4j.AssertionFailedError: expected",
        "assertion passed",
    ),
    "unit_test.expected_but_was": (
        "expected: <CANCELLED> but was: <NEW>",
        "expected: <CANCELLED> and got NEW",
    ),
    "unit_test.test_stack_frame": (
        "\tat com.example.orders.service.OrderServiceTest.create(OrderServiceTest.java:38)",
        "\tat com.example.orders.service.OrderService.create(OrderService.java:25)",
    ),
    "missing_dependency.could_not_resolve_dependencies": (
        "Could not resolve dependencies for project a:b:jar:1",
        "Resolved 4 dependencies",
    ),
    "missing_dependency.could_not_find_artifact": (
        "Could not find artifact org.apache.commons:commons-lang3:jar:99.0.0 in central",
        "Found artifact org.apache.commons:commons-lang3",
    ),
    "missing_dependency.package_does_not_exist": (
        "[ERROR] /w/CustomerService.java:[5,33] package org.apache.commons.lang3 does not exist",
        "The package exists in the repository",
    ),
    "docker_build.failed_to_solve": ("ERROR: failed to solve: maven:3.9: not found", "solved ok"),
    "docker_build.buildkit_error_step": ("ERROR [stage-1 3/3] COPY a b", "ERROR_CODE [x]"),
    "docker_build.buildkit_step_error": ("#9 ERROR: failed to calculate checksum", "#9 DONE 0.1s"),
    "docker_build.manifest_unknown": ("manifest unknown: manifest unknown", "manifest loaded"),
    "docker_build.copy_failed": ("COPY failed: file not found", "COPY pom.xml ."),
    "docker_build.failed_to_compute_cache_key": (
        "failed to compute cache key: not found",
        "computed cache key",
    ),
    "docker_build.pull_access_denied": (
        "pull access denied for acme/app, repository does not exist",
        "pull complete",
    ),
    "config_env.could_not_resolve_placeholder": (
        "Could not resolve placeholder 'DB_URL' in value \"${DB_URL}\"",
        "Resolved placeholder DB_URL",
    ),
    "config_env.env_var_not_set": (
        "Environment variable DB_URL is not set",
        "Environment variable DB_URL is set",
    ),
    "config_env.failed_to_bind_properties": (
        "Failed to bind properties under 'app.db'",
        "Bound properties under 'app.db'",
    ),
    "config_env.required_property": (
        "Binding failed: required property 'url' is missing",
        "optional property url",
    ),
    "config_env.app_failed_to_start_placeholder": (
        "APPLICATION FAILED TO START\n\nDescription: Could not resolve placeholder 'x'",
        "APPLICATION FAILED TO START\n\nDescription: port 8080 in use",
    ),
    "generic.process_exit_code": (
        "##[error]Process completed with exit code 1.",
        "##[error]Process completed with exit code 0.",
    ),
    "generic.build_failure": ("[INFO] BUILD FAILURE", "[INFO] BUILD SUCCESS"),
    "generic.failed": ("step FAILED", "failed quietly"),
    "generic.failed_to_execute_goal": ("[ERROR] Failed to execute goal x", "Executing goal x"),
}


def _names(text: str, table: RuleTable | None = None) -> set[str]:
    return {m.rule.name for m in (table or default_rule_table()).match(text)}


def test_every_default_rule_has_examples() -> None:
    assert {r.name for r in DEFAULT_RULES} == set(EXAMPLES)


@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_rule_positive_and_negative(name: str) -> None:
    positive, negative = EXAMPLES[name]
    assert name in _names(positive)
    assert name not in _names(negative)


def test_every_category_has_rules_and_only_mvp_categories() -> None:
    categories = {r.category for r in DEFAULT_RULES}
    assert categories == {*FailureCategory, None}
    assert len(FailureCategory) == 5


def test_generic_rules_have_no_category_and_others_do() -> None:
    for rule in DEFAULT_RULES:
        assert (rule.category is None) == (rule.role == "generic_failure")


def test_benign_lines_match_nothing() -> None:
    text = (
        "[INFO] Tests run: 5, Failures: 0, Errors: 0, Skipped: 0\n"
        "Downloading from central: https://repo.maven.apache.org/error_prone/2.0/x.pom\n"
    )
    assert default_rule_table().match(text) == ()


def test_match_is_deterministic_ordered_and_numbered() -> None:
    text = "[INFO] BUILD FAILURE\nCOMPILATION ERROR\nCOMPILATION ERROR\n"
    table = default_rule_table()
    first = table.match(text)
    assert first == table.match(text)
    assert [(m.rule.name, m.line_number) for m in first] == [
        ("compilation.compilation_error", 2),
        ("compilation.compilation_error", 3),
        ("generic.build_failure", 1),
    ]


def test_match_count_per_rule_is_bounded() -> None:
    assert len(default_rule_table().match("COMPILATION ERROR\n" * 1000)) == 50


def test_patterns_are_compiled_and_handle_long_lines_quickly() -> None:
    assert all(isinstance(r.pattern, re.Pattern) for r in DEFAULT_RULES)
    nasty = "[ERROR] " + "package " * 20000 + "x" * 100000
    default_rule_table().match(nasty)
    default_rule_table().match("APPLICATION FAILED TO START" + " " * 200000)


# ------------------------------------------------------------------ scenario coverage


def _read_log(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _scenario(name: str) -> dict[str, object]:
    data: dict[str, object] = json.loads(
        (DATASET / "scenarios" / name / "scenario.json").read_text(encoding="utf-8")
    )
    return data


def _logs(name: str) -> list[Path]:
    return sorted((DATASET / "github" / name / "logs").glob("*.txt"))


def _category_matches(text: str) -> set[FailureCategory]:
    return {m.rule.category for m in default_rule_table().match(text) if m.rule.category}


SINGLE_CLASSIFIED = [
    p.name
    for p in sorted((DATASET / "scenarios").iterdir())
    if (p / "scenario.json").exists()
    and json.loads((p / "scenario.json").read_text(encoding="utf-8"))["expected_outcome"]
    == "classified"
    and json.loads((p / "scenario.json").read_text(encoding="utf-8"))["expected_category"]
]


@pytest.mark.parametrize("name", SINGLE_CLASSIFIED)
def test_classified_scenario_matches_expected_category(name: str) -> None:
    expected = FailureCategory(_scenario(name)["expected_category"])
    logs = _logs(name)
    assert len(logs) == 1
    assert expected in _category_matches(_read_log(logs[0]))


def test_multiple_failed_jobs_each_match_their_own_category() -> None:
    logs = {p.name: _read_log(p) for p in _logs("multiple_failed_jobs_test_and_docker")}
    assert C.UNIT_TEST in _category_matches(logs["8100000102.txt"])
    assert C.DOCKER_BUILD in _category_matches(logs["8100000103.txt"])
    assert C.UNIT_TEST not in _category_matches(logs["8100000103.txt"])


def test_ambiguous_scenario_matches_both_candidates() -> None:
    cands = {
        FailureCategory(c)
        for c in _scenario("ambiguous_import_or_dependency")["candidate_categories"]
    }  # type: ignore[attr-defined]
    text = _read_log(_logs("ambiguous_import_or_dependency")[0])
    assert cands <= _category_matches(text)


def test_insufficient_evidence_log_matches_only_generic_rules() -> None:
    matches = default_rule_table().match(
        _read_log(_logs("insufficient_evidence_silent_failure")[0])
    )
    assert matches
    assert all(m.rule.role == "generic_failure" for m in matches)


def test_unsupported_license_check_log_matches_only_generic_rules() -> None:
    matches = default_rule_table().match(_read_log(_logs("unsupported_license_check_failure")[0]))
    assert matches
    assert all(m.rule.category is None for m in matches)


# ------------------------------------------------------------------ registration


def _rule(name: str = "x.rule", **kw: object) -> ClassificationRule:
    args: dict[str, object] = {
        "name": name,
        "category": C.UNIT_TEST,
        "pattern": re.compile("zzz"),
        "weight": 1,
        "role": "indicator",
    }
    args.update(kw)
    return ClassificationRule(**args)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad",
    [
        _rule(weight=0),
        _rule(weight=-2),
        _rule(name=""),
        _rule(category=None),  # category rule without category
        _rule(role="generic_failure"),  # generic rule with a category
        _rule(category="made_up"),
        _rule(role="weird"),
    ],
)
def test_registration_rejects_invalid_rules(bad: ClassificationRule) -> None:
    table = default_rule_table()
    before = table.rules
    with pytest.raises(ValueError, match=r"."):
        table.register([bad])
    assert table.rules == before


def test_registration_rejects_duplicate_names_atomically() -> None:
    table = default_rule_table()
    before = table.rules
    with pytest.raises(ValueError, match="duplicate"):
        table.register([_rule("new.one"), _rule(DEFAULT_RULES[0].name)])
    with pytest.raises(ValueError, match="duplicate"):
        table.register([_rule("dup"), _rule("dup")])
    assert table.rules == before


def test_generic_rule_without_category_is_accepted() -> None:
    table = RuleTable()
    table.register([_rule("g.ok", category=None, role="generic_failure")])
    assert [r.name for r in table.rules] == ["g.ok"]


def test_registering_new_rules_leaves_existing_matches_unchanged() -> None:
    mvp_without_config = [r for r in DEFAULT_RULES if r.category is not C.CONFIG_ENV]
    table = RuleTable(mvp_without_config)
    texts = [
        _read_log(p)
        for name in ("config_env_missing_db_url", "unit_test_npe_null_customer")
        for p in _logs(name)
    ]
    before = [table.match(t) for t in texts]
    table.register([r for r in DEFAULT_RULES if r.category is C.CONFIG_ENV])
    after = [table.match(t) for t in texts]
    for old, new in zip(before, after, strict=True):
        assert [m for m in new if m.rule in set(mvp_without_config)] == list(old)
    assert any(m.rule.category is C.CONFIG_ENV for m in after[0])
    # Registered rules come last in definition order.
    assert table.rules[: len(mvp_without_config)] == tuple(mvp_without_config)
