"""Unit tests for the error pattern library (task 7.2)."""

from __future__ import annotations

import re

import pytest

from buildsage.pipeline.logs.patterns import (
    ERROR_PATTERNS,
    MAX_SCAN_CHARS,
    ErrorPattern,
    match_line,
)

POSITIVE: dict[str, str] = {
    "java.stack_frame": "\tat com.example.Service.createOrder(Service.java:25)",
    "java.caused_by": "Caused by: java.lang.NullPointerException: boom",
    "java.frames_omitted": "\t... 41 more",
    "java.exception": 'java.lang.NullPointerException: Cannot invoke "x" because "y" is null',
    "java.thread_exception": 'Exception in thread "main" java.lang.IllegalStateException',
    "java.spring_error_log": "2026-01-15T10:23:42.071Z ERROR 2481 --- [main] o.s.SpringApp",
    "maven.error": "[ERROR] COMPILATION ERROR : ",
    "maven.build_failure": "[INFO] BUILD FAILURE",
    "maven.resolve_dependencies": "Could not resolve dependencies for project com.example:app",
    "maven.failed_goal": "Failed to execute goal org.apache.maven.plugins:maven-compiler-plugin",
    "gradle.build_failed": "FAILURE: Build failed with an exception.",
    "gradle.could_not_resolve": "> Could not resolve org.apache.commons:commons-lang3:99.0.0.",
    "javac.error": "Foo.java:3: error: ';' expected",
    "javac.compilation_error": "COMPILATION ERROR",
    "javac.cannot_find_symbol": "Foo.java:[18,13] cannot find symbol",
    "javac.incompatible_types": "incompatible types: String cannot be converted to Order",
    "javac.package_missing": "package org.apache.commons.lang3 does not exist",
    "javac.token_expected": "Foo.java:[29,43] ';' expected",
    "junit.tests_failed": "Tests run: 3, Failures: 1, Errors: 0, Skipped: 0",
    "junit.tests_errored": "Tests run: 3, Failures: 0, Errors: 2, Skipped: 0",
    "junit.failed": "OrderServiceTest > cancelOrder FAILED",
    "junit.failure_marker": "Time elapsed: 0.019 s  <<< FAILURE!",
    "junit.assertion_error": "org.opentest4j.AssertionFailedError: expected: <A> but was: <B>",
    "junit.expected_but_was": "expected: <CANCELLED> but was: <NEW>",
    "docker.error_step": "ERROR [stage-1 3/3] COPY app.jar app.jar",
    "docker.buildkit_error": '#9 ERROR: failed to calculate checksum of ref: "/a.jar": not found',
    "docker.error_line": "ERROR: failed to solve: maven:3.9: not found",
    "docker.failed_to_solve": "failed to solve: rpc error",
    "docker.manifest_unknown": "manifest unknown: manifest unknown",
    "docker.copy_failed": "COPY failed: file not found in build context",
    "docker.cache_key": "failed to compute cache key: not found",
    "config.placeholder": "Could not resolve placeholder 'DB_URL' in value \"${DB_URL}\"",
    "config.env_variable": "The environment variable DB_URL is not defined",
    "config.required_property": "Binding failed: required property 'app.name' is missing",
    "python.traceback": "Traceback (most recent call last):",
    "python.frame": '  File "scripts/release_notes.py", line 14, in main',
    "python.exception": "KeyError: 'version'",
    "node.npm_err": "npm ERR! code ELIFECYCLE",
    "node.npm_error": "npm error code ELIFECYCLE",
    "node.module_not_found": "Error: Cannot find module 'left-pad'",
    "node.internal_frame": "    at Module._load (node:internal/modules/cjs/loader:1023:12)",
    "node.js_frame": "    at Object.<anonymous> (/home/runner/work/app/index.js:3:9)",
    "node.elifecycle": "npm ERR! errno ELIFECYCLE",
    "generic.actions_error": "##[error]Something broke",
    "generic.exit_code": "Process completed with exit code 1.",
    "generic.license_header": "Missing license header: src/main/java/A.java",
}

BENIGN: list[str] = [
    "",
    "Downloading from central: https://repo/error-prone-annotations/2.18.0/error-prone-annotations.jar",
    "Downloaded from central: error-prone-annotations-2.18.0.jar (19 kB)",
    "[INFO] Tests run: 3, Failures: 0",
    "[INFO] Tests run: 9, Failures: 0, Errors: 0, Skipped: 0",
    "[INFO] BUILD SUCCESS",
    "[INFO] Compiling 4 source files with javac [debug release 17] to target/test-classes",
    "Process completed with exit code 0.",
    "Maven cache is not found",
    "Run actions/checkout@v4",
    "  fetch-depth: 1",
    "Preparing test environment",
    "This is not an error at all",
    "[INFO] Exception handling enabled",
    "Exception handling enabled",
    "Error handling is on",
    "error-prone annotations: error-prone",
    "Traceback is not shown",
    "npm WARN deprecated left-pad@1.3.0",
    "File not found in the cache",
    "a very long line " + "x" * 5000,
]


def test_every_pattern_has_a_unique_name_and_a_positive_example() -> None:
    names = [p.name for p in ERROR_PATTERNS]
    assert len(names) == len(set(names))
    assert set(names) == set(POSITIVE)


@pytest.mark.parametrize("pattern", ERROR_PATTERNS, ids=lambda p: p.name)
def test_pattern_matches_its_positive_example(pattern: ErrorPattern) -> None:
    assert pattern.regex.search(POSITIVE[pattern.name])
    assert pattern.name in {m.name for m in match_line(POSITIVE[pattern.name])}


@pytest.mark.parametrize("line", BENIGN)
def test_benign_lines_match_nothing(line: str) -> None:
    assert match_line(line) == ()


def test_patterns_are_compiled_and_use_known_kinds() -> None:
    for p in ERROR_PATTERNS:
        assert isinstance(p.regex, re.Pattern)
        assert p.kind in {"error", "stack_trace", "failure_message"}
        assert p.tool


def test_pathological_long_lines_are_fast_and_bounded() -> None:
    line = "java." + "a." * 5000 + "!"
    assert match_line(line) == ()
    line = "environment variable " + "x " * 5000
    assert match_line(line) == ()
    assert MAX_SCAN_CHARS == 4096


@pytest.mark.parametrize(
    "line",
    [
        "##[error]Process completed with exit code 1.",
        "##[error]Process completed with exit code 1",
        "##[error]Process completed with exit code 128. ",
    ],
)
def test_actions_error_does_not_match_the_exit_code_restatement(line: str) -> None:
    names = {p.name for p in match_line(line)}
    assert "generic.actions_error" not in names
    assert "generic.exit_code" in names


@pytest.mark.parametrize(
    "line",
    [
        "##[error]Cannot find module 'foo'",
        "##[error]The process '/usr/bin/git' failed with exit code 128",
        "##[error]Process completed with exit code 1. See logs",
    ],
)
def test_actions_error_matches_any_other_error_text(line: str) -> None:
    assert "generic.actions_error" in {p.name for p in match_line(line)}


def test_actions_error_needs_non_empty_text() -> None:
    assert "generic.actions_error" not in {p.name for p in match_line("##[error]")}


def test_javascript_frame_does_not_match_java_frames() -> None:
    java = "\tat com.x.Y.z(Y.java:1)"
    assert "node.js_frame" not in {p.name for p in match_line(java)}
    assert "java.stack_frame" in {p.name for p in match_line(java)}
    js = "    at Object.<anonymous> (/work/app/index.js:3:9)"
    assert "node.js_frame" in {p.name for p in match_line(js)}


@pytest.mark.parametrize(
    "line",
    [
        "    at /work/app/index.js:3:9",
        "    at async /work/app/index.js:3:9",
        "    at new Foo (/work/app/index.js:3:9)",
    ],
)
def test_javascript_frame_variants(line: str) -> None:
    assert "node.js_frame" in {p.name for p in match_line(line)}


def test_python_and_node_rows_are_generic_kinds() -> None:
    by_name = {p.name: p for p in ERROR_PATTERNS}
    assert by_name["python.traceback"].kind == "stack_trace"
    assert by_name["python.frame"].kind == "stack_trace"
    assert by_name["node.js_frame"].kind == "stack_trace"
    assert by_name["node.elifecycle"].kind == "failure_message"
    assert {by_name[n].tool for n in by_name if n.startswith("python.")} == {"python"}
    assert {by_name[n].tool for n in by_name if n.startswith("node.")} == {"node"}
