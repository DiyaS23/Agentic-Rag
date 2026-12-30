"""Data-driven error patterns for CI logs (design: Log Preprocessing Module, FR-04).

Every pattern is one row in :data:`ERROR_PATTERNS`. The segmenter treats all rows the same way, so
supporting a new tool means adding rows, not code. A row is ``(name, regex, kind, tool)``:

* ``name``: stable rule ID, recorded in ``LogSegment.matched_rules``.
* ``regex``: compiled once at import. It is searched against one normalized line.
* ``kind``: ``stack_trace`` for stack frames, ``Caused by:`` and ``... N more`` lines,
  ``failure_message`` for summary lines (build failure, test totals, exit code), ``error``
  otherwise.
* ``tool``: the tool the row belongs to (informational).

Regexes are kept linear: no nested unbounded quantifiers, and wildcards inside a line are bounded.
Callers must also bound the text they match (see :data:`MAX_SCAN_CHARS`).

Python and Node.js rows are GENERIC failure evidence only: they let the segmenter keep a traceback
or an npm failure as a segment, so such a job is reported as ``unsupported`` rather than
``unclassified``. They are deliberately NOT mapped to any of the five failure categories, and
``classification/rules.py`` has no rules for them. A Python ``ModuleNotFoundError`` or a Node
``Cannot find module`` is semantically a missing dependency, but category coverage for non-Java
ecosystems is a scope decision (OD-8, Code RAG language scope, pending; the MVP scope is Java).
Recommendation for joint review: decide under OD-8 whether to add Python and Node category rules.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "ERROR_PATTERNS",
    "MAX_SCAN_CHARS",
    "ErrorPattern",
    "PatternKind",
    "match_line",
]

PatternKind = Literal["error", "stack_trace", "failure_message"]

#: Only this many leading characters of a line are matched, which bounds the cost of one line.
MAX_SCAN_CHARS = 4096


@dataclass(frozen=True, slots=True)
class ErrorPattern:
    """One error pattern."""

    name: str
    regex: re.Pattern[str]
    kind: PatternKind
    tool: str


def _p(name: str, pattern: str, kind: PatternKind, tool: str, flags: int = 0) -> ErrorPattern:
    return ErrorPattern(name=name, regex=re.compile(pattern, flags), kind=kind, tool=tool)


_IDENT = r"[A-Za-z_$][\w$]*"

ERROR_PATTERNS: tuple[ErrorPattern, ...] = (
    # --- Java / JVM ---------------------------------------------------------------------------
    _p("java.stack_frame", r"^\s*at\s+[\w$.<>/@\-]+\(", "stack_trace", "java"),
    _p("java.caused_by", r"^\s*Caused by:", "stack_trace", "java"),
    _p(
        "java.frames_omitted",
        r"^\s*\.\.\. \d+ (?:more|common frames omitted)\s*$",
        "stack_trace",
        "java",
    ),
    _p(
        "java.exception",
        rf"^\s*(?:{_IDENT}\.)+{_IDENT}?(?:Exception|Error|Throwable)(?::|\s|$)",
        "error",
        "java",
    ),
    _p("java.thread_exception", r"^\s*Exception in thread \"", "error", "java"),
    _p("java.spring_error_log", r"^\S{1,40}\s+ERROR\s+\d+ ---", "error", "java"),
    # --- Maven --------------------------------------------------------------------------------
    _p("maven.error", r"^\s*\[ERROR\]", "error", "maven"),
    _p("maven.build_failure", r"\bBUILD FAILURE\b", "failure_message", "maven"),
    _p("maven.resolve_dependencies", r"Could not resolve dependencies", "error", "maven"),
    _p("maven.failed_goal", r"Failed to execute goal", "error", "maven"),
    # --- Gradle -------------------------------------------------------------------------------
    _p("gradle.build_failed", r"^\s*FAILURE: Build failed", "failure_message", "gradle"),
    _p("gradle.could_not_resolve", r"^\s*> Could not resolve\b", "error", "gradle"),
    # --- javac --------------------------------------------------------------------------------
    _p("javac.error", r"\berror: ", "error", "javac"),
    _p("javac.compilation_error", r"\bCOMPILATION ERROR\b", "error", "javac"),
    _p("javac.cannot_find_symbol", r"\bcannot find symbol\b", "error", "javac"),
    _p("javac.incompatible_types", r"\bincompatible types\b", "error", "javac"),
    _p("javac.package_missing", r"\bpackage [\w.]{1,200} does not exist\b", "error", "javac"),
    _p("javac.token_expected", r"'.{1,3}' expected", "error", "javac"),
    # --- JUnit / Surefire ---------------------------------------------------------------------
    _p(
        "junit.tests_failed",
        r"\bTests run: \d+, Failures: [1-9]",
        "failure_message",
        "surefire",
    ),
    _p(
        "junit.tests_errored",
        r"\bTests run: \d+, Failures: \d+, Errors: [1-9]",
        "failure_message",
        "surefire",
    ),
    _p("junit.failed", r"\bFAILED\b", "error", "junit"),
    _p("junit.failure_marker", r"<<< (?:FAILURE|ERROR)!", "error", "surefire"),
    _p("junit.assertion_error", r"\bAssertion(?:Failed)?Error\b", "error", "junit"),
    _p("junit.expected_but_was", r"\bexpected: <.{0,200}> but was: <", "error", "junit"),
    # --- Docker / BuildKit --------------------------------------------------------------------
    _p("docker.error_step", r"\bERROR \[", "error", "docker"),
    _p("docker.buildkit_error", r"^#\d+ ERROR\b", "error", "docker"),
    _p("docker.error_line", r"^ERROR: ", "error", "docker"),
    _p("docker.failed_to_solve", r"\bfailed to solve\b", "error", "docker"),
    _p("docker.manifest_unknown", r"\bmanifest unknown\b", "error", "docker"),
    _p("docker.copy_failed", r"\bCOPY failed\b", "error", "docker"),
    _p("docker.cache_key", r"\bfailed to compute cache key\b", "error", "docker"),
    # --- Environment and configuration --------------------------------------------------------
    _p("config.placeholder", r"Could not resolve placeholder", "error", "config"),
    _p(
        "config.env_variable",
        r"environment variable [^\n]{0,200}? (?:not set|is not defined|missing)",
        "error",
        "config",
        re.IGNORECASE,
    ),
    _p("config.required_property", r"\brequired property\b", "error", "config", re.IGNORECASE),
    # --- Python (generic, not mapped to a category; see the module docstring) -----------------
    _p("python.traceback", r"^\s*Traceback \(most recent call last\):", "stack_trace", "python"),
    _p(
        "python.frame",
        r'^\s*File "[^"\n]{1,300}", line \d{1,7}(?:, in [^\n]{1,200})?\s*$',
        "stack_trace",
        "python",
    ),
    # The suffix is required and a prefix is needed before it, so "Error: x" and words such as
    # "error-prone" or "Exception handling enabled" do not match.
    _p(
        "python.exception",
        r"^[A-Za-z_][\w.]{0,150}(?:Error|Exception)(?::\s|:?\s*$)",
        "error",
        "python",
    ),
    # --- Node.js / npm (generic, not mapped to a category; see the module docstring) ----------
    _p("node.npm_err", r"^\s*npm ERR!", "error", "node"),
    _p("node.npm_error", r"^\s*npm error\b", "error", "node"),
    _p("node.module_not_found", r"\bError: Cannot find module\b", "error", "node"),
    _p(
        "node.internal_frame",
        r"(?:^|[\s(])node:internal/[\w/.\-]{1,200}",
        "stack_trace",
        "node",
    ),
    # JavaScript frames end in ``:line:column`` and have no ``.java``, which tells them from Java.
    _p(
        "node.js_frame",
        r"^\s*at (?:async )?(?:[^()\n]{1,200} \()?[^\s()]{1,300}:\d{1,7}:\d{1,7}\)?\s*$",
        "stack_trace",
        "node",
    ),
    _p("node.elifecycle", r"\bELIFECYCLE\b", "failure_message", "node"),
    # --- Generic ------------------------------------------------------------------------------
    # Any ``##[error]`` message, except the bare exit-code restatement, which only repeats the job
    # conclusion and is matched by ``generic.exit_code`` instead.
    _p(
        "generic.actions_error",
        r"##\[error\](?!Process completed with exit code \d+\.?\s*$)\s*\S",
        "failure_message",
        "github-actions",
    ),
    _p(
        "generic.exit_code",
        r"Process completed with exit code [1-9]\d{0,3}\b",
        "failure_message",
        "github-actions",
    ),
    _p(
        "generic.license_header",
        r"\bMissing license header\b",
        "error",
        "generic",
        re.IGNORECASE,
    ),
)


def match_line(text: str) -> tuple[ErrorPattern, ...]:
    """Return every pattern that matches ``text``, in library order.

    Only the first :data:`MAX_SCAN_CHARS` characters are examined.
    """
    scan = text[:MAX_SCAN_CHARS]
    return tuple(p for p in ERROR_PATTERNS if p.regex.search(scan))
