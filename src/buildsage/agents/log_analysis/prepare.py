"""Deterministic preparation for the Log Analysis Agent (task 14.1, FR-11).

``prepare`` runs before any LLM call. It does four things, all deterministic and bounded:

1. **Segment selection.** Segments are ranked by the classification rule weights they match
   (strong indicators first, then total matched weight, then ``stack_trace``, ``failure_message``,
   ``error``, then log order) and kept greedily while they fit a token budget. The selected
   segments are returned in LOG order, with the IDs of the dropped ones. A segment is kept whole
   or dropped whole, because a cut segment would no longer match its evidence ID.
2. **Fact extraction** (:class:`LogFacts`) with bounded regular expressions over the selected text.
3. **Confirmed observations**: one finding per matched log line, restating the line verbatim.
   Causes are never inferred here.
4. **Missing information**: facts expected for the job's category that were not found.

Extraction choices (documented because the contract leaves them open):

* ``exception_type`` / ``message``: the first top-level exception line in log order, then the
  last ``Caused by:`` that follows it before the next top-level exception, that is the ROOT CAUSE
  of the first exception chain. With no exception line, a compiler error message is used for
  ``message``.
* ``failing_test``: ``SimpleClass.method`` of the first failing test in log order.
* ``stack_frames``: ``at`` frames in log order (duplicates dropped, at most ``MAX_FRAMES``) with
  ``symbol`` = ``package.Class.method``. Without ``at`` frames, the first javac location becomes a
  single frame. The runner workspace prefix (``/home/runner/work/<repo>/<repo>/`` or
  ``/github/workspace/``) is stripped to give a repository-relative path. A path without such a
  prefix is kept unchanged.
* ``missing_artifact``: ``groupId:artifactId`` (or the package name for ``package X does not
  exist``); ``missing_version``: the version, when the log gives one.

Log text is untrusted. It only reaches fact fields and finding excerpts (plus the statement that
restates the excerpt), and it is never executed or interpreted.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from buildsage.common.prompting import estimate_tokens
from buildsage.contracts.agents import LogAnalysisInput
from buildsage.contracts.enums import CitationRole, EpistemicStatus, FailureCategory, SourceType
from buildsage.contracts.evidence import Citation
from buildsage.contracts.findings import InvestigationFinding
from buildsage.contracts.pipeline import LogFacts, LogSegment, StackFrame
from buildsage.pipeline.classification.rules import (
    ClassificationRule,
    RuleTable,
    default_rule_table,
)

PRODUCED_BY: Final = "log_analysis.prepare"

#: Longest excerpt (and restated line) in a finding. The contract allows 4000.
MAX_EXCERPT_CHARS: Final = 1000
#: Findings kept per segment (strongest lines first).
MAX_FINDINGS_PER_SEGMENT: Final = 5
#: Stack frames kept in ``LogFacts``.
MAX_FRAMES: Final = 20
#: Lines are cut to this length before regex matching, so no pattern sees a huge line.
MAX_LINE_CHARS: Final = 2000
#: Lines scanned during extraction.
MAX_LINES: Final = 20_000

_KIND_RANK: Final = {"stack_trace": 0, "failure_message": 1, "error": 2}

_EXC_CLASS: Final = r"(?:[A-Za-z_$][\w$]{0,80}\.){1,15}[A-Z][\w$]{0,80}"
_EXC_LINE: Final = re.compile(
    r"^(?:\[ERROR\]\s+)?(?:Exception in thread \"[^\"]{0,100}\"\s+)?"
    rf"(?P<caused>Caused by:\s+)?(?P<cls>{_EXC_CLASS})(?::\s?(?P<msg>.{{0,4000}}))?$"
)
_EXC_SUFFIXES: Final = ("Exception", "Error", "Throwable")
_TEST_TIME: Final = re.compile(
    r"^\[ERROR\]\s+(?P<cls>[\w$.]{1,300})\.(?P<m>[\w$]{1,200})"
    r"(?:\([^)\n]{0,200}\))?\s+Time elapsed:"
)
_TEST_SUMMARY: Final = re.compile(
    r"^\[ERROR\]\s+(?P<cls>[A-Z][\w$]{0,200})\.(?P<m>[\w$]{1,200}):\d{1,7}\b"
)
_TEST_OLD: Final = re.compile(r"^\[ERROR\]\s+(?P<m>[\w$]{1,200})\((?P<cls>[\w$.]{1,300})\)\s")
_FRAME: Final = re.compile(
    r"^\s*at (?:[\w.$@\-]{1,100}/)?(?P<sym>[\w$.<>]{1,300})"
    r"\((?P<file>[\w$.\-]{1,200}\.java):(?P<line>\d{1,7})\)"
)
_JAVAC_BRACKET: Final = re.compile(
    r"(?<!\S)(?P<path>[^\s\[\]]{1,1000}\.java):\[(?P<line>\d{1,7}),\d{1,7}\]\s?(?P<msg>.{0,500})"
)
_JAVAC_COLON: Final = re.compile(
    r"(?<!\S)(?P<path>[^\s:]{1,1000}\.java):(?P<line>\d{1,7}): error: (?P<msg>.{0,500})"
)
_WORKSPACE: Final = re.compile(
    r"^(?:/home/runner/work/[^/]{1,200}/[^/]{1,200}/|/github/workspace/)(?=.)"
)
_COULD_NOT_FIND: Final = re.compile(r"Could not find artifact (?P<coord>\S{1,300})")
_FAILURE_TO_FIND: Final = re.compile(r"Failure to find (?P<coord>\S{1,300})")
_NOT_RESOLVED: Final = re.compile(r"artifacts could not be resolved: (?P<coord>\S{1,300})")
_PACKAGE_MISSING: Final = re.compile(r"\bpackage (?P<pkg>[\w.]{1,200}) does not exist")
_DOCKER_LEGACY: Final = re.compile(r"\bERROR \[(?P<stage>[^\]\n]{1,100})\]\s+(?P<instr>.{1,500})")
_DOCKER_ERR_STEP: Final = re.compile(r"^#(?P<n>\d{1,4}) ERROR:")
_DOCKER_ARROW: Final = re.compile(
    r"^\s*> \[(?P<stage>[^\]\n]{1,100})\]\s+(?P<instr>.{1,500}?):?\s*$"
)
_MANIFEST: Final = re.compile(r"\bmanifest for (?P<img>\S{1,300}) not found")
_RESOLVE_META: Final = re.compile(
    r"failed to solve: (?P<img>\S{1,300}): failed to resolve source metadata"
)
_PULL_DENIED: Final = re.compile(r"\bpull access denied for (?P<img>[^\s,]{1,300})")
_PLACEHOLDER: Final = re.compile(r"Could not resolve placeholder '(?P<name>[^'\n]{1,256})'")
_ENV_NOT_SET: Final = re.compile(
    r"(?i:environment variable)\s+['\"`]?(?P<name>[A-Za-z_][\w.\-]{0,255})['\"`]?"
    r"[^\n]{0,100}?\bnot set\b"
)

#: Facts expected per category. A tuple means "any of these fields satisfies the expectation".
_EXPECTED: Final[dict[FailureCategory, tuple[tuple[str, ...], ...]]] = {
    FailureCategory.COMPILATION_BUILD: (("stack_frames",), ("message",)),
    FailureCategory.UNIT_TEST: (("failing_test",), ("exception_type",), ("stack_frames",)),
    FailureCategory.MISSING_DEPENDENCY: (("missing_artifact",),),
    FailureCategory.DOCKER_BUILD: (("docker_instruction", "docker_stage"),),
    FailureCategory.CONFIG_ENV: (("variable_name",),),
}
_DESCRIPTION: Final = {
    "stack_frames": "source location (file and line) of the error",
    "message": "error message",
    "failing_test": "name of the failing test",
    "exception_type": "exception type",
    "missing_artifact": "missing artifact or package",
    "missing_version": "version of the missing artifact",
    "docker_instruction/docker_stage": "failing Docker instruction or build stage",
    "variable_name": "name of the unresolved variable or property",
}


@dataclass(frozen=True, slots=True)
class PreparedLogAnalysis:
    """Result of :func:`prepare`.

    Attributes:
        selected_segments: Segments that fit the budget, in log order.
        dropped_segment_ids: IDs of the segments that were left out (in log order).
        facts: Facts extracted from the selected segments.
        findings: Deterministic ``confirmed_observation`` findings, each citing a selected
            segment with an excerpt copied from its text.
        missing_information: Expected facts that were not found, as short sentences.
        estimated_tokens: Conservative token estimate of the selected segment text.
    """

    selected_segments: tuple[LogSegment, ...]
    dropped_segment_ids: tuple[str, ...]
    facts: LogFacts
    findings: tuple[InvestigationFinding, ...]
    missing_information: tuple[str, ...]
    estimated_tokens: int


# ----------------------------------------------------------------------------------- selection
def _rank_key(segment: LogSegment, index: int, table: RuleTable) -> tuple[int, int, int, int]:
    strong = 0
    total = 0
    seen: set[str] = set()
    for match in table.match(segment.text):
        rule = match.rule
        if rule.name in seen:
            continue
        seen.add(rule.name)
        total += rule.weight
        if rule.role == "strong_indicator":
            strong = 1
    return (-strong, -total, _KIND_RANK[segment.kind], index)


def select_segments(
    segments: Sequence[LogSegment], budget: int, *, rules: RuleTable | None = None
) -> tuple[tuple[LogSegment, ...], tuple[str, ...]]:
    """Select segments by rule weight within ``budget`` tokens.

    Returns:
        ``(selected, dropped_ids)``. ``selected`` is in log order. Segments that do not fit are
        skipped and later, smaller ones may still be kept.

    Raises:
        ValueError: ``budget`` is negative.
    """
    if budget < 0:
        msg = "budget must not be negative"
        raise ValueError(msg)
    table = rules if rules is not None else default_rule_table()
    ranked = sorted(range(len(segments)), key=lambda i: _rank_key(segments[i], i, table))
    used = 0
    keep: set[int] = set()
    for i in ranked:
        cost = estimate_tokens(segments[i].text)
        if used + cost <= budget:
            used += cost
            keep.add(i)
    selected = tuple(s for i, s in enumerate(segments) if i in keep)
    dropped = tuple(s.segment_id for i, s in enumerate(segments) if i not in keep)
    return selected, dropped


# ---------------------------------------------------------------------------------- extraction
def _cap(value: str | None, limit: int) -> str | None:
    if value is None:
        return None
    value = value[:limit].strip()
    return value or None


def _lines(segments: Sequence[LogSegment]) -> list[str]:
    out: list[str] = []
    for seg in segments:
        for line in seg.text.split("\n"):
            out.append(line[:MAX_LINE_CHARS].rstrip("\r"))
            if len(out) >= MAX_LINES:
                return out
    return out


def _is_exception_class(name: str) -> bool:
    return name.endswith(_EXC_SUFFIXES)


def _exception(lines: Sequence[str]) -> tuple[str | None, str | None]:
    """Root cause of the first exception chain: ``(type, message)``."""
    chain: tuple[str, str | None] | None = None
    for line in lines:
        m = _EXC_LINE.match(line.strip())
        if m is None or not _is_exception_class(m.group("cls")):
            continue
        entry = (m.group("cls"), m.group("msg"))
        if m.group("caused") is None:
            if chain is not None:
                break  # the next top-level exception ends the first chain
            chain = entry
        elif chain is not None:
            chain = entry
    return (chain[0], chain[1]) if chain else (None, None)


def _failing_test(lines: Sequence[str]) -> str | None:
    for line in lines:
        s = line.strip()
        m = _TEST_TIME.match(s)
        if m:
            return f"{m.group('cls').rsplit('.', 1)[-1]}.{m.group('m')}"
        m = _TEST_SUMMARY.match(s)
        if m:
            return f"{m.group('cls')}.{m.group('m')}"
        m = _TEST_OLD.match(s)
        if m:
            return f"{m.group('cls').rsplit('.', 1)[-1]}.{m.group('m')}"
    return None


def _frames(lines: Sequence[str]) -> tuple[StackFrame, ...]:
    frames: list[StackFrame] = []
    seen: set[tuple[str, int, str]] = set()
    for line in lines:
        m = _FRAME.match(line)
        if m is None:
            continue
        key = (m.group("file"), int(m.group("line")), m.group("sym"))
        if key in seen:
            continue
        seen.add(key)
        frames.append(
            StackFrame(
                file=_cap(key[0], 1024),
                line=key[1] if key[1] >= 1 else None,
                symbol=_cap(key[2], 512),
            )
        )
        if len(frames) >= MAX_FRAMES:
            break
    return tuple(frames)


def repository_relative(path: str) -> str:
    """Strip a runner workspace prefix from ``path``. A path without one is returned unchanged."""
    return _WORKSPACE.sub("", path, count=1)


def _compiler_location(lines: Sequence[str]) -> tuple[StackFrame, str | None] | None:
    for line in lines:
        m = _JAVAC_BRACKET.search(line) or _JAVAC_COLON.search(line)
        if m is None:
            continue
        number = int(m.group("line"))
        frame = StackFrame(
            file=_cap(repository_relative(m.group("path")), 1024),
            line=number if number >= 1 else None,
        )
        return frame, _cap(m.group("msg"), 4000)
    return None


def _split_coordinate(coord: str) -> tuple[str | None, str | None]:
    coord = coord.rstrip(",;:.)")
    parts = coord.split(":")
    if len(parts) < 3 or not parts[0] or not parts[1]:
        return None, None
    return f"{parts[0]}:{parts[1]}", parts[-1] or None


def _artifact(lines: Sequence[str]) -> tuple[str | None, str | None]:
    for pattern in (_COULD_NOT_FIND, _FAILURE_TO_FIND, _NOT_RESOLVED):
        for line in lines:
            m = pattern.search(line)
            if m:
                artifact, version = _split_coordinate(m.group("coord"))
                if artifact:
                    return artifact, version
    for line in lines:
        m = _PACKAGE_MISSING.search(line)
        if m:
            return m.group("pkg"), None
    return None, None


def _docker_step(stage: str, instr: str) -> tuple[str | None, str | None]:
    instr = instr.strip().rstrip(":").strip()
    if stage.strip() == "internal":
        prefix = "load metadata for "
        if instr.startswith(prefix):
            return None, f"FROM {instr[len(prefix) :]}"
        return None, instr or None
    return stage.strip(), instr or None


def _docker(lines: Sequence[str]) -> tuple[str | None, str | None]:
    """``(instruction, stage)``."""
    for line in lines:
        m = _DOCKER_LEGACY.search(line)
        if m:
            stage, instr = _docker_step(m.group("stage"), m.group("instr"))
            return instr, stage
    for line in lines:
        m_err = _DOCKER_ERR_STEP.match(line)
        if m_err:
            header = re.compile(
                rf"^#{m_err.group('n')} \[(?P<stage>[^\]\n]{{1,100}})\]\s+(?P<instr>.{{1,500}})$"
            )
            for other in lines:
                h = header.match(other)
                if h:
                    stage, instr = _docker_step(h.group("stage"), h.group("instr"))
                    return instr, stage
            break
    for line in lines:
        m = _DOCKER_ARROW.match(line)
        if m:
            stage, instr = _docker_step(m.group("stage"), m.group("instr"))
            return instr, stage
    for pattern in (_MANIFEST, _RESOLVE_META, _PULL_DENIED):
        for line in lines:
            m = pattern.search(line)
            if m:
                return f"FROM {m.group('img').rstrip(',:')}", None
    return None, None


def _variable(lines: Sequence[str]) -> str | None:
    for line in lines:
        m = _PLACEHOLDER.search(line) or _ENV_NOT_SET.search(line)
        if m:
            return m.group("name")
    return None


def extract_facts(segments: Sequence[LogSegment]) -> LogFacts:
    """Extract :class:`LogFacts` from ``segments`` (taken in the given order)."""
    lines = _lines(segments)
    exc_type, exc_msg = _exception(lines)
    frames = _frames(lines)
    message = exc_msg
    if not frames:
        compiler = _compiler_location(lines)
        if compiler is not None:
            frames = (compiler[0],)
            if exc_type is None and message is None:
                message = compiler[1]
    artifact, version = _artifact(lines)
    instruction, stage = _docker(lines)
    return LogFacts(
        exception_type=_cap(exc_type, 512),
        message=_cap(message, 4000),
        failing_test=_cap(_failing_test(lines), 512),
        stack_frames=frames,
        missing_artifact=_cap(artifact, 512),
        missing_version=_cap(version, 128),
        docker_instruction=_cap(instruction, 1024),
        docker_stage=_cap(stage, 256),
        variable_name=_cap(_variable(lines), 256),
    )


# ----------------------------------------------------------------------------------- findings
def _line_findings(
    segment: LogSegment, job_id: int, table: RuleTable
) -> list[InvestigationFinding]:
    text_lines = segment.text.split("\n")
    first_by_rule: dict[str, tuple[ClassificationRule, int]] = {}
    for match in table.match(segment.text):
        if match.rule.category is None or match.rule.name in first_by_rule:
            continue
        first_by_rule[match.rule.name] = (match.rule, match.line_number)
    best_by_line: dict[int, ClassificationRule] = {}
    for rule, line_no in first_by_rule.values():
        current = best_by_line.get(line_no)
        if current is None or rule.weight > current.weight:
            best_by_line[line_no] = rule
    top = sorted(best_by_line.items(), key=lambda kv: (-kv[1].weight, kv[0]))
    chosen = sorted(top[:MAX_FINDINGS_PER_SEGMENT])
    findings: list[InvestigationFinding] = []
    for line_no, rule in chosen:
        if not 1 <= line_no <= len(text_lines):
            continue
        excerpt = text_lines[line_no - 1].strip()[:MAX_EXCERPT_CHARS].strip()
        if not excerpt:
            continue
        findings.append(
            InvestigationFinding(
                finding_id=f"log.{segment.segment_id}.{rule.name}",
                job_id=job_id,
                source=SourceType.LOG,
                statement=f"The log reports: {excerpt}",
                status=EpistemicStatus.CONFIRMED_OBSERVATION,
                citations=(
                    Citation(
                        evidence_id=segment.segment_id,
                        role=CitationRole.SUPPORTS,
                        observed_excerpt=excerpt,
                    ),
                ),
                produced_by=PRODUCED_BY,
            )
        )
    return findings


# ------------------------------------------------------------------------------ missing info
def missing_information(
    facts: LogFacts, categories: Sequence[FailureCategory], *, has_segments: bool
) -> tuple[str, ...]:
    """List expected facts that ``facts`` lacks. Deterministic, in category then field order."""
    if not has_segments:
        return ("No log segments were available for this job.",)
    out: list[str] = []
    if not categories:
        out.append("No failure category could be determined from the log.")
    for category in categories:
        for group in _EXPECTED.get(category, ()):
            if any(_present(facts, name) for name in group):
                continue
            label = "/".join(group)
            sentence = (
                f"{label}: the {_DESCRIPTION[label]} was not found in the log "
                f"(expected for {category.value})."
            )
            if sentence not in out:
                out.append(sentence)
    if facts == LogFacts():
        out.append("No structured facts could be extracted from the log segments.")
    return tuple(out)


def _present(facts: LogFacts, name: str) -> bool:
    value = getattr(facts, name)
    return bool(value)


# --------------------------------------------------------------------------------------- API
def prepare(
    payload: LogAnalysisInput, *, budget: int, rules: RuleTable | None = None
) -> PreparedLogAnalysis:
    """Select segments, extract facts, build deterministic findings and list missing facts.

    Args:
        payload: The agent input (one job, its classification and redacted segments).
        budget: Token budget for the selected segment text (see ``estimate_tokens``).
        rules: Classification rule table. Defaults to ``default_rule_table()``.

    Raises:
        ValueError: ``budget`` is negative.
    """
    table = rules if rules is not None else default_rule_table()
    selected, dropped = select_segments(payload.segments, budget, rules=table)
    facts = extract_facts(selected)
    findings: list[InvestigationFinding] = []
    for segment in selected:
        findings.extend(_line_findings(segment, payload.job.job_id, table))
    return PreparedLogAnalysis(
        selected_segments=selected,
        dropped_segment_ids=dropped,
        facts=facts,
        findings=tuple(findings),
        missing_information=missing_information(
            facts, payload.classification.categories, has_segments=bool(selected)
        ),
        estimated_tokens=sum(estimate_tokens(s.text) for s in selected),
    )
