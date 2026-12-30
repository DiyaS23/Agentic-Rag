"""Fixture-based unit tests for the error segmenter (task 7.2)."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import pytest

from buildsage.pipeline.logs.normalize import NormalizedLine, normalize_log
from buildsage.pipeline.logs.segmenter import (
    RawSegment,
    SegmenterConfig,
    SegmentStream,
    segment_lines,
)

DATASET = Path(__file__).resolve().parents[3] / "datasets" / "dev_a"
SCENARIOS = sorted((DATASET / "scenarios").glob("*/scenario.json"))


def _lines(*texts: str) -> list[NormalizedLine]:
    return [NormalizedLine(original_line=i, text=t) for i, t in enumerate(texts, start=1)]


def _segment_log(path: Path) -> tuple[RawSegment, ...]:
    return segment_lines(normalize_log(path.read_bytes()).lines).segments


def _fixture_logs(scenario_id: str) -> list[Path]:
    return sorted((DATASET / "github" / scenario_id / "logs").glob("*.txt"))


def _text(segments: tuple[RawSegment, ...]) -> str:
    return "\n".join(line.text for s in segments for line in s.lines)


@pytest.mark.parametrize("path", SCENARIOS, ids=lambda p: p.parent.name)
def test_every_log_indicator_falls_inside_a_segment(path: Path) -> None:
    scenario = json.loads(path.read_text())
    logs = _fixture_logs(scenario["scenario_id"])
    assert logs
    text = "\n".join(_text(_segment_log(log)) for log in logs)
    for indicator in scenario["log_indicators"]:
        assert indicator in text, indicator


def test_insufficient_evidence_log_yields_only_the_exit_code_segment() -> None:
    (log,) = _fixture_logs("insufficient_evidence_silent_failure")
    (segment,) = _segment_log(log)
    assert segment.kind == "failure_message"
    assert set(segment.matched_rules) == {"generic.exit_code"}
    assert any("Process completed with exit code 1" in line.text for line in segment.lines)


def test_npe_stack_trace_is_contiguous_with_caused_by_and_more() -> None:
    (log,) = _fixture_logs("unit_test_npe_null_customer")
    (segment,) = _segment_log(log)
    assert segment.kind == "stack_trace"
    texts = [line.text for line in segment.lines]
    npe = texts.index(next(t for t in texts if t.startswith("java.lang.NullPointerException")))
    caused = next(i for i, t in enumerate(texts) if t.startswith("Caused by:"))
    more = next(i for i, t in enumerate(texts) if t.strip() == "... 3 more")
    assert npe < caused < more
    assert texts[npe + 1].startswith("\tat ")
    assert all(t.startswith("\tat ") for t in texts[npe + 1 : npe + 6])
    assert texts[caused - 1].startswith("\tat ")
    assert texts[caused + 1].startswith("\tat ")
    assert texts[more - 1].startswith("\tat ")
    # original numbers are contiguous and match the raw log
    numbers = [line.original_line for line in segment.lines]
    assert numbers == list(range(segment.start_line, segment.end_line + 1))


def test_category_fixtures_produce_expected_kinds_and_rules() -> None:
    expected = {
        "compilation_build_missing_semicolon": ("javac.token_expected", "maven.build_failure"),
        "missing_dependency_unresolvable_version": ("maven.resolve_dependencies",),
        "config_env_missing_db_url": ("config.placeholder", "java.caused_by"),
        "docker_build_bad_base_image_tag": ("docker.failed_to_solve", "docker.buildkit_error"),
        "unit_test_wrong_cancel_status": ("junit.expected_but_was", "junit.tests_failed"),
        "unsupported_license_check_failure": ("generic.license_header",),
    }
    for scenario_id, rules in expected.items():
        (log,) = _fixture_logs(scenario_id)
        found = {r for s in _segment_log(log) for r in s.matched_rules}
        assert set(rules) <= found, scenario_id


def test_every_error_line_in_every_fixture_is_captured() -> None:
    from buildsage.pipeline.logs.patterns import match_line

    for log in sorted((DATASET / "github").glob("*/logs/*.txt")):
        lines = normalize_log(log.read_bytes()).lines
        covered = {
            n for s in segment_lines(lines).segments for n in range(s.start_line, s.end_line + 1)
        }
        for line in lines:
            if match_line(line.text):
                assert line.original_line in covered, (log.name, line)


def test_step_attribution_from_group_markers() -> None:
    lines = _lines(
        "##[group]Run mvn test",
        "[INFO] fine",
        "[ERROR] first",
        "##[endgroup]",
        *["noise"] * 10,
        "[ERROR] outside any step",
        "##[group]Run docker build",
        "ERROR: failed to solve",
    )
    result = segment_lines(lines, SegmenterConfig(context_before=0, context_after=0))
    assert [s.step_name for s in result.segments] == ["Run mvn test", None, "Run docker build"]


def test_step_comes_from_first_line_including_context() -> None:
    lines = _lines("##[group]Build", "ctx", "[ERROR] x", "##[endgroup]", "n", "n", "n", "n", "n")
    (segment,) = segment_lines(lines, SegmenterConfig(context_before=2)).segments
    assert segment.start_line == 1
    assert segment.step_name == "Build"


def test_overlapping_and_adjacent_windows_are_merged() -> None:
    lines = _lines(*["n"] * 5, "[ERROR] a", "n", "n", "n", "[ERROR] b", *["n"] * 10, "[ERROR] c")
    cfg = SegmenterConfig(context_before=2, context_after=2)
    result = segment_lines(lines, cfg)
    # a at 6 and b at 10 are 3 lines apart (<= 4), so they merge. c is far away.
    first = result.segments[0]
    assert (first.start_line, first.end_line) == (4, 12)
    assert first.matched_rules == ("maven.error",)
    assert len(result.segments) == 2


def test_windows_separated_by_more_than_the_context_are_split() -> None:
    lines = _lines("[ERROR] a", *["n"] * 5, "[ERROR] b")
    result = segment_lines(lines, SegmenterConfig(context_before=1, context_after=1))
    assert [(s.start_line, s.end_line) for s in result.segments] == [(1, 2), (6, 7)]


def test_segment_cap_reports_truncation() -> None:
    lines = _lines(*(["[ERROR] e", "n", "n", "n", "n", "n"] * 5))
    result = segment_lines(lines, SegmenterConfig(max_segments=3))
    assert len(result.segments) == 3
    assert result.truncated is True
    exact = segment_lines(lines, SegmenterConfig(max_segments=5))
    assert len(exact.segments) == 5
    assert exact.truncated is False


def test_default_cap_comes_from_settings() -> None:
    assert SegmenterConfig().max_segments == 200


def test_empty_and_clean_input_yield_nothing() -> None:
    assert segment_lines([]).segments == ()
    result = segment_lines(_lines("a", "b", "c"))
    assert result.segments == ()
    assert result.truncated is False


def test_single_pass_over_an_iterator() -> None:
    consumed = 0

    def gen() -> object:
        nonlocal consumed
        for i in range(1, 10_000):
            consumed = i
            yield NormalizedLine(i, "[ERROR] boom" if i == 5 else "noise")

    stream = SegmentStream(gen(), SegmenterConfig())  # type: ignore[arg-type]
    first = next(iter(stream))
    assert (first.start_line, first.end_line) == (3, 7)
    assert consumed <= 10  # the segment was emitted before the rest was read


def test_kind_priority_and_end_of_stream_segment() -> None:
    lines = _lines("[INFO] BUILD FAILURE")
    (segment,) = segment_lines(lines).segments
    assert segment.kind == "failure_message"
    (segment,) = segment_lines(_lines("[ERROR] plain")).segments
    assert segment.kind == "error"


def test_cap_keeps_the_end_of_the_log() -> None:
    # 250 windows of noise, then the tool summary and the exit-code line.
    texts = [f"[ERROR] noise {i}" if j == 0 else "n" for i in range(250) for j in range(10)]
    texts += ["[INFO] BUILD FAILURE", *["n"] * 6, "##[error]Process completed with exit code 1."]
    result = segment_lines(_lines(*texts), SegmenterConfig(max_segments=200))
    segs = result.segments
    assert result.truncated is True
    assert len(segs) == 200
    assert any("BUILD FAILURE" in line.text for s in segs for line in s.lines)
    assert any("exit code 1" in line.text for s in segs for line in s.lines)
    assert segs[0].start_line == 1
    assert all(a.end_line < b.start_line for a, b in itertools.pairwise(segs))


def test_cap_tail_is_bounded_by_tail_keep() -> None:
    texts = [t for i in range(30) for t in (f"[ERROR] e{i}", "n", "n", "n", "n", "n")]
    cfg = SegmenterConfig(max_segments=8, tail_keep=3)
    result = segment_lines(_lines(*texts), cfg)
    assert result.truncated is True
    assert len(result.segments) == 8
    starts = [s.start_line for s in result.segments]
    assert starts == sorted(starts)
    kept = [
        next(ln.text for ln in s.lines if ln.text.startswith("[ERROR]")) for s in result.segments
    ]
    assert kept == [f"[ERROR] e{i}" for i in (0, 1, 2, 3, 4, 27, 28, 29)]


def test_under_the_cap_is_unaffected_by_tail_keep() -> None:
    lines = _lines(*(["[ERROR] e", "n", "n", "n", "n", "n"] * 5))
    base = segment_lines(lines, SegmenterConfig(max_segments=5))
    assert base.truncated is False
    assert len(base.segments) == 5
    assert segment_lines(lines, SegmenterConfig(max_segments=50, tail_keep=7)) == base


def test_tail_keep_default_and_validation() -> None:
    assert SegmenterConfig().tail_keep == 10
    assert SegmenterConfig(max_segments=3).tail_keep == 1
    assert SegmenterConfig(max_segments=1).tail_keep == 0
    assert SegmenterConfig(max_segments=8).tail_keep == 2
    for bad in (
        {"max_segments": 5, "tail_keep": 5},
        {"max_segments": 5, "tail_keep": -1},
        {"max_segments": 1, "tail_keep": 1},
    ):
        with pytest.raises(ValueError, match="tail_keep"):
            SegmenterConfig(**bad)  # type: ignore[arg-type]
