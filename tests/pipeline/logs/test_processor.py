"""Unit tests for the log processor (task 7.3)."""

from __future__ import annotations

import hashlib
import itertools
import logging
from pathlib import Path

import pytest

from buildsage.common.redaction import Redactor
from buildsage.pipeline.logs.normalize import normalize_log
from buildsage.pipeline.logs.processor import (
    MAX_SEGMENT_CHARS,
    LogProcessor,
    process_log,
)
from buildsage.pipeline.logs.segmenter import SegmenterConfig

GITHUB = Path(__file__).resolve().parents[3] / "datasets" / "dev_a" / "github"
LOGS = sorted(GITHUB.glob("*/logs/*.txt"))
RUN_ID = 7100000001

# Built from parts: tests/test_repository_config.py rejects token-shaped literals.
FAKE_GH = "ghp" + "_" + "FAKE" * 9
FAKE_AWS = "AKIA" + "FAKE" * 4
SECRET = "s3cr3t-" + "value-" + "42"


def _job_id(path: Path) -> int:
    return int(path.stem)


def _reread(raw: bytes, start: int, end: int, redactor: Redactor) -> str:
    lines = [n.text for n in normalize_log(raw).lines if start <= n.original_line <= end]
    return redactor.redact_text("\n".join(lines))


@pytest.fixture
def redactor() -> Redactor:
    return Redactor([SECRET])


@pytest.mark.parametrize("path", LOGS, ids=lambda p: p.parent.parent.name)
def test_scenario_logs_validate_and_round_trip(path: Path, redactor: Redactor) -> None:
    raw = path.read_bytes()
    result = process_log(raw, run_id=RUN_ID, job_id=_job_id(path), redactor=redactor)
    processed = result.processed
    assert type(processed).model_validate(processed.model_dump()) == processed
    assert processed.log_sha256 == hashlib.sha256(raw).hexdigest()
    assert processed.line_count == len(processed.line_index) == len(normalize_log(raw).lines)
    assert [e.evidence_id for e in result.evidence] == [s.segment_id for s in processed.segments]
    assert [e.content for e in result.evidence] == [s.text for s in processed.segments]
    for seg in processed.segments:
        assert seg.text == _reread(raw, seg.start_line, seg.end_line, redactor)
    assert not result.text_truncated


@pytest.mark.parametrize("path", LOGS, ids=lambda p: p.parent.parent.name)
def test_fixture_tokens_never_reach_segments_or_evidence(path: Path, redactor: Redactor) -> None:
    result = process_log(path.read_bytes(), run_id=RUN_ID, job_id=_job_id(path), redactor=redactor)
    texts = [s.text for s in result.processed.segments] + [e.content for e in result.evidence]
    for text in texts:
        assert FAKE_GH not in text
        assert FAKE_AWS not in text


def test_fixture_tokens_are_redacted_when_in_a_segment(redactor: Redactor) -> None:
    head = "2026-01-01T00:00:00Z ##[error]build failed"
    raw = f"{head}\nGITHUB_TOKEN: {FAKE_GH}\n{FAKE_AWS}\n".encode()
    result = process_log(raw, run_id=RUN_ID, job_id=5, redactor=redactor)
    assert result.processed.status == "ok"
    assert result.redaction_count >= 2
    joined = "\n".join(s.text for s in result.processed.segments)
    assert FAKE_GH not in joined
    assert FAKE_AWS not in joined
    assert "[REDACTED]" in joined


def test_configured_exact_secret_is_redacted(redactor: Redactor) -> None:
    raw = f"ERROR: login failed using {SECRET} today\n".encode()
    result = process_log(raw, run_id=RUN_ID, job_id=5, redactor=redactor)
    assert result.redaction_count == 1
    assert SECRET not in result.processed.segments[0].text
    assert SECRET not in result.evidence[0].content


def test_default_redactor_uses_settings_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", SECRET)
    result = LogProcessor().process(f"[ERROR] using {SECRET}\n".encode(), run_id=RUN_ID, job_id=5)
    assert SECRET not in result.processed.segments[0].text


def test_insufficient_evidence_scenario_gives_only_generic_failure_message() -> None:
    path = next(GITHUB.glob("insufficient_evidence_silent_failure/logs/*.txt"))
    result = process_log(path.read_bytes(), run_id=RUN_ID, job_id=_job_id(path))
    assert result.processed.segments
    assert {s.kind for s in result.processed.segments} == {"failure_message"}


def test_raw_bytes_are_not_modified() -> None:
    raw = b"\x1b[31mERROR\x1b[0m boom\r\nline2\n"
    before = bytes(raw)
    process_log(raw, run_id=RUN_ID, job_id=5)
    assert raw == before


def test_empty_log() -> None:
    result = process_log(b"", run_id=RUN_ID, job_id=5)
    assert result.processed.status == "no_segments"
    assert result.processed.reason
    assert result.evidence == ()


def test_binary_log_fixture() -> None:
    raw = (GITHUB / "_errors" / "binary_log.bin").read_bytes()
    result = process_log(raw, run_id=RUN_ID, job_id=5)
    assert result.processed.status == "no_segments"
    assert "binary" in (result.processed.reason or "")


def test_undecodable_log() -> None:
    raw = b"\xff\xfe\xfd\xfc" * 500
    result = process_log(raw, run_id=RUN_ID, job_id=5)
    assert result.processed.status == "no_segments"
    assert "undecodable" in (result.processed.reason or "")


def test_log_without_error_lines_is_no_segments_but_keeps_line_index() -> None:
    result = process_log(b"hello\nworld\n", run_id=RUN_ID, job_id=5)
    assert result.processed.status == "no_segments"
    assert result.processed.reason
    assert result.processed.line_index == (1, 2)


def test_hash_is_validated_when_supplied() -> None:
    raw = b"[ERROR] boom\n"
    good = hashlib.sha256(raw).hexdigest()
    assert process_log(raw, run_id=1, job_id=2, log_sha256=good).processed.log_sha256 == good
    with pytest.raises(ValueError, match="log_sha256"):
        process_log(raw, run_id=1, job_id=2, log_sha256="0" * 64)
    other = "0" * 64
    result = LogProcessor(Redactor()).process(
        raw, run_id=1, job_id=2, log_sha256=other, verify_hash=False
    )
    assert result.processed.segments[0].log_sha256 == other


def test_oversized_window_is_split_into_disjoint_bounded_segments() -> None:
    body = "[ERROR] " + "x" * 40_000
    raw = ("\n".join([body] * 7) + "\n").encode()
    result = process_log(raw, run_id=RUN_ID, job_id=5, redactor=Redactor())
    segs = result.processed.segments
    assert len(segs) > 1
    assert all(0 < len(s.text) <= MAX_SEGMENT_CHARS for s in segs)
    assert all(a.end_line < b.start_line for a, b in itertools.pairwise(segs))
    assert not result.text_truncated


def test_single_oversized_line_is_cut_and_flagged() -> None:
    raw = ("[ERROR] " + "y" * 150_000 + "\n").encode()
    result = process_log(raw, run_id=RUN_ID, job_id=5, redactor=Redactor())
    assert len(result.processed.segments[0].text) == MAX_SEGMENT_CHARS
    assert result.text_truncated


def test_segment_cap_still_completes_line_index() -> None:
    raw = ("[ERROR] a\n" + "ok\n" * 10) * 5
    proc = LogProcessor(Redactor(), segmenter_config=SegmenterConfig(max_segments=2))
    result = proc.process(raw.encode(), run_id=RUN_ID, job_id=5)
    assert result.segments_truncated
    assert len(result.processed.segments) == 2
    assert result.processed.line_count == 55


def test_token_in_group_name_is_redacted_everywhere() -> None:
    raw = f"##[group]Run curl -H 'Authorization: token {FAKE_GH}'\n[ERROR] x\n".encode()
    result = process_log(raw, run_id=RUN_ID, job_id=5, redactor=Redactor())
    assert result.processed.segments
    seg = result.processed.segments[0]
    assert seg.step_name is not None
    assert FAKE_GH not in seg.step_name
    assert seg.step_name.startswith("Run curl")
    assert seg.log_ref.step_name is not None
    assert FAKE_GH not in seg.log_ref.step_name
    assert FAKE_GH not in result.evidence[0].model_dump_json()


def test_exact_secret_in_group_name_is_redacted(redactor: Redactor) -> None:
    raw = f"##[group]Run deploy --key {SECRET}\n[ERROR] x\n".encode()
    seg = process_log(raw, run_id=RUN_ID, job_id=5, redactor=redactor).processed.segments[0]
    assert seg.step_name is not None
    assert SECRET not in seg.step_name


def test_key_value_secret_in_group_name_is_redacted() -> None:
    raw = b"##[group]Run deploy password=hunter22secret\n[ERROR] x\n"
    seg = process_log(raw, run_id=RUN_ID, job_id=5, redactor=Redactor()).processed.segments[0]
    assert seg.step_name is not None
    assert "hunter22secret" not in seg.step_name


def test_normal_group_name_is_unchanged() -> None:
    raw = b"##[group]Run mvn -B test\n[ERROR] x\n"
    seg = process_log(raw, run_id=RUN_ID, job_id=5, redactor=Redactor()).processed.segments[0]
    assert seg.step_name == "Run mvn -B test"


def test_bom_log_first_line_group_gives_step_name() -> None:
    raw = "\ufeff2024-05-01T12:34:56Z ##[group]Run build\n[ERROR] x\n".encode()
    seg = process_log(raw, run_id=RUN_ID, job_id=5, redactor=Redactor()).processed.segments[0]
    assert seg.step_name == "Run build"


def test_unexpected_exception_is_logged_by_type_only(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    marker = "marker-" + "content-" + "xyz"

    def boom(*_args: object, **_kwargs: object) -> None:
        raise KeyError(marker)

    proc = LogProcessor(Redactor())
    monkeypatch.setattr(proc, "_process_text", boom)
    raw = f"[ERROR] {marker}\n".encode()
    with caplog.at_level(logging.WARNING, logger="buildsage.pipeline.logs.processor"):
        result = proc.process(raw, run_id=RUN_ID, job_id=5)
    assert result.processed.status == "no_segments"
    records = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(records) == 1
    assert "KeyError" in records[0].getMessage()
    assert marker not in caplog.text
