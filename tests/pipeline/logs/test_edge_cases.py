"""Edge-case and memory tests for log preprocessing (task 7.7; FR-04.8, FR-04.9, NFR-24.4, 26.9).

Every hostile input goes through ``LogProcessor`` and must yield a valid ``ProcessedLog`` without
an exception. Memory is measured with ``tracemalloc``:

* The streaming path (``iter_normalized_lines`` + ``SegmentStream`` over a lazily generated log)
  never holds the whole log, so its peak must stay far below the log size.
* ``LogProcessor.process`` takes ``bytes``, so the caller already holds the whole input. The test
  builds the input before ``tracemalloc`` starts and bounds only the processor's *additional*
  peak. That peak still includes ``line_index`` (one int per line) and the segments, so the bound
  is a multiple of the input size, not a streaming bound.

The streaming bound can be overridden with ``BUILDSAGE_TEST_MAX_PEAK_BYTES`` and the processor
bound with ``BUILDSAGE_TEST_MAX_PROCESSOR_PEAK_BYTES``.
"""

from __future__ import annotations

import json
import os
import tracemalloc
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from buildsage.common.settings import Settings
from buildsage.contracts.pipeline import ProcessedLog
from buildsage.pipeline.logs.normalize import iter_normalized_lines
from buildsage.pipeline.logs.processor import LogProcessor, ProcessingResult
from buildsage.pipeline.logs.segmenter import SegmenterConfig, SegmentStream

if TYPE_CHECKING:
    from collections.abc import Iterator

# Measured peaks on the ~9.6 MB manifest recipe: streaming ~0.35 MB, processor ~5.8 MB.
MAX_PEAK_BYTES = int(os.environ.get("BUILDSAGE_TEST_MAX_PEAK_BYTES", 4 * 1024 * 1024))
MAX_PROCESSOR_PEAK_BYTES = int(
    os.environ.get("BUILDSAGE_TEST_MAX_PROCESSOR_PEAK_BYTES", 24 * 1024 * 1024)
)

_ERRORS_DIR = Path(__file__).resolve().parents[3] / "datasets" / "dev_a" / "github" / "_errors"
_CHUNK = 64 * 1024
_RUN_ID = 1
_JOB_ID = 2


def _process(raw: bytes, processor: LogProcessor | None = None) -> ProcessingResult:
    proc = processor or LogProcessor(settings=Settings())
    result = proc.process(raw, run_id=_RUN_ID, job_id=_JOB_ID)
    assert isinstance(result.processed, ProcessedLog)
    assert result.processed.status in {"ok", "no_segments"}
    if result.processed.status == "no_segments":
        assert result.processed.reason
        assert result.processed.segments == ()
    assert len(result.evidence) == len(result.processed.segments)
    return result


def _recipe() -> dict[str, Any]:
    manifest = json.loads((_ERRORS_DIR / "manifest.json").read_text(encoding="utf-8"))
    entry = next(e for e in manifest["entries"] if e["id"] == "oversized_log")
    return entry["body_recipe"]


def _oversized_lines(recipe: dict[str, Any]) -> Iterator[bytes]:
    """Yield the manifest's oversized log one line at a time (never materialised)."""
    yield from (f"{line}\n".encode() for line in recipe["head_lines"])
    start = recipe["start_timestamp"]
    prefix = start[: start.index(".")]
    template: str = recipe["repeat_line"]
    for n in range(1, recipe["count"] + 1):
        ms = n % 1000
        sec = (n // 1000) % 60
        stamp = f"{prefix[:-2]}{sec:02d}.{ms:03d}0000Z"
        yield f"{stamp} {template.replace('{n}', str(n))}\n".encode()
    last = len(recipe["tail_lines"]) - 1
    for i, line in enumerate(recipe["tail_lines"]):
        yield (line if i == last else f"{line}\n").encode()


def _rechunk(lines: Iterator[bytes]) -> Iterator[bytes]:
    buf = bytearray()
    for line in lines:
        buf += line
        while len(buf) >= _CHUNK:
            yield bytes(buf[:_CHUNK])
            del buf[:_CHUNK]
    if buf:
        yield bytes(buf)


# --- Edge cases ----------------------------------------------------------------------------


def test_empty_log() -> None:
    result = _process(b"")
    assert result.processed.reason == "empty log"
    assert result.processed.line_count == 0


def test_empty_log_fixture() -> None:
    result = _process((_ERRORS_DIR / "empty_log.txt").read_bytes())
    assert result.processed.status == "no_segments"
    assert result.processed.line_count == 0


def test_binary_log_fixture() -> None:
    result = _process((_ERRORS_DIR / "binary_log.bin").read_bytes())
    assert result.processed.status == "no_segments"
    assert result.processed.reason is not None


def test_random_undecodable_bytes() -> None:
    raw = bytes((0x80 + (i * 37) % 0x80) for i in range(5000))  # continuation/lead bytes only
    result = _process(raw)
    assert result.processed.status == "no_segments"
    assert result.processed.reason is not None
    assert "undecodable" in result.processed.reason


def test_only_carriage_returns() -> None:
    result = _process(b"\r" * 1000)
    assert result.processed.status == "no_segments"


def test_single_enormous_line() -> None:
    raw = b"x" * 3_000_000
    result = _process(raw)
    assert result.processed.status == "no_segments"
    assert result.processed.line_count == 1


def test_single_enormous_error_line_is_cut_not_crashed() -> None:
    raw = b"[ERROR] " + b"y" * 500_000
    result = _process(raw)
    assert result.processed.status == "ok"
    assert result.text_truncated
    assert all(len(s.text) <= 100_000 for s in result.processed.segments)


def test_very_many_short_lines() -> None:
    raw = b"a\n" * 200_000
    result = _process(raw)
    assert result.processed.line_count == 200_000
    assert result.processed.line_index[-1] == 200_000


def test_only_ansi_escapes() -> None:
    raw = (b"\x1b[31m\x1b[0m\x1b[1;32m\x1b]0;title\x07\n") * 50
    result = _process(raw)
    assert result.processed.status == "no_segments"
    assert result.processed.line_count == 50


def test_nul_beyond_sniff_window_does_not_crash() -> None:
    raw = b"ok line\n" * 2000 + b"mid\x00dle\n" + b"[ERROR] boom\n"
    assert raw.index(b"\x00") > 8 * 1024
    result = _process(raw)
    assert result.processed.status == "ok"
    assert result.processed.line_count == 2002


def test_segment_cap_sets_truncated_and_keeps_full_line_index() -> None:
    cap = 5
    lines = []
    for i in range(cap + 20):
        lines.extend([f"[ERROR] failure {i}", *(f"noise {j}" for j in range(10))])
    raw = ("\n".join(lines) + "\n").encode()
    proc = LogProcessor(settings=Settings(), segmenter_config=SegmenterConfig(max_segments=cap))
    result = _process(raw, proc)
    assert result.segments_truncated
    assert len(result.processed.segments) == cap
    assert result.processed.line_count == len(lines)
    assert result.processed.line_index == tuple(range(1, len(lines) + 1))


def test_oversized_manifest_recipe_in_memory() -> None:
    recipe = _recipe()
    raw = b"".join(_oversized_lines(recipe))
    assert len(raw) > Settings().max_log_bytes * 0.8
    # The bytes are a stand-in for a truncated copy; the failure lines sit at the very end.
    result = _process(raw)
    assert result.processed.status == "ok"
    assert result.processed.line_count == recipe["count"] + len(recipe["head_lines"]) + len(
        recipe["tail_lines"]
    )
    texts = "\n".join(s.text for s in result.processed.segments)
    assert "Compilation failure" in texts


# --- Memory --------------------------------------------------------------------------------


def _peak(fn: Any) -> tuple[int, Any]:
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        out = fn()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak, out


@pytest.mark.slow
def test_streaming_normalizer_and_segmenter_peak_memory() -> None:
    recipe = _recipe()

    def run() -> tuple[int, int, int]:
        total = 0
        count = 0

        def counted() -> Iterator[bytes]:
            nonlocal total
            for chunk in _rechunk(_oversized_lines(recipe)):
                total += len(chunk)
                yield chunk

        def lines() -> Iterator[Any]:
            nonlocal count
            for line in iter_normalized_lines(counted()):
                count += 1
                yield line

        stream = SegmentStream(lines())
        segments = sum(1 for _ in stream)
        return total, count, segments

    peak, (total, count, segments) = _peak(run)
    print(f"streaming: input={total} bytes, peak={peak} bytes")  # noqa: T201
    assert total > 8_000_000
    assert count == recipe["count"] + len(recipe["head_lines"]) + len(recipe["tail_lines"])
    assert segments >= 1
    assert peak < MAX_PEAK_BYTES
    assert peak < total  # sanity: the log was streamed, not held


@pytest.mark.slow
def test_processor_additional_peak_memory() -> None:
    raw = b"".join(_oversized_lines(_recipe()))  # built before tracing: the caller's own copy
    peak, result = _peak(lambda: _process(raw))
    print(f"processor: input={len(raw)} bytes, additional peak={peak} bytes")  # noqa: T201
    assert result.processed.status == "ok"
    assert peak < MAX_PROCESSOR_PEAK_BYTES
