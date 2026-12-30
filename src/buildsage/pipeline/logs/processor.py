"""Log processor: raw log bytes to a validated ``ProcessedLog`` plus evidence (task 7.3, FR-04).

Pipeline: raw bytes -> normalize (7.1) -> segment (7.2) -> redact segment text -> ``LogSegment``
and ``EvidenceItem``.

Guarantees:

* **Raw log untouched.** The bytes are only read. Nothing is stored or modified here. Every
  segment carries ``run_id``, ``job_id``, ``log_sha256`` and its original line range, so it
  resolves back to the raw log kept behind the ``PipelineLog`` handle (same ``sha256``).
* **Redaction on segment text only.** Normalization stays redaction-free. A segment's text is
  ``redactor.redact_text("\\n".join(normalized lines))``. Re-reading the segment's line range from
  the raw bytes, normalizing and redacting gives exactly that text (the 7.5 round trip).
* **Never raises on log content (FR-04.8).** Empty, binary (NUL byte in the first 8 KB), mostly
  undecodable and otherwise unprocessable logs return ``status="no_segments"`` with a reason.
  Only caller errors raise: an invalid ``run_id``/``job_id``, or a supplied ``log_sha256`` that
  does not match the bytes (pass ``verify_hash=False`` when the bytes are a truncated copy of the
  log that the hash describes).
* **Bounded text.** A segment text is at most ``MAX_SEGMENT_CHARS`` (100,000, the contract limit).
  A longer window is split at line boundaries into several segments with disjoint line ranges.
  A single line longer than the limit is cut after redaction (so a secret is never half kept) and
  ``text_truncated`` is set; such a segment does not satisfy the exact round trip.
* **Step names are redacted too.** ``step_name`` (from ``##[group]Run <command>`` lines) goes
  through the same redactor before the 256-character cut; the evidence ID derives from the
  redacted name.
* **No empty text.** Windows whose redacted text is blank are skipped.
* **Streaming.** Lines are produced lazily in 64 KiB chunks. The processor keeps ``line_index``
  (one int per line) and the open segment, not the whole normalized text. When the segment cap
  stops segmentation, the rest of the log is still scanned to complete ``line_index``.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from buildsage.common.redaction import Redactor
from buildsage.common.settings import Settings
from buildsage.contracts.pipeline import LogSegment, ProcessedLog
from buildsage.pipeline.logs.normalize import NormalizedLine, iter_normalized_lines
from buildsage.pipeline.logs.segmenter import RawSegment, SegmenterConfig, SegmentStream

if TYPE_CHECKING:
    from collections.abc import Iterator

    from buildsage.contracts.evidence import EvidenceItem

_LOG = logging.getLogger(__name__)

__all__ = ["MAX_SEGMENT_CHARS", "LogProcessor", "ProcessingResult", "process_log"]

MAX_SEGMENT_CHARS: Final = 100_000
_MAX_STEP_NAME_CHARS: Final = 256
_CHUNK_BYTES: Final = 64 * 1024
_BINARY_SNIFF_BYTES: Final = 8 * 1024
_UNDECODABLE_SAMPLE_BYTES: Final = 64 * 1024
_UNDECODABLE_RATIO: Final = 0.30


@dataclass(frozen=True, slots=True)
class ProcessingResult:
    """Output of :meth:`LogProcessor.process`.

    Attributes:
        processed: The validated contract object.
        evidence: One evidence item per segment, in the same order (IDs equal segment IDs).
        redaction_count: Number of redactions applied across all segment texts.
        segments_truncated: True when ``max_segments`` stopped segmentation.
        text_truncated: True when a single oversized line had to be cut.
    """

    processed: ProcessedLog
    evidence: tuple[EvidenceItem, ...]
    redaction_count: int
    segments_truncated: bool
    text_truncated: bool = False


def _chunks(raw: bytes) -> Iterator[bytes]:
    for pos in range(0, len(raw), _CHUNK_BYTES):
        yield raw[pos : pos + _CHUNK_BYTES]


def _unusable_reason(raw: bytes) -> str | None:
    """Return why ``raw`` is empty or binary, or ``None`` when it looks like text."""
    if not raw:
        return "empty log"
    if b"\x00" in raw[:_BINARY_SNIFF_BYTES]:
        return "binary log (NUL bytes in the first 8 KB)"
    sample = raw[:_UNDECODABLE_SAMPLE_BYTES]
    text = sample.decode("utf-8", errors="replace")
    bad = text.count("\ufffd")
    if text and bad / len(text) > _UNDECODABLE_RATIO:
        return "undecodable log (mostly invalid UTF-8)"
    return None


def _split_window(lines: tuple[NormalizedLine, ...]) -> Iterator[tuple[NormalizedLine, ...]]:
    """Split ``lines`` at line boundaries so each joined text is at most the limit."""
    start = 0
    size = 0
    for i, line in enumerate(lines):
        cost = len(line.text) + (1 if i > start else 0)
        if i > start and size + cost > MAX_SEGMENT_CHARS:
            yield lines[start:i]
            start, size, cost = i, 0, len(line.text)
        size += cost
    if start < len(lines):
        yield lines[start:]


class LogProcessor:
    """Turns raw log bytes into a ``ProcessedLog`` and evidence items.

    Args:
        redactor: Removes secrets from segment text. Defaults to
            ``Redactor.from_settings(settings)``.
        settings: Used for the default redactor and ``max_segments_per_job``. Defaults to
            ``Settings()``.
        segmenter_config: Overrides context sizes and the segment cap.
        registered_by: ``EvidenceItem.registered_by`` value.
    """

    def __init__(
        self,
        redactor: Redactor | None = None,
        *,
        settings: Settings | None = None,
        segmenter_config: SegmenterConfig | None = None,
        registered_by: str = "log_preprocessing",
    ) -> None:
        if redactor is None or segmenter_config is None:
            settings = settings or Settings()
        if redactor is None:
            assert settings is not None  # noqa: S101 - narrowing for the type checker
            redactor = Redactor.from_settings(settings)
        if segmenter_config is None:
            assert settings is not None  # noqa: S101
            segmenter_config = SegmenterConfig(max_segments=settings.max_segments_per_job)
        self._redactor = redactor
        self._config = segmenter_config
        self._registered_by = registered_by

    def process(
        self,
        raw: bytes,
        *,
        run_id: int,
        job_id: int,
        log_sha256: str | None = None,
        verify_hash: bool = True,
    ) -> ProcessingResult:
        """Process one raw log. See the module docstring for the guarantees."""
        digest = hashlib.sha256(raw).hexdigest()
        if log_sha256 is not None and verify_hash and log_sha256.lower() != digest:
            msg = "log_sha256 does not match the SHA-256 of the raw bytes"
            raise ValueError(msg)
        sha = digest if log_sha256 is None else log_sha256.lower()

        reason = _unusable_reason(raw)
        if reason is not None:
            return self._empty(run_id, job_id, sha, reason)
        try:
            return self._process_text(raw, run_id, job_id, sha)
        except Exception as exc:  # FR-04.8: log content must never crash us
            # Type only: the message and the log content are untrusted and may hold secrets.
            _LOG.warning("log processing failed unexpectedly (%s)", type(exc).__name__)
            return self._empty(
                run_id, job_id, sha, f"malformed log could not be processed ({type(exc).__name__})"
            )

    # ------------------------------------------------------------------------------------------

    @staticmethod
    def _empty(run_id: int, job_id: int, sha: str, reason: str) -> ProcessingResult:
        processed = ProcessedLog(
            run_id=run_id,
            job_id=job_id,
            log_sha256=sha,
            status="no_segments",
            reason=reason,
            line_count=0,
        )
        return ProcessingResult(processed, (), 0, segments_truncated=False)

    def _process_text(self, raw: bytes, run_id: int, job_id: int, sha: str) -> ProcessingResult:
        line_index: list[int] = []

        def lines() -> Iterator[NormalizedLine]:
            for line in iter_normalized_lines(_chunks(raw)):
                line_index.append(line.original_line)
                yield line

        source = lines()
        stream = SegmentStream(source, self._config)
        segments: list[LogSegment] = []
        seen: set[str] = set()
        redactions = 0
        text_truncated = False
        for raw_segment in stream:
            for segment, count, cut in self._build(raw_segment, run_id, job_id, sha):
                if segment.segment_id in seen:
                    continue
                seen.add(segment.segment_id)
                segments.append(segment)
                redactions += count
                text_truncated = text_truncated or cut
        for _ in source:  # finish the scan when the segment cap stopped it early
            pass

        reason = None if segments else "no error segments found in the log"
        processed = ProcessedLog(
            run_id=run_id,
            job_id=job_id,
            log_sha256=sha,
            status="ok" if segments else "no_segments",
            reason=reason,
            line_count=len(line_index),
            line_index=tuple(line_index),
            segments=tuple(segments),
        )
        evidence = tuple(s.to_evidence_item(registered_by=self._registered_by) for s in segments)
        return ProcessingResult(
            processed,
            evidence,
            redactions,
            segments_truncated=stream.truncated,
            text_truncated=text_truncated,
        )

    def _build(
        self, window: RawSegment, run_id: int, job_id: int, sha: str
    ) -> Iterator[tuple[LogSegment, int, bool]]:
        step: str | None = None
        if window.step_name:
            step = self._redactor.redact_text(window.step_name)[:_MAX_STEP_NAME_CHARS] or None
        for part in _split_window(window.lines):
            result = self._redactor.redact("\n".join(line.text for line in part))
            text = result.text
            cut = len(text) > MAX_SEGMENT_CHARS
            if cut:
                text = text[:MAX_SEGMENT_CHARS]
            if not text.strip():
                continue
            segment = LogSegment.create(
                run_id=run_id,
                job_id=job_id,
                step_name=step,
                start_line=part[0].original_line,
                end_line=part[-1].original_line,
                log_sha256=sha,
                text=text,
                kind=window.kind,
                matched_rules=window.matched_rules,
            )
            yield segment, result.count, cut


def process_log(
    raw: bytes,
    *,
    run_id: int,
    job_id: int,
    log_sha256: str | None = None,
    redactor: Redactor | None = None,
) -> ProcessingResult:
    """Process ``raw`` with a default :class:`LogProcessor` (or one using ``redactor``)."""
    return LogProcessor(redactor).process(raw, run_id=run_id, job_id=job_id, log_sha256=log_sha256)
