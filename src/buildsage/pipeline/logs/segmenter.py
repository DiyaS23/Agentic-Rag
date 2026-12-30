"""Streaming error segmenter (design: Log Preprocessing Module, FR-04).

The segmenter reads :class:`NormalizedLine` objects once, in order, and emits one
:class:`RawSegment` per run of error lines. Detection is data-driven (see ``patterns.py``).

Windowing:

* Each matching line starts or extends a segment. Stack frames, ``Caused by:`` lines and
  ``... N more`` lines are matching lines themselves, so a stack trace is always contiguous.
* ``context_before`` lines before the first match and ``context_after`` lines after the last match
  are included.
* Two windows that overlap or touch (the gap between their matches is at most
  ``context_before + context_after`` lines) are merged into one segment.

Memory is bounded: the segmenter keeps the last ``context_before`` lines, the segment that is
currently open and the gap of non-matching lines after its last match (at most
``context_before + context_after`` lines). It never holds the whole log. Finished segments are
yielded immediately. A single very long run of error lines stays in one segment, so the open
segment can grow with it.

Step attribution: ``##[group]<name>`` opens a step and ``##[endgroup]`` closes it. The segment's
step is the step that contains its first line (the ``##[group]`` line belongs to the step it opens,
the ``##[endgroup]`` line to the step it closes), or ``None``.

Segment cap: when the log has more than ``max_segments`` segments, the first
``max_segments - tail_keep`` segments (head) and the last ``tail_keep`` segments (tail) are kept,
in log order, and ``truncated`` is set. The end of a log usually holds the tool's final summary and
the exit-code line, so the cap must not drop it. The scan therefore continues to the end of the
stream. Memory stays bounded: the head is yielded at once, and only the tail (a deque of
``tail_keep`` segments) is held back.

Line numbers are original line numbers from ``NormalizedLine.original_line``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from buildsage.common.settings import Settings
from buildsage.pipeline.logs.patterns import match_line

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from buildsage.pipeline.logs.normalize import NormalizedLine

__all__ = [
    "DEFAULT_CONTEXT_AFTER",
    "DEFAULT_CONTEXT_BEFORE",
    "RawSegment",
    "SegmentKind",
    "SegmentStream",
    "SegmentationResult",
    "SegmenterConfig",
    "segment_lines",
]

SegmentKind = Literal["error", "stack_trace", "failure_message"]

DEFAULT_CONTEXT_BEFORE = 2
DEFAULT_CONTEXT_AFTER = 2

_GROUP_PREFIX = "##[group]"
_ENDGROUP_PREFIX = "##[endgroup]"


def _default_max_segments() -> int:
    default = Settings.model_fields["max_segments_per_job"].default
    return default if isinstance(default, int) else 200


@dataclass(frozen=True, slots=True)
class SegmenterConfig:
    """Segmenter limits. ``max_segments`` defaults to ``Settings.max_segments_per_job``.

    ``tail_keep`` is the number of segments from the end of the log that survive the cap. ``0``
    selects the default ``min(10, max_segments // 4)``, at least 1 when ``max_segments >= 2``
    (so 0 when ``max_segments`` is 1). An explicit value must be below ``max_segments``.
    """

    context_before: int = DEFAULT_CONTEXT_BEFORE
    context_after: int = DEFAULT_CONTEXT_AFTER
    max_segments: int = 0
    tail_keep: int = 0

    def __post_init__(self) -> None:
        if self.context_before < 0 or self.context_after < 0:
            msg = "context sizes must be >= 0"
            raise ValueError(msg)
        if self.max_segments < 0:
            msg = "max_segments must be >= 1 (or 0 for the settings default)"
            raise ValueError(msg)
        if self.max_segments == 0:
            object.__setattr__(self, "max_segments", _default_max_segments())
        if self.tail_keep < 0 or self.tail_keep >= self.max_segments:
            msg = "tail_keep must be >= 0 and less than max_segments"
            raise ValueError(msg)
        if self.tail_keep == 0:
            default = min(10, self.max_segments // 4)
            if self.max_segments >= 2:
                default = max(default, 1)
            object.__setattr__(self, "tail_keep", default)


@dataclass(frozen=True, slots=True)
class RawSegment:
    """A contiguous excerpt of the normalized log with its original line range."""

    start_line: int
    end_line: int
    lines: tuple[NormalizedLine, ...]
    kind: SegmentKind
    matched_rules: tuple[str, ...]
    step_name: str | None


@dataclass(frozen=True, slots=True)
class SegmentationResult:
    """All segments plus whether the segment cap stopped the scan."""

    segments: tuple[RawSegment, ...]
    truncated: bool


class _Open:
    """The segment currently being built."""

    __slots__ = ("kinds", "lines", "rules", "step")

    def __init__(self, lines: list[NormalizedLine], step: str | None) -> None:
        self.lines = lines
        self.step = step
        self.rules: dict[str, None] = {}
        self.kinds: set[str] = set()

    def finish(self, trailing: list[NormalizedLine]) -> RawSegment:
        lines = (*self.lines, *trailing)
        kind: SegmentKind
        if "stack_trace" in self.kinds:
            kind = "stack_trace"
        elif "failure_message" in self.kinds:
            kind = "failure_message"
        else:
            kind = "error"
        return RawSegment(
            start_line=lines[0].original_line,
            end_line=lines[-1].original_line,
            lines=lines,
            kind=kind,
            matched_rules=tuple(self.rules),
            step_name=self.step,
        )


class SegmentStream:
    """Iterator over segments. After exhaustion, :attr:`truncated` tells whether the cap was hit.

    ``truncated`` is true when the log had more than ``max_segments`` segments, in which case the
    stream yields the head and the last ``tail_keep`` segments (see the module docstring). The
    whole input is read. The flag is final once the stream is exhausted.
    """

    def __init__(self, lines: Iterable[NormalizedLine], config: SegmenterConfig | None = None):
        self._config = config or SegmenterConfig()
        self._iter = self._run(iter(lines))
        self.truncated = False

    def __iter__(self) -> Iterator[RawSegment]:
        return self._iter

    def _run(self, lines: Iterator[NormalizedLine]) -> Iterator[RawSegment]:
        cfg = self._config
        head_size = cfg.max_segments - cfg.tail_keep
        tail: deque[RawSegment] = deque(maxlen=cfg.tail_keep)
        head_count = 0
        beyond_head = 0
        for segment in self._scan(lines):
            if head_count < head_size:
                head_count += 1
                yield segment
            else:
                beyond_head += 1
                tail.append(segment)
        self.truncated = beyond_head > cfg.tail_keep
        yield from tail

    def _scan(self, lines: Iterator[NormalizedLine]) -> Iterator[RawSegment]:
        """Yield every segment of the stream, without a cap."""
        cfg = self._config
        before: deque[tuple[NormalizedLine, str | None]] = deque(maxlen=cfg.context_before)
        gap: list[tuple[NormalizedLine, str | None]] = []
        current: _Open | None = None
        step: str | None = None

        for line in lines:
            text = line.text
            line_step = step
            if text.startswith(_GROUP_PREFIX):
                step = line_step = text[len(_GROUP_PREFIX) :].strip() or None
            elif text.startswith(_ENDGROUP_PREFIX):
                step = None

            hits = match_line(text)
            if hits:
                if current is None:
                    context = list(before)
                    before.clear()
                    first_step = context[0][1] if context else line_step
                    current = _Open([c[0] for c in context], first_step)
                else:
                    current.lines.extend(g[0] for g in gap)
                    gap.clear()
                current.lines.append(line)
                for hit in hits:
                    current.rules[hit.name] = None
                    current.kinds.add(hit.kind)
            elif current is None:
                before.append((line, line_step))
            else:
                gap.append((line, line_step))
                if len(gap) > cfg.context_before + cfg.context_after:
                    yield current.finish([g[0] for g in gap[: cfg.context_after]])
                    before.extend(gap[cfg.context_after :])  # maxlen keeps the last lines
                    gap.clear()
                    current = None
        if current is not None:
            yield current.finish([g[0] for g in gap[: cfg.context_after]])


def segment_lines(
    lines: Iterable[NormalizedLine], config: SegmenterConfig | None = None
) -> SegmentationResult:
    """Run the segmenter over ``lines`` and collect the result."""
    stream = SegmentStream(lines, config)
    segments = tuple(stream)
    return SegmentationResult(segments=segments, truncated=stream.truncated)
