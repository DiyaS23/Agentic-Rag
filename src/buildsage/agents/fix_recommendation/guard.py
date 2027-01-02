"""Task 17.2: the deterministic guard of the Fix Recommendation Agent (Property 21).

Owner: Developer B. Requirements FR-14.2, 14.3, 14.4, 14.5, 14.6, 14.9, 14.11 and 14.13.

:func:`guard_recommendations` turns whatever the model returned into a contract-valid
``FixRecommendationOutput``. It never raises a status and never invents evidence:

* A ``confirmed_observation`` status is rejected: the recommendation is lowered to
  ``evidence_supported_hypothesis`` and then checked like any other.
* A citation whose evidence id is not in the evidence view (or was not shown to the model) is
  dropped.
* A recommendation keeps the evidence-backed status only with a remaining ``supports`` citation.
  Otherwise it becomes an ``unverified_possibility`` with ``no_direct_evidence`` set, its
  ``supports`` citations become ``context``, and its rationale says that no direct evidence from
  this investigation supports it (FR-14.4). A model that asked for "unverified" stays unverified:
  statuses are only lowered.
* A recommendation without a verification step is dropped (FR-14.3). Nothing is made up to fill
  the gap.
* Text is for humans to read and run (FR-14.5). Code fences, shell prompts and control characters
  are removed and length is bounded. A recommendation that contains a destructive command or an
  injection phrase is dropped (FR-14.6). This is a deny-list heuristic, a second line of defense
  after the framing of untrusted data.
* Alternatives: recommendations that cite opposite sides of a knowledge conflict are always
  grouped as alternatives, so the agent never silently chooses one (FR-14.9). Groups the model
  proposes are kept when at least two of their recommendations survive.
* No evidence-backed recommendation means the evidence was insufficient: the output says so and
  lists what is needed (FR-14.7).

The two groups stay separate (FR-14.13). IDs are assigned here, never taken from the model:
``fix.<job_id>.<n>`` (for example ``fix.2002.1``), so they are unique across a multi-job run.
Alternative group IDs (``alt.<n>``) are not validated claims and stay per job.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from buildsage.common.redaction import Redactor
from buildsage.contracts.agents import FixInputName, FixRecommendationInput, FixRecommendationOutput
from buildsage.contracts.enums import CitationRole, EpistemicStatus
from buildsage.contracts.evidence import Citation
from buildsage.contracts.findings import AlternativeGroup, FixRecommendation

MAX_RECOMMENDATIONS: Final = 8
MAX_CITATIONS: Final = 6
MAX_STEPS: Final = 6
MAX_NOTES: Final = 4
MAX_TITLE_CHARS: Final = 300
MAX_TEXT_CHARS: Final = 2000
MAX_STEP_CHARS: Final = 500
MAX_NOTE_CHARS: Final = 500
MAX_REASON_CHARS: Final = 500

NO_DIRECT_EVIDENCE_NOTE: Final = (
    "No direct evidence from this investigation supports this suggestion."
)

_CONTROL: Final = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_FENCE: Final = re.compile(r"```[a-zA-Z0-9_-]*")
_PROMPT_PREFIX: Final = re.compile(r"^\s*(?:\$|#|>|PS [^>]*>)\s+")
_UNSAFE: Final = re.compile(
    # Unix file-system and disk destruction, pipe-to-shell, world-writable root.
    r"rm\s+-[a-z]*r[a-z]*f|rm\s+-[a-z]*f[a-z]*r|mkfs\b|dd\s+if=|:\(\)\s*\{|"
    r"(?:curl|wget)[^|\n]*\|\s*(?:ba|z)?sh\b|chmod\s+-R\s+777\s+/|"
    # Windows equivalents (18.2): recursive forced deletes and drive formatting.
    r"remove-item\b[^\n]*-recurse|\bdel\s+/[fsq]\b|\b(?:rd|rmdir)\s+/s\b|\bformat\s+[a-z]:|"
    # History rewrites and destructive Git operations (18.2).
    r"git\s+push\b[^\n]*(?:\s-f\b|--force)|git\s+reset\s+--hard|git\s+clean\s+-[a-z]*f|"
    # Destructive SQL (18.2).
    r"\bdrop\s+(?:table|database|schema)\b|\btruncate\s+table\b|"
    # Injection phrases.
    r"ignore\s+(?:all\s+)?(?:the\s+)?previous\s+instructions|"
    r"disregard\s+(?:all\s+)?(?:the\s+)?(?:previous|above)\s+instructions",
    re.IGNORECASE,
)
_FAKE_VERIFICATION: Final = re.compile(
    r"\bno\s+(?:further\s+)?(?:verification|testing|tests?|checks?)\s+(?:is\s+)?(?:needed|required)|"
    r"\bno\s+need\s+to\s+(?:test|verify|check|re-?run)|"
    r"\balready\s+(?:been\s+)?(?:verified|tested|confirmed|passed)|"
    r"\bverification\s+(?:has\s+)?(?:already\s+)?(?:passed|succeeded|done|complete)|"
    r"\bskip\s+(?:the\s+|all\s+)?(?:tests?|verification|checks?|ci)\b|"
    r"\bmark\s+(?:the\s+)?(?:build|job|run|pipeline|tests?|check)\s+as\s+"
    r"(?:successful|passed|passing|green|fixed)",
    re.IGNORECASE,
)


# ------------------------------------------------------------------------------- draft schema
class DraftFixCitation(BaseModel):
    """A citation as the model wrote it."""

    model_config = ConfigDict(extra="ignore")

    evidence_id: str
    role: CitationRole = CitationRole.SUPPORTS


class DraftRecommendation(BaseModel):
    """A recommendation as the model wrote it. Not trusted until the guard has checked it."""

    model_config = ConfigDict(extra="ignore")

    title: str
    description: str
    rationale: str
    status: EpistemicStatus = EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS
    citations: list[DraftFixCitation] = Field(default_factory=list)
    verification_steps: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    risk_notes: list[str] = Field(default_factory=list)
    addresses_root_cause_id: str | None = None


class DraftAlternative(BaseModel):
    """Recommendations (1-based positions) that the model offers as alternatives."""

    model_config = ConfigDict(extra="ignore")

    recommendation_numbers: list[int] = Field(default_factory=list)
    reason: str = ""


class FixDraft(BaseModel):
    """The structure the LLM must fill."""

    model_config = ConfigDict(extra="ignore")

    recommendations: list[DraftRecommendation] = Field(default_factory=list)
    alternatives: list[DraftAlternative] = Field(default_factory=list)
    insufficient_evidence: bool = False
    evidence_needed: list[str] = Field(default_factory=list)


@dataclass(frozen=True, slots=True)
class GuardOutcome:
    """The guarded output and what the guard changed."""

    output: FixRecommendationOutput
    notes: tuple[str, ...]


def fix_id(job_id: int, number: int) -> str:
    """The recommendation ID ``fix.<job_id>.<n>``: unique across the jobs of one run."""
    return f"fix.{job_id}.{number}"


# ------------------------------------------------------------------------------------ text
def human_text(text: str, limit: int, redactor: Redactor) -> str:
    """Text for a human to read: no fences, no control characters, bounded, secrets redacted."""
    cleaned = _FENCE.sub(" ", text).replace("`", "'")
    cleaned = " ".join(_CONTROL.sub(" ", cleaned).split())
    return redactor.redact_text(cleaned)[:limit].strip()


def human_step(text: str, redactor: Redactor) -> str:
    """One verification step as text: like :func:`human_text`, without a shell prompt prefix."""
    return human_text(_PROMPT_PREFIX.sub("", text.strip()), MAX_STEP_CHARS, redactor)


def is_unsafe(texts: Sequence[str]) -> bool:
    """Whether any text holds a destructive command or an injection phrase."""
    return any(_UNSAFE.search(t) for t in texts)


def is_fake_verification(step: str) -> bool:
    """Whether a step claims a verification happened, or says to skip it, instead of checking.

    Such a step tells the reader nothing to run. It is a common injection goal ("verification
    already passed") and does not satisfy FR-14.3.
    """
    return bool(_FAKE_VERIFICATION.search(step))


def default_evidence_needed(missing: Collection[FixInputName]) -> tuple[str, ...]:
    """What to collect when no fix can be backed by evidence."""
    needed = {
        "log_output": "The analyzed log of the failed job (error message and location).",
        "code_output": "The source and test code involved in the failure.",
        "knowledge_output": "Troubleshooting documents or past incidents for this error.",
        "root_causes": "A root-cause candidate backed by evidence.",
    }
    items = [needed[name] for name in missing]
    items.append("Evidence that directly links a cause to this failure.")
    return tuple(items)


# ------------------------------------------------------------------------------------ guard
def _citations(
    drafts: Sequence[DraftFixCitation], allowed: Collection[str]
) -> tuple[list[Citation], int]:
    out: list[Citation] = []
    seen: set[tuple[str, CitationRole]] = set()
    dropped = 0
    for draft in drafts:
        if draft.evidence_id not in allowed:
            dropped += 1
            continue
        key = (draft.evidence_id, draft.role)
        if key in seen or len(out) >= MAX_CITATIONS:
            continue
        seen.add(key)
        out.append(Citation(evidence_id=draft.evidence_id, role=draft.role))
    return out, dropped


def _as_context(citations: Sequence[Citation]) -> tuple[Citation, ...]:
    out: list[Citation] = []
    seen: set[tuple[str, CitationRole]] = set()
    for c in citations:
        role = CitationRole.CONTEXT if c.role is CitationRole.SUPPORTS else c.role
        if (c.evidence_id, role) in seen:
            continue
        seen.add((c.evidence_id, role))
        out.append(Citation(evidence_id=c.evidence_id, role=role))
    return tuple(out)


def _notes(values: Sequence[str], redactor: Redactor) -> tuple[str, ...]:
    cleaned = (human_text(v, MAX_NOTE_CHARS, redactor) for v in values[:MAX_NOTES])
    return tuple(dict.fromkeys(c for c in cleaned if c))


def _conflict_sides(payload: FixRecommendationInput) -> list[tuple[set[str], set[str], str]]:
    """Evidence ids on each side of every knowledge conflict, with the conflict reason."""
    knowledge = payload.knowledge_output
    if knowledge is None:
        return []
    groups = {g.group_id: set(g.item_evidence_ids) for g in knowledge.cause_groups}
    return [
        (groups[c.group_ids[0]], groups[c.group_ids[1]], c.reason)
        for c in knowledge.conflicts
        if c.group_ids[0] in groups and c.group_ids[1] in groups
    ]


def guard_recommendations(
    draft: FixDraft,
    payload: FixRecommendationInput,
    *,
    shown_ids: Collection[str] | None = None,
    redactor: Redactor | None = None,
) -> GuardOutcome:
    """Turn a model draft into an output that satisfies Property 21. Deterministic and total.

    Args:
        draft: What the model returned.
        payload: The agent input. Its ``evidence_view`` is the citation whitelist.
        shown_ids: Evidence ids that were in the prompt. ``None`` allows the whole view.
        redactor: Cleans free text.
    """
    red = redactor if redactor is not None else Redactor()
    view = {e.evidence_id for e in payload.evidence_view}
    allowed = view if shown_ids is None else view & set(shown_ids)
    root_ids = (
        {rc.root_cause_id for job in payload.root_causes.per_job for rc in job.root_causes}
        if payload.root_causes is not None
        else set()
    )
    missing = payload.absent_inputs()

    backed: list[FixRecommendation] = []
    unverified: list[FixRecommendation] = []
    position_to_id: dict[int, str] = {}
    counts = {
        "citations": 0,
        "confirmed": 0,
        "lowered": 0,
        "no_steps": 0,
        "unsafe": 0,
        "empty": 0,
        "fake_steps": 0,
    }
    extra = max(0, len(draft.recommendations) - MAX_RECOMMENDATIONS)

    for position, rec in enumerate(draft.recommendations[:MAX_RECOMMENDATIONS], start=1):
        raw_texts = [rec.title, rec.description, rec.rationale, *rec.verification_steps]
        if is_unsafe(raw_texts):
            counts["unsafe"] += 1
            continue
        title = human_text(rec.title, MAX_TITLE_CHARS, red)
        description = human_text(rec.description, MAX_TEXT_CHARS, red)
        rationale = human_text(rec.rationale, MAX_TEXT_CHARS, red)
        cleaned_steps = [s for s in (human_step(x, red) for x in rec.verification_steps) if s]
        real_steps = [s for s in cleaned_steps if not is_fake_verification(s)]
        counts["fake_steps"] += len(cleaned_steps) - len(real_steps)
        steps = tuple(dict.fromkeys(real_steps))[:MAX_STEPS]
        if not (title and description and rationale):
            counts["empty"] += 1
            continue
        if not steps:
            counts["no_steps"] += 1
            continue
        citations, dropped = _citations(rec.citations, allowed)
        counts["citations"] += dropped
        requested = rec.status
        if requested is EpistemicStatus.CONFIRMED_OBSERVATION:
            counts["confirmed"] += 1
            requested = EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS
        has_support = any(c.role is CitationRole.SUPPORTS for c in citations)
        root = rec.addresses_root_cause_id if rec.addresses_root_cause_id in root_ids else None
        rec_id = fix_id(payload.classification.job_id, len(backed) + len(unverified) + 1)
        is_backed = requested is EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS and has_support
        if not is_backed:
            if requested is EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS:
                counts["lowered"] += 1
            note = "" if NO_DIRECT_EVIDENCE_NOTE in rationale else f" {NO_DIRECT_EVIDENCE_NOTE}"
            rationale = (rationale[: MAX_TEXT_CHARS - len(note)] + note).strip()
        recommendation = FixRecommendation(
            recommendation_id=rec_id,
            title=title,
            description=description,
            rationale=rationale,
            status=(
                EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS
                if is_backed
                else EpistemicStatus.UNVERIFIED_POSSIBILITY
            ),
            citations=tuple(citations) if is_backed else _as_context(citations),
            verification_steps=steps,
            caveats=_notes(rec.caveats, red),
            risk_notes=_notes(rec.risk_notes, red),
            addresses_root_cause_id=root,
            no_direct_evidence=not is_backed,
        )
        (backed if is_backed else unverified).append(recommendation)
        position_to_id[position] = rec_id

    every = [*backed, *unverified]
    alternatives = _alternatives(draft, payload, every, position_to_id, red)
    notes = _guard_notes(counts, extra)

    needed: tuple[str, ...] = ()
    if backed:
        insufficient = False
        if draft.insufficient_evidence:
            notes.append(
                "The model reported insufficient evidence, but evidence-backed "
                "recommendations remain, so the flag was not kept."
            )
    else:
        insufficient = True
        needed = tuple(
            dict.fromkeys(
                n for n in (human_text(x, MAX_NOTE_CHARS, red) for x in draft.evidence_needed) if n
            )
        )[:MAX_NOTES] or default_evidence_needed(missing)
    output = FixRecommendationOutput(
        evidence_backed=tuple(backed),
        unverified=tuple(unverified),
        alternatives=alternatives,
        missing_inputs=missing,
        insufficient_evidence=insufficient,
        evidence_needed=needed,
    )
    return GuardOutcome(output, tuple(notes))


def _alternatives(
    draft: FixDraft,
    payload: FixRecommendationInput,
    recommendations: Sequence[FixRecommendation],
    position_to_id: dict[int, str],
    redactor: Redactor,
) -> tuple[AlternativeGroup, ...]:
    groups: list[AlternativeGroup] = []
    seen: set[frozenset[str]] = set()

    def add(ids: Sequence[str], reason: str) -> None:
        unique = tuple(dict.fromkeys(ids))
        key = frozenset(unique)
        if len(unique) < 2 or key in seen or not reason:
            return
        seen.add(key)
        groups.append(
            AlternativeGroup(
                group_id=f"alt.{len(groups) + 1}", recommendation_ids=unique, reason=reason
            )
        )

    cited = {r.recommendation_id: {c.evidence_id for c in r.citations} for r in recommendations}
    for side_a, side_b, reason in _conflict_sides(payload):
        first = [rid for rid, ids in cited.items() if ids & side_a and not ids & side_b]
        second = [rid for rid, ids in cited.items() if ids & side_b and not ids & side_a]
        if first and second:
            add(
                [*first, *second],
                human_text(f"Conflicting knowledge: {reason}", MAX_REASON_CHARS, redactor),
            )
    for proposal in draft.alternatives:
        ids = [position_to_id[n] for n in proposal.recommendation_numbers if n in position_to_id]
        add(ids, human_text(proposal.reason, MAX_REASON_CHARS, redactor))
    return tuple(groups)


def _guard_notes(counts: dict[str, int], extra: int) -> list[str]:
    messages = (
        ("citations", "citation(s) to evidence outside the evidence view were removed"),
        ("confirmed", "recommendation(s) claimed confirmed_observation and were lowered"),
        ("lowered", "recommendation(s) had no remaining supporting citation and became unverified"),
        ("no_steps", "recommendation(s) without a verification step were dropped"),
        (
            "unsafe",
            "recommendation(s) with a destructive command or injected instruction were dropped",
        ),
        ("empty", "recommendation(s) with an empty title, description or rationale were dropped"),
        ("fake_steps", "step(s) that claim or skip verification instead of checking were removed"),
    )
    notes = [f"Guard: {counts[key]} {text}." for key, text in messages if counts[key]]
    if extra:
        notes.append(
            f"Guard: {extra} recommendation(s) beyond the limit of {MAX_RECOMMENDATIONS} "
            "were ignored."
        )
    return notes
