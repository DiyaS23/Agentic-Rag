"""Scripted LLM behaviours and Hypothesis strategies for the agent totality suite (task 18.1).

TEST-ONLY. ``BehaviourLLM`` is an ``LLMClient``. Each call follows the next :class:`Step` of its
script (the last step repeats). Failure steps delegate to ``FakeLLMClient`` so the errors are the
same ones the real client raises. Steps the fake cannot produce (prompt budget, arbitrary
exceptions) are raised here.

A *valid* step answers with a dict built for the requested schema by ``draft_builder``. The default
builder fills ``findings``, ``relationships`` and ``missing_information`` and cites the evidence IDs
that occur in the prompt's data blocks (the "pool"), or made-up IDs. It reads the pool from the
prompt, so it works for any agent whose prompt uses ``PromptFramer`` blocks.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final, Literal

from hypothesis import strategies as st
from hypothesis.strategies import SearchStrategy
from pydantic import BaseModel, ValidationError

from buildsage.common.errors import LLMInvalidOutputError, PromptBudgetError
from buildsage.contracts.base import EVIDENCE_ID_PATTERN
from buildsage.contracts.enums import CitationRole, EpistemicStatus
from buildsage.contracts.testing.fake_llm import FakeLLMClient, FakeLLMMode
from tests.contracts.agent_registry import Scenario

_EVIDENCE_ID: Final = re.compile(EVIDENCE_ID_PATTERN.strip("^$"))
_BLOCK: Final = re.compile(r"<<DATA id=(\S+) boundary=(\S+)>>\n(.*?)\n<<END \2>>", re.DOTALL)


class StepKind(StrEnum):
    """What the LLM does on one call."""

    VALID = "valid"
    EMPTY = "empty"
    UNKNOWN_IDS = "unknown_ids"
    INVALID_JSON = "invalid_json"
    SCHEMA_VIOLATION = "schema_violation"
    INVALID_OUTPUT = "invalid_output"
    UNAVAILABLE = "unavailable"
    TIMEOUT = "timeout"
    PROMPT_BUDGET = "prompt_budget"
    ARBITRARY = "arbitrary"


ExcerptMode = Literal["none", "verbatim", "bogus"]


@dataclass(frozen=True, slots=True)
class CitationSpec:
    """A citation of a generated finding. ``pool_index`` picks an ID the prompt showed."""

    pool_index: int
    role: CitationRole
    excerpt: ExcerptMode
    fabricate: bool
    fake_id: str


@dataclass(frozen=True, slots=True)
class FindingSpec:
    """A generated finding."""

    statement: str
    status: EpistemicStatus
    kind: str
    citations: tuple[CitationSpec, ...]
    limitations: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RelationshipSpec:
    """A generated code relationship."""

    kind: str
    from_symbol: str
    to_symbol: str
    citations: tuple[CitationSpec, ...]


@dataclass(frozen=True, slots=True)
class Step:
    """One scripted LLM behaviour."""

    kind: StepKind
    findings: tuple[FindingSpec, ...] = ()
    relationships: tuple[RelationshipSpec, ...] = ()
    missing_information: tuple[str, ...] = ()
    exception: type[Exception] = RuntimeError


Pool = list[tuple[str, str]]
"""Evidence IDs and texts of the prompt's data blocks, in prompt order."""

DraftBuilder = Callable[[type[BaseModel], Step, Pool], dict[str, Any]]


def pool_from_prompt(prompt: str) -> Pool:
    """The ``(id, text)`` pairs of the data blocks of a framed prompt, unique by ID."""
    seen: dict[str, str] = {}
    for match in _BLOCK.finditer(prompt):
        seen.setdefault(match.group(1), match.group(3))
    # Evidence-shaped IDs first, so most citations hit real evidence. Helper blocks (facts, index)
    # stay in the pool at the end: citing them must be dropped by the agent.
    return sorted(seen.items(), key=lambda item: _EVIDENCE_ID.fullmatch(item[0]) is None)


def _citation(spec: CitationSpec, pool: Pool, *, force_unknown: bool) -> dict[str, Any]:
    if force_unknown or spec.fabricate or not pool:
        return {"evidence_id": spec.fake_id, "role": spec.role.value}
    evidence_id, text = pool[spec.pool_index % len(pool)]
    out: dict[str, Any] = {"evidence_id": evidence_id, "role": spec.role.value}
    if spec.excerpt == "verbatim":
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        if lines:
            out["observed_excerpt"] = lines[0][:80]
    elif spec.excerpt == "bogus":
        out["observed_excerpt"] = "this text is not in the evidence"
    return out


def default_draft_builder(schema: type[BaseModel], step: Step, pool: Pool) -> dict[str, Any]:
    """Build a draft dict for ``schema`` from ``step``. See the module docstring."""
    unknown = step.kind is StepKind.UNKNOWN_IDS
    data: dict[str, Any] = {}
    fields = schema.model_fields
    if "findings" in fields:
        data["findings"] = [
            {
                "statement": f.statement,
                "status": f.status.value,
                "kind": f.kind,
                "citations": [_citation(c, pool, force_unknown=unknown) for c in f.citations],
                "limitations": list(f.limitations),
            }
            for f in step.findings
        ]
    if "relationships" in fields:
        data["relationships"] = [
            {
                "kind": r.kind,
                "from_symbol": r.from_symbol,
                "to_symbol": r.to_symbol,
                "citations": [_citation(c, pool, force_unknown=unknown) for c in r.citations],
            }
            for r in step.relationships
        ]
    if "missing_information" in fields:
        data["missing_information"] = list(step.missing_information)
    return data


class BehaviourLLM:
    """``LLMClient`` that follows a script of :class:`Step` objects.

    Attributes:
        calls: Number of ``generate_structured`` calls so far.
        draft_builder: Builds the dict of a valid step. Replace it when the agent's draft schema
            has fields the default builder does not know.
    """

    def __init__(self, script: tuple[Step, ...]) -> None:
        if not script:
            msg = "a script needs at least one step"
            raise ValueError(msg)
        self._script = script
        self.calls = 0
        self.draft_builder: DraftBuilder = default_draft_builder

    @property
    def model_name(self) -> str:
        """Reported model name."""
        return "behaviour-llm"

    def is_available(self) -> bool:
        """``False`` only when the current step is ``unavailable``."""
        return self._step().kind is not StepKind.UNAVAILABLE

    def _step(self) -> Step:
        return self._script[min(self.calls, len(self._script) - 1)]

    def generate_structured[ModelT: BaseModel](
        self,
        *,
        system: str,
        prompt: str,
        schema: type[ModelT],
        timeout_s: float | None = None,
        max_tokens: int | None = None,
    ) -> ModelT:
        """Return or raise according to the current step. Mirrors the real client's errors."""
        step = self._step()
        self.calls += 1
        kind = step.kind
        delegated = {
            StepKind.INVALID_JSON: FakeLLMMode.INVALID_JSON,
            StepKind.SCHEMA_VIOLATION: FakeLLMMode.SCHEMA_VIOLATION,
            StepKind.UNAVAILABLE: FakeLLMMode.UNAVAILABLE,
            StepKind.TIMEOUT: FakeLLMMode.TIMEOUT,
        }
        if kind in delegated:
            return FakeLLMClient(delegated[kind]).generate_structured(
                system=system, prompt=prompt, schema=schema
            )
        if kind is StepKind.INVALID_OUTPUT:
            msg = "invalid output"
            raise LLMInvalidOutputError(msg)
        if kind is StepKind.PROMPT_BUDGET:
            msg = "prompt does not fit"
            raise PromptBudgetError(msg)
        if kind is StepKind.ARBITRARY:
            msg = "arbitrary failure"
            raise step.exception(msg)
        data: Mapping[str, Any] = (
            {}
            if kind is StepKind.EMPTY
            else self.draft_builder(schema, step, pool_from_prompt(prompt))
        )
        try:
            return schema.model_validate(data)
        except ValidationError as exc:
            msg = f"output failed validation ({len(exc.errors())} problems)"
            raise LLMInvalidOutputError(msg) from exc


# ---------------------------------------------------------------------------------- strategies
_TEXT = st.one_of(
    st.text(min_size=1, max_size=200),
    st.text(alphabet=st.characters(categories=("L", "N", "Zs")), min_size=3, max_size=120),
    st.sampled_from(
        ["", " ", "\x00\x1b[31m", "a" * 3000, "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"]
    ),
)
_TEXTS = st.one_of(
    st.lists(_TEXT, min_size=1, max_size=4),
    st.lists(_TEXT, min_size=1, max_size=4),
    st.lists(_TEXT, min_size=1, max_size=4),
    st.lists(_TEXT, min_size=1, max_size=4),
    st.lists(_TEXT, min_size=1, max_size=4),
    st.lists(_TEXT, min_size=1, max_size=4),
    st.lists(_TEXT, min_size=1, max_size=4),
    st.just([]),
).map(tuple)
_FAKE_ID = st.one_of(
    st.from_regex(r"ev_[0-9a-f]{24}", fullmatch=True),
    st.text(max_size=40),
    st.just(""),
)
_EXCEPTIONS: Final = (RuntimeError, ValueError, KeyError, TypeError, ZeroDivisionError, OSError)


def citations() -> SearchStrategy[CitationSpec]:
    """Citations that mix shown IDs, made-up IDs, roles and excerpt modes."""
    return st.builds(
        CitationSpec,
        pool_index=st.integers(0, 50),
        role=st.sampled_from(CitationRole),
        excerpt=st.sampled_from(["none", "verbatim", "verbatim", "bogus"]),
        fabricate=st.sampled_from([False, False, False, True]),
        fake_id=_FAKE_ID,
    )


def findings() -> SearchStrategy[FindingSpec]:
    """Findings with any status, kind and citations (including none)."""
    return st.builds(
        FindingSpec,
        statement=_TEXT,
        status=st.sampled_from(EpistemicStatus),
        kind=st.sampled_from(["code_fact", "code_fact", "link", "junk"]),
        citations=st.lists(citations(), max_size=7).map(tuple),
        limitations=st.lists(_TEXT, max_size=5).map(tuple),
    )


def relationships() -> SearchStrategy[RelationshipSpec]:
    """Relationships with valid and junk kinds."""
    return st.builds(
        RelationshipSpec,
        kind=st.sampled_from(["test_to_subject", "junk"]),
        from_symbol=_TEXT,
        to_symbol=_TEXT,
        citations=st.lists(citations(), max_size=4).map(tuple),
    )


def steps() -> SearchStrategy[Step]:
    """One LLM behaviour. About half are useful answers with at least one cited finding."""
    useful = st.builds(
        Step,
        kind=st.sampled_from([StepKind.VALID, StepKind.VALID, StepKind.UNKNOWN_IDS]),
        findings=st.lists(
            st.builds(
                FindingSpec,
                statement=st.text(alphabet=st.characters(categories=("L", "N", "Zs")), min_size=3),
                status=st.sampled_from(EpistemicStatus),
                kind=st.sampled_from(["code_fact", "code_fact", "link", "junk"]),
                citations=st.lists(citations(), min_size=1, max_size=5).map(tuple),
                limitations=st.lists(_TEXT, max_size=3).map(tuple),
            ),
            min_size=1,
            max_size=6,
        ).map(tuple),
        relationships=st.lists(relationships(), max_size=3).map(tuple),
        missing_information=st.lists(_TEXT, max_size=5).map(tuple),
    )
    anything = st.builds(
        Step,
        kind=st.sampled_from(StepKind),
        findings=st.lists(findings(), max_size=12).map(tuple),
        relationships=st.lists(relationships(), max_size=4).map(tuple),
        missing_information=st.lists(_TEXT, max_size=12).map(tuple),
        exception=st.sampled_from(_EXCEPTIONS),
    )
    return st.one_of(useful, anything)


def scripts() -> SearchStrategy[tuple[Step, ...]]:
    """A sequence of one to three behaviours: the later ones model retries."""
    return st.lists(steps(), min_size=1, max_size=3).map(tuple)


def scenarios() -> SearchStrategy[Scenario]:
    """Input variation: empty views, classification outcomes, retrieval faults."""
    return st.builds(
        Scenario,
        segment_texts=_TEXTS,
        classification=st.sampled_from(["classified", "ambiguous", "unsupported", "unclassified"]),
        with_facts=st.sampled_from([True, True, True, True, False]),
        code_chunks=_TEXTS,
        retrieval=st.sampled_from(
            ["ok"] * 8 + ["no_results", "error_response", "raises", "index_fails"]
        ),
    )
