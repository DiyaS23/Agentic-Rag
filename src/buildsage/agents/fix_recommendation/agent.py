"""Task 17.1: the Fix Recommendation Agent (FR-14).

Owner: Developer B. Needs only the shared contracts and an ``LLMClient`` (FR-14.12): no Developer A
module, no orchestrator and no synthesizer.

Flow of :meth:`FixRecommendationAgent.run`:

1. The optional inputs that are absent are listed in ``missing_inputs`` on both the payload and
   the envelope (FR-14.8, FR-14.14, Property 22).
2. An ``unsupported`` or ``unclassified`` outcome gives no evidence-backed output (OD-18
   recommendation, pending approval). The result says why and what is needed. The LLM is not
   called.
3. An empty evidence view means nothing can be cited, so the result is "insufficient evidence"
   with what is needed (FR-14.7). The LLM is not called.
4. Otherwise the evidence view and a summary of the inputs are framed as data blocks and the model
   drafts recommendations. Only ``ev_`` blocks are citable.
5. The guard (:mod:`.guard`) enforces Property 21 and builds the output.

An LLM that is unavailable, times out or returns output that fails validation gives ``failed``
with a typed ``ErrorInfo`` (FR-14.10). ``run`` never raises.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from importlib import resources
from typing import Final

from buildsage.agents.fix_recommendation.guard import (
    FixDraft,
    default_evidence_needed,
    guard_recommendations,
)
from buildsage.common.errors import BuildSageError
from buildsage.common.prompting import EvidenceBlock, FramedPrompt, PromptFramer
from buildsage.common.redaction import Redactor
from buildsage.contracts.agents import (
    AgentInput,
    AgentOutput,
    FixInputName,
    FixRecommendationInput,
    FixRecommendationOutput,
)
from buildsage.contracts.enums import AgentStatus, ClassificationOutcome
from buildsage.contracts.observability import ErrorInfo
from buildsage.contracts.protocols import LLMClient

logger = logging.getLogger(__name__)

AGENT_NAME: Final = "fix_recommendation"
PROMPT_VERSION: Final = "fix_recommendation/v1"
INPUTS_BLOCK_ID: Final = "investigation_inputs"
MAX_SUMMARY_LINES: Final = 60
MAX_LINE_CHARS: Final = 400


def load_prompt(version: str = "v1") -> str:
    """Read a versioned system prompt from the package data."""
    resource = resources.files("buildsage.agents.fix_recommendation").joinpath(
        "prompts", f"{version}.md"
    )
    return resource.read_text(encoding="utf-8")


def summarize_inputs(payload: FixRecommendationInput) -> str:
    """A plain-text summary of the inputs for the model. Untrusted: it is framed as data."""
    c = payload.classification
    lines = [
        f"classification: outcome={c.outcome.value} "
        f"categories={','.join(x.value for x in c.categories) or 'none'} "
        f"support={c.support_level.value}",
        f"classification rationale: {c.rationale}",
    ]
    if payload.log_output is not None:
        for f in payload.log_output.findings:
            ids = ",".join(x.evidence_id for x in f.citations)
            lines.append(f"log finding [{f.status.value}] cites {ids or 'none'}: {f.statement}")
        lines.extend(f"log missing: {m}" for m in payload.log_output.missing_information)
    if payload.code_output is not None:
        for loc in payload.code_output.relevant_locations:
            lines.append(
                f"code location {loc.path}:{loc.start_line}-{loc.end_line} "
                f"(test={loc.is_test}) evidence {loc.evidence_id}: {loc.reason}"
            )
        for f in payload.code_output.findings:
            lines.append(f"code finding [{f.status.value}]: {f.statement}")
    if payload.knowledge_output is not None:
        k = payload.knowledge_output
        for item in k.items:
            lines.append(
                f"knowledge {item.doc_type} {item.doc_id} evidence {item.evidence_id}: "
                f"cause={item.stated_cause or '-'} fix={item.stated_fix or '-'} "
                f"verification={item.stated_verification or '-'}"
            )
        for group in k.cause_groups:
            lines.append(f"cause group {group.group_id}: {group.cause}")
        for conflict in k.conflicts:
            lines.append(f"knowledge conflict {conflict.group_ids}: {conflict.reason}")
    if payload.root_causes is not None:
        for job in payload.root_causes.per_job:
            for rc in job.root_causes:
                lines.append(
                    f"root cause {rc.root_cause_id} [{rc.status.value}, {rc.support_level.value}]: "
                    f"{rc.statement}"
                )
            if job.insufficient_evidence is not None:
                missing_text = "; ".join(job.insufficient_evidence.missing)
                lines.append(f"synthesis: insufficient evidence ({missing_text})")
    return "\n".join(line[:MAX_LINE_CHARS] for line in lines[:MAX_SUMMARY_LINES])


class FixRecommendationAgent:
    """Suggests fixes with rationale and verification steps. ``run`` never raises.

    Args:
        llm: The LLM client.
        framer: Frames untrusted text into data blocks inside the prompt budget.
        timeout_s: Per-call LLM timeout. ``None`` uses the client default.
        max_tokens: Output token limit. ``None`` uses the client default.
        clock: Monotonic clock in seconds (injected by tests).
        redactor: Cleans free text.
    """

    def __init__(
        self,
        llm: LLMClient,
        framer: PromptFramer,
        *,
        timeout_s: float | None = None,
        max_tokens: int | None = None,
        clock: Callable[[], float] = time.monotonic,
        redactor: Redactor | None = None,
    ) -> None:
        self._llm = llm
        self._framer = framer
        self._timeout_s = timeout_s
        self._max_tokens = max_tokens
        self._clock = clock
        self._redactor = redactor if redactor is not None else Redactor()
        self._system = load_prompt("v1")

    def run(
        self, agent_input: AgentInput[FixRecommendationInput]
    ) -> AgentOutput[FixRecommendationOutput]:
        """Recommend fixes for one job. Always returns a valid ``AgentOutput``."""
        started = self._clock()
        missing = agent_input.payload.absent_inputs()
        try:
            return self._run(agent_input.payload, missing, started)
        except Exception as exc:  # the agent contract: never raise into the caller
            if not isinstance(exc, BuildSageError):
                logger.warning("fix recommendation failed (%s)", type(exc).__name__)
            error = (
                exc.to_error_info()
                if isinstance(exc, BuildSageError)
                else ErrorInfo(
                    code="fix_recommendation.failed",
                    message=f"Fix recommendation failed ({type(exc).__name__}).",
                    component=AGENT_NAME,
                    retryable=False,
                )
            )
            return AgentOutput[FixRecommendationOutput](
                agent=AGENT_NAME,
                status=AgentStatus.FAILED,
                missing_inputs=missing,
                error=error,
                model=self._llm.model_name,
                prompt_version=PROMPT_VERSION,
                duration_ms=self._duration_ms(started),
            )

    # -------------------------------------------------------------------------------- internals
    def _run(
        self, payload: FixRecommendationInput, missing: tuple[FixInputName, ...], started: float
    ) -> AgentOutput[FixRecommendationOutput]:
        limitations = [f"Input not available: {name}." for name in missing]
        outcome = payload.classification.outcome
        if outcome in (ClassificationOutcome.UNSUPPORTED, ClassificationOutcome.UNCLASSIFIED):
            body = FixRecommendationOutput(
                missing_inputs=missing,
                insufficient_evidence=True,
                evidence_needed=(
                    f"The failure is {outcome.value}: it is outside the five supported failure "
                    "categories or could not be classified, so no evidence-backed fix is proposed.",
                    "A classification into a supported failure category, backed by log evidence.",
                ),
            )
            return self._output(body, [*limitations], missing, started, used_llm=False)
        if not payload.evidence_view:
            body = FixRecommendationOutput(
                missing_inputs=missing,
                insufficient_evidence=True,
                evidence_needed=default_evidence_needed(missing),
            )
            limitations.append("No evidence was available to cite, so no fix was drafted.")
            return self._output(body, limitations, missing, started, used_llm=False)
        if outcome is ClassificationOutcome.AMBIGUOUS:
            limitations.append(
                "The classification is ambiguous. Recommendations may address only one of the "
                "candidate categories."
            )

        framed = self._frame(payload)
        draft = self._llm.generate_structured(
            system=framed.system,
            prompt=framed.prompt,
            schema=FixDraft,
            timeout_s=self._timeout_s,
            max_tokens=self._max_tokens,
        )
        shown = [i for i in framed.included_ids if i != INPUTS_BLOCK_ID]
        guarded = guard_recommendations(draft, payload, shown_ids=shown, redactor=self._redactor)
        notes = [*limitations, *guarded.notes, *self._framing_notes(framed)]
        knowledge = payload.knowledge_output
        if knowledge is not None and knowledge.conflicts and not guarded.output.alternatives:
            notes.append(
                "The retrieved knowledge conflicts, but no recommendation was drafted for more "
                "than one side. Review the conflicting documents before applying a fix."
            )
        return self._output(guarded.output, notes, missing, started)

    def _frame(self, payload: FixRecommendationInput) -> FramedPrompt:
        evidence = [
            EvidenceBlock(INPUTS_BLOCK_ID, summarize_inputs(payload), 100),
            *(
                EvidenceBlock(e.evidence_id, f"[{e.source_type.value}]\n{e.content}", 50)
                for e in payload.evidence_view
            ),
        ]
        ids = ", ".join(e.evidence_id for e in payload.evidence_view)
        task = (
            "Suggest fixes for this failure from the evidence. "
            f"Citable evidence ids: {ids}.\nReturn the JSON object now."
        )
        return self._framer.frame(instructions=self._system, evidence=evidence, task=task)

    @staticmethod
    def _framing_notes(framed: FramedPrompt) -> list[str]:
        notes: list[str] = []
        if framed.dropped_ids:
            notes.append(
                f"{len(framed.dropped_ids)} evidence item(s) did not fit the prompt; citations "
                "to them were not accepted."
            )
        if framed.truncated_ids:
            notes.append(
                f"{len(framed.truncated_ids)} evidence item(s) were cut to fit the prompt."
            )
        return notes

    def _duration_ms(self, started: float) -> int:
        return max(0, int((self._clock() - started) * 1000))

    def _output(
        self,
        body: FixRecommendationOutput,
        limitations: Sequence[str],
        missing: tuple[FixInputName, ...],
        started: float,
        *,
        used_llm: bool = True,
    ) -> AgentOutput[FixRecommendationOutput]:
        return AgentOutput[FixRecommendationOutput](
            agent=AGENT_NAME,
            status=AgentStatus.OK,
            payload=body,
            limitations=tuple(limitations),
            missing_inputs=missing,
            model=self._llm.model_name if used_llm else None,
            prompt_version=PROMPT_VERSION if used_llm else None,
            duration_ms=self._duration_ms(started),
        )
