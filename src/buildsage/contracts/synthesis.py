"""Synthesis contracts.

``SynthesisInput`` is defined here. The result types (``RootCause``, ``InsufficientEvidence``,
``SynthesisOutput``) are defined in :mod:`buildsage.contracts.findings` to avoid an import cycle
with ``FixRecommendationInput`` and are re-exported here. This module implements no synthesis
logic.
"""

from __future__ import annotations

from typing import Self

from pydantic import model_validator

from buildsage.contracts.agents import (
    CodeInvestigationOutput,
    KnowledgeRetrievalOutput,
    LogAnalysisOutput,
)
from buildsage.contracts.base import ContractModel, GitHubId
from buildsage.contracts.evidence import EvidenceItem
from buildsage.contracts.findings import (
    CrossJobLink,
    InsufficientEvidence,
    JobSynthesis,
    RootCause,
    RootCauseConflict,
    SynthesisOutput,
)
from buildsage.contracts.pipeline import FailureClassification


class SynthesisInput(ContractModel):
    """Everything the root-cause synthesizer sees for one job.

    Attributes:
        job_id: The job.
        classification: The job's classification.
        log_output: Log analysis result. Absent when no log exists for the job.
        code_output: Code investigation result, if that branch succeeded.
        knowledge_output: Knowledge retrieval result, if that branch succeeded.
        evidence_view: Registry entries the synthesizer may cite.
    """

    job_id: GitHubId
    classification: FailureClassification
    log_output: LogAnalysisOutput | None = None
    code_output: CodeInvestigationOutput | None = None
    knowledge_output: KnowledgeRetrievalOutput | None = None
    evidence_view: tuple[EvidenceItem, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.classification.job_id != self.job_id:
            msg = "classification belongs to a different job"
            raise ValueError(msg)
        if len({e.evidence_id for e in self.evidence_view}) != len(self.evidence_view):
            msg = "duplicate evidence_id in evidence_view"
            raise ValueError(msg)
        return self


__all__ = [
    "CrossJobLink",
    "InsufficientEvidence",
    "JobSynthesis",
    "RootCause",
    "RootCauseConflict",
    "SynthesisInput",
    "SynthesisOutput",
]
