"""Shared enumerations (design.md, "Enumerations").

The values are part of the contract. Do not rename or remove a value without a schema version bump
and approval from both developers.
"""

from __future__ import annotations

from enum import StrEnum


class FailureCategory(StrEnum):
    """The five MVP failure categories. No others are allowed until approved."""

    COMPILATION_BUILD = "compilation_build"
    UNIT_TEST = "unit_test"
    MISSING_DEPENDENCY = "missing_dependency"
    DOCKER_BUILD = "docker_build"
    CONFIG_ENV = "config_env"


class ClassificationOutcome(StrEnum):
    """Result of classifying one failed job."""

    CLASSIFIED = "classified"
    AMBIGUOUS = "ambiguous"
    UNSUPPORTED = "unsupported"
    UNCLASSIFIED = "unclassified"


class EpistemicStatus(StrEnum):
    """How well a claim is backed (Q-16, three values).

    ``unsupported_conclusion`` is deliberately absent: it is a :class:`ValidationOutcome`.
    """

    CONFIRMED_OBSERVATION = "confirmed_observation"
    EVIDENCE_SUPPORTED_HYPOTHESIS = "evidence_supported_hypothesis"
    UNVERIFIED_POSSIBILITY = "unverified_possibility"


class ValidationOutcome(StrEnum):
    """What the deterministic evidence validator decided about one claim."""

    ACCEPTED = "accepted"
    DOWNGRADED = "downgraded"
    KEPT_UNVERIFIED = "kept_unverified"
    UNSUPPORTED_CONCLUSION = "unsupported_conclusion"


class CitationRole(StrEnum):
    """Relationship between a claim and the evidence it cites."""

    SUPPORTS = "supports"
    CONTRADICTS = "contradicts"
    CONTEXT = "context"


class SourceType(StrEnum):
    """Where a piece of evidence comes from."""

    LOG = "log"
    CODE = "code"
    KNOWLEDGE = "knowledge"


class RetrievalStatus(StrEnum):
    """Outcome of one retrieval query."""

    SUCCESS = "success"
    NO_RELEVANT_RESULTS = "no_relevant_results"
    LOW_CONFIDENCE = "low_confidence"
    ERROR = "error"


class SupportLevel(StrEnum):
    """Ordinal evidence support (Q-2). Never a probability or a percentage."""

    STRONG = "strong"
    MODERATE = "moderate"
    WEAK = "weak"
    NONE = "none"


class AgentStatus(StrEnum):
    """Outcome of an agent or graph step."""

    OK = "ok"
    DEGRADED = "degraded"
    FAILED = "failed"


class InvestigationStatus(StrEnum):
    """Lifecycle of one investigation."""

    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    COMPLETED_PARTIAL = "completed_partial"
    FAILED = "failed"


class SectionAvailability(StrEnum):
    """Whether a report section could be answered."""

    ANSWERED = "answered"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    UNAVAILABLE_DUE_TO_FAILURE = "unavailable_due_to_failure"
