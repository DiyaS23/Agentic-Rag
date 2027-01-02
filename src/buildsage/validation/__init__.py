"""BuildSage validation package."""

from buildsage.validation.registry import (
    EvidenceRegistry,
    EvidenceView,
    RegistrationReport,
    RejectedEvidence,
)
from buildsage.validation.validator import (
    ValidationResult,
    excerpt_is_contained,
    normalize_excerpt,
    validate,
)

__all__ = [
    "EvidenceRegistry",
    "EvidenceView",
    "RegistrationReport",
    "RejectedEvidence",
    "ValidationResult",
    "excerpt_is_contained",
    "normalize_excerpt",
    "validate",
]
