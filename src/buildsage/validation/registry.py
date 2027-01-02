"""Immutable evidence registry (design: "Evidence Registry", FR-16.3, FR-16.12).

The registry holds every :class:`EvidenceItem` of one investigation. It is built only from items
that deterministic producers created (collectors, log preprocessor, retrievers). Agents never
get the registry itself: they get an :class:`EvidenceView`, a read-only ``Mapping`` of the items
they may cite.

Rules:

* Items with the same ID and the same content merge into one item. Merging keeps the highest
  relevance and the lexicographically smallest ``registered_by``, so the result does not depend on
  input order.
* Items with the same ID but different content (``content_hash``) are a conflict. The registry
  never overwrites silently: it raises :class:`EvidenceValidationError`.
* Retrieved items (code and knowledge) whose relevance is below the threshold ``tau_rel`` of their
  source type are not registered (FR-16.12). They are listed in :class:`RegistrationReport`.
  Log items are never retrieved, so they have no threshold. Thresholds are parameters: a source
  type without a threshold admits every item.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Self, overload

from buildsage.common.errors import EvidenceValidationError
from buildsage.contracts.enums import SourceType
from buildsage.contracts.evidence import EvidenceItem

_RETRIEVED: Final[frozenset[SourceType]] = frozenset({SourceType.CODE, SourceType.KNOWLEDGE})


@dataclass(frozen=True, slots=True)
class RejectedEvidence:
    """One retrieved item that was not admitted.

    Attributes:
        evidence_id: ID of the rejected item.
        source_type: Source type of the item.
        relevance: Relevance of the item (``None`` when the retriever gave none).
        threshold: The ``tau_rel`` that applied.
        reason: ``"below_relevance_threshold"`` or ``"missing_relevance"``.
    """

    evidence_id: str
    source_type: SourceType
    relevance: float | None
    threshold: float
    reason: str


@dataclass(frozen=True, slots=True)
class RegistrationReport:
    """What happened while items were registered.

    Attributes:
        registered: IDs of items newly added, sorted.
        merged: IDs that were seen more than once (in the input, or already registered) and
            merged into one item, sorted.
        rejected: Items rejected by the relevance rule, sorted by ID.
    """

    registered: tuple[str, ...] = ()
    merged: tuple[str, ...] = ()
    rejected: tuple[RejectedEvidence, ...] = ()


class EvidenceView(Mapping[str, EvidenceItem]):
    """Read-only ``Mapping`` of evidence ID to item, in deterministic (sorted ID) order.

    It is a ``Mapping``, so it can be passed wherever agents accept ``Mapping[str, EvidenceItem]``
    (for example ``CodeInvestigationOutput.location_problems``). It has no mutation methods, and
    item assignment raises ``TypeError``.
    """

    __slots__ = ("_items",)

    def __init__(self, items: Mapping[str, EvidenceItem]) -> None:
        self._items: Mapping[str, EvidenceItem] = MappingProxyType(
            {key: items[key] for key in sorted(items)}
        )

    def __getitem__(self, key: str) -> EvidenceItem:
        return self._items[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __repr__(self) -> str:
        return f"EvidenceView({list(self._items)!r})"

    def as_tuple(self) -> tuple[EvidenceItem, ...]:
        """Items in ID order, for contract fields such as ``evidence_view``."""
        return tuple(self._items.values())


def _merge(a: EvidenceItem, b: EvidenceItem) -> EvidenceItem:
    """Merge two items with the same ID. Raise when their content differs."""
    if a.content_hash != b.content_hash:
        raise EvidenceValidationError(
            "conflicting evidence: same evidence_id with different content",
            code="validation.evidence_conflict",
            details={"evidence_id": a.evidence_id},
        )
    if a == b:
        return a
    relevances = [r for r in (a.relevance, b.relevance) if r is not None]
    return a.model_copy(
        update={
            "relevance": max(relevances) if relevances else None,
            "registered_by": min(a.registered_by, b.registered_by),
        }
    )


def _admission(
    item: EvidenceItem, tau_rel_by_source: Mapping[SourceType, float]
) -> RejectedEvidence | None:
    if item.source_type not in _RETRIEVED:
        return None
    threshold = tau_rel_by_source.get(item.source_type)
    if threshold is None:
        return None
    if item.relevance is None:
        reason = "missing_relevance"
    elif item.relevance < threshold:
        reason = "below_relevance_threshold"
    else:
        return None
    return RejectedEvidence(
        evidence_id=item.evidence_id,
        source_type=item.source_type,
        relevance=item.relevance,
        threshold=threshold,
        reason=reason,
    )


class EvidenceRegistry(Mapping[str, EvidenceItem]):
    """Immutable registry of evidence items, iterated in sorted ID order.

    Build it with :meth:`from_items`. Extend it with :meth:`with_items`, which returns a new
    registry. ``in``, ``len``, ``registry[id]`` and ``registry.get(id)`` work as for a ``Mapping``.
    """

    __slots__ = ("_items",)

    def __init__(self) -> None:
        """Create an empty registry."""
        self._items: Mapping[str, EvidenceItem] = MappingProxyType({})

    @classmethod
    def _of(cls, items: Mapping[str, EvidenceItem]) -> Self:
        registry = cls()
        registry._items = MappingProxyType({key: items[key] for key in sorted(items)})
        return registry

    @classmethod
    def from_items(
        cls,
        items: Iterable[EvidenceItem],
        *,
        tau_rel_by_source: Mapping[SourceType, float] | None = None,
    ) -> tuple[Self, RegistrationReport]:
        """Build a registry from ``items``.

        Args:
            items: Evidence from deterministic producers.
            tau_rel_by_source: ``tau_rel`` for each retrieved source type (code, knowledge).
                Missing entries mean no threshold for that type.

        Returns:
            The registry and a report of registered, merged and rejected items.

        Raises:
            EvidenceValidationError: Two items share an ID but differ in content.
        """
        return cls()._extend(items, tau_rel_by_source or {})

    def with_items(
        self,
        items: Iterable[EvidenceItem],
        *,
        tau_rel_by_source: Mapping[SourceType, float] | None = None,
    ) -> tuple[Self, RegistrationReport]:
        """Return a new registry with ``items`` added. ``self`` is not changed."""
        return self._extend(items, tau_rel_by_source or {})

    def _extend(
        self, items: Iterable[EvidenceItem], tau_rel_by_source: Mapping[SourceType, float]
    ) -> tuple[Self, RegistrationReport]:
        for source, tau in tau_rel_by_source.items():
            if source not in _RETRIEVED:
                raise EvidenceValidationError(
                    "tau_rel applies only to code and knowledge evidence",
                    code="validation.invalid_threshold",
                    details={"source_type": source.value},
                )
            if not 0.0 <= tau <= 1.0:
                raise EvidenceValidationError(
                    "tau_rel must be between 0 and 1",
                    code="validation.invalid_threshold",
                    details={"source_type": source.value},
                )
        incoming: dict[str, EvidenceItem] = {}
        seen_twice: set[str] = set()
        for item in items:
            previous = incoming.get(item.evidence_id)
            if previous is not None:
                seen_twice.add(item.evidence_id)
                incoming[item.evidence_id] = _merge(previous, item)
            else:
                incoming[item.evidence_id] = item
        merged_items = dict(self._items)
        registered: list[str] = []
        rejected: list[RejectedEvidence] = []
        for evidence_id in sorted(incoming):
            item = incoming[evidence_id]
            existing = merged_items.get(evidence_id)
            if existing is not None:
                merged_items[evidence_id] = _merge(existing, item)
                seen_twice.add(evidence_id)
                continue
            rejection = _admission(item, tau_rel_by_source)
            if rejection is not None:
                rejected.append(rejection)
                continue
            merged_items[evidence_id] = item
            registered.append(evidence_id)
        report = RegistrationReport(
            registered=tuple(registered),
            merged=tuple(sorted(seen_twice)),
            rejected=tuple(rejected),
        )
        return self._of(merged_items), report

    @overload
    def get(self, key: str, /) -> EvidenceItem | None: ...
    @overload
    def get[T](self, key: str, /, default: EvidenceItem | T) -> EvidenceItem | T: ...
    def get[T](self, key: str, /, default: T | None = None) -> EvidenceItem | T | None:
        """Return the item for ``key`` or ``default``."""
        return self._items.get(key, default)

    def __getitem__(self, key: str) -> EvidenceItem:
        return self._items[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __repr__(self) -> str:
        return f"EvidenceRegistry({list(self._items)!r})"

    def view(
        self,
        *,
        evidence_ids: Iterable[str] | None = None,
        source_types: Iterable[SourceType] | None = None,
    ) -> EvidenceView:
        """Return the read-only view an agent may cite from.

        Args:
            evidence_ids: Keep only these IDs. A bare ``str`` raises ``TypeError``. IDs not in
                the registry are ignored, because an agent can only cite IDs that exist.
                ``None`` keeps every ID.
            source_types: Keep only these source types. ``None`` keeps every type.
        """
        if isinstance(evidence_ids, str):
            msg = "evidence_ids must be an iterable of IDs, not a single str"
            raise TypeError(msg)
        wanted_ids = None if evidence_ids is None else set(evidence_ids)
        wanted_types = None if source_types is None else set(source_types)
        selected = {
            key: item
            for key, item in self._items.items()
            if (wanted_ids is None or key in wanted_ids)
            and (wanted_types is None or item.source_type in wanted_types)
        }
        return EvidenceView(selected)
