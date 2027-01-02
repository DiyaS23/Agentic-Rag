"""Unit tests for the immutable evidence registry."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import pytest

from buildsage.common.errors import EvidenceValidationError
from buildsage.contracts.enums import SourceType
from buildsage.contracts.evidence import EvidenceItem, KnowledgeRef
from buildsage.contracts.testing.factories import (
    code_evidence_item,
    knowledge_evidence_item,
    log_evidence_item,
    make_code_investigation_output,
)
from buildsage.validation import EvidenceRegistry, EvidenceView


def _knowledge(doc: str, relevance: float | None, content: str = "text") -> EvidenceItem:
    return EvidenceItem.create(
        reference=KnowledgeRef(doc_id=doc),
        content=content,
        registered_by="knowledge_retrieval",
        relevance=relevance,
    )


def _all() -> list[EvidenceItem]:
    return [knowledge_evidence_item(), log_evidence_item(), code_evidence_item()]


def test_empty_registry() -> None:
    registry, report = EvidenceRegistry.from_items([])
    assert len(registry) == 0
    assert list(registry) == []
    assert "ev_x" not in registry
    assert registry.get("ev_x") is None
    assert report.registered == report.merged == report.rejected == ()
    assert len(registry.view()) == 0


def test_lookup_and_sorted_iteration_independent_of_input_order() -> None:
    items = _all()
    a, _ = EvidenceRegistry.from_items(items)
    b, _ = EvidenceRegistry.from_items(reversed(items))
    assert list(a) == list(b) == sorted(i.evidence_id for i in items)
    code = code_evidence_item()
    assert code.evidence_id in a
    assert a[code.evidence_id] == code
    assert a.get(code.evidence_id) == code


def test_identical_duplicates_merge() -> None:
    code = code_evidence_item()
    registry, report = EvidenceRegistry.from_items([code, code])
    assert len(registry) == 1
    assert report.merged == (code.evidence_id,)
    assert report.registered == (code.evidence_id,)


def test_merge_keeps_highest_relevance_and_smallest_registrant() -> None:
    code = code_evidence_item()
    low = code.model_copy(update={"relevance": 0.3, "registered_by": "zeta"})
    high = code.model_copy(update={"relevance": 0.8, "registered_by": "alpha"})
    forward, _ = EvidenceRegistry.from_items([low, high])
    backward, _ = EvidenceRegistry.from_items([high, low])
    assert forward[code.evidence_id] == backward[code.evidence_id]
    assert forward[code.evidence_id].relevance == 0.8
    assert forward[code.evidence_id].registered_by == "alpha"


def test_conflicting_content_raises() -> None:
    a = _knowledge("doc", 0.9, "one")
    b = a.model_copy(
        update={"content": "two", "content_hash": _knowledge("x", 1, "two").content_hash}
    )
    with pytest.raises(EvidenceValidationError) as info:
        EvidenceRegistry.from_items([a, b])
    assert info.value.code == "validation.evidence_conflict"
    base, _ = EvidenceRegistry.from_items([a])
    with pytest.raises(EvidenceValidationError):
        base.with_items([b])


def test_with_items_returns_new_registry_and_leaves_original() -> None:
    base, _ = EvidenceRegistry.from_items([log_evidence_item()])
    code = code_evidence_item()
    extended, report = base.with_items([code, log_evidence_item()])
    assert len(base) == 1
    assert len(extended) == 2
    assert report.registered == (code.evidence_id,)
    assert report.merged == (log_evidence_item().evidence_id,)


def test_registry_and_view_are_immutable() -> None:
    registry, _ = EvidenceRegistry.from_items(_all())
    key = code_evidence_item().evidence_id
    view = registry.view()
    for target in (registry, view):
        with pytest.raises(TypeError):
            cast("Any", target)[key] = log_evidence_item()
        with pytest.raises(TypeError):
            del cast("Any", target)[key]
        assert not hasattr(target, "pop")
        assert not hasattr(target, "update")
    with pytest.raises(AttributeError):
        cast("Any", registry).extra = 1


def test_per_agent_views_filter_by_source_and_ids() -> None:
    registry, _ = EvidenceRegistry.from_items(_all())
    log, code = log_evidence_item(), code_evidence_item()
    only_log = registry.view(source_types=[SourceType.LOG])
    assert isinstance(only_log, Mapping)
    assert list(only_log) == [log.evidence_id]
    both = registry.view(source_types=[SourceType.LOG, SourceType.CODE])
    assert set(both) == {log.evidence_id, code.evidence_id}
    by_id = registry.view(evidence_ids=[code.evidence_id, "ev_unknown"])
    assert list(by_id) == [code.evidence_id]
    assert by_id.as_tuple() == (code,)
    assert len(registry.view(evidence_ids=[])) == 0


def test_view_snapshot_is_not_affected_by_later_registration() -> None:
    base, _ = EvidenceRegistry.from_items([log_evidence_item()])
    view = base.view()
    base.with_items([code_evidence_item()])
    assert len(view) == 1


def test_below_threshold_retrieved_items_are_rejected_and_reported() -> None:
    items = [*_all(), _knowledge("weak", 0.2), _knowledge("none", None)]
    registry, report = EvidenceRegistry.from_items(
        items, tau_rel_by_source={SourceType.CODE: 0.5, SourceType.KNOWLEDGE: 0.5}
    )
    weak = _knowledge("weak", 0.2).evidence_id
    none = _knowledge("none", None).evidence_id
    assert weak not in registry
    assert none not in registry
    assert log_evidence_item().evidence_id in registry
    assert code_evidence_item().evidence_id in registry
    assert {r.evidence_id: r.reason for r in report.rejected} == {
        weak: "below_relevance_threshold",
        none: "missing_relevance",
    }


def test_threshold_applies_per_source_and_boundary_is_admitted() -> None:
    code = code_evidence_item()  # relevance 0.9
    knowledge = knowledge_evidence_item()  # relevance 0.8
    registry, report = EvidenceRegistry.from_items(
        [code, knowledge], tau_rel_by_source={SourceType.CODE: 0.95, SourceType.KNOWLEDGE: 0.8}
    )
    assert list(registry) == [knowledge.evidence_id]
    assert [r.evidence_id for r in report.rejected] == [code.evidence_id]


def test_no_thresholds_admits_everything_and_log_is_never_thresholded() -> None:
    items = [*_all(), _knowledge("weak", 0.0)]
    registry, report = EvidenceRegistry.from_items(items)
    assert len(registry) == 4
    assert report.rejected == ()
    strict, rep = EvidenceRegistry.from_items(
        [log_evidence_item()], tau_rel_by_source={SourceType.CODE: 1.0}
    )
    assert len(strict) == 1
    assert rep.rejected == ()


def test_log_threshold_key_raises() -> None:
    with pytest.raises(EvidenceValidationError) as info:
        EvidenceRegistry.from_items([], tau_rel_by_source={SourceType.LOG: 0.5})
    assert info.value.code == "validation.invalid_threshold"


def test_view_rejects_a_bare_string_of_ids() -> None:
    registry = EvidenceRegistry.from_items([log_evidence_item()])[0]
    with pytest.raises(TypeError):
        registry.view(evidence_ids=log_evidence_item().evidence_id)


def test_invalid_threshold_raises() -> None:
    with pytest.raises(EvidenceValidationError):
        EvidenceRegistry.from_items([], tau_rel_by_source={SourceType.CODE: 1.5})


def test_view_works_with_location_problems() -> None:
    output = make_code_investigation_output()
    registry, _ = EvidenceRegistry.from_items(_all())
    view = registry.view(source_types=[SourceType.CODE])
    assert output.location_problems(view) == ()
    assert output.location_problems(registry) == ()
    assert output.location_problems(registry.view(source_types=[SourceType.LOG])) != ()
    assert isinstance(view, EvidenceView)
