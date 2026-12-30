"""Property 13: knowledge document validation (task 12.3).

Feature: buildsage-requirements, Property 13: Knowledge document validation

For generated batches, a document is accepted exactly when its metadata is complete and valid and
its ``doc_id`` was not already accepted earlier in the batch. Every rejection has a reason, and
valid documents are not affected by invalid ones.
"""

from __future__ import annotations

from hypothesis import given, settings

from buildsage.knowledge_rag.config import KnowledgeRagConfig
from buildsage.knowledge_rag.models import RawDocument, Rejection
from buildsage.knowledge_rag.validation import parse_document, validate_documents
from tests.knowledge_rag.strategies import batches

CONFIG = KnowledgeRagConfig()


@settings(max_examples=150)
@given(batch=batches())
def test_a_document_is_accepted_exactly_when_valid_and_not_an_earlier_duplicate(
    batch: list[RawDocument],
) -> None:
    accepted, rejected = validate_documents(batch, CONFIG)

    expected_accepted: list[str] = []
    expected_rejected: list[tuple[str, str]] = []
    seen: set[str] = set()
    for raw in batch:
        parsed = parse_document(raw, CONFIG)
        if isinstance(parsed, Rejection):
            expected_rejected.append((raw.path, parsed.code))
        elif parsed.doc_id in seen:
            expected_rejected.append((raw.path, "duplicate_doc_id"))
        else:
            seen.add(parsed.doc_id)
            expected_accepted.append(raw.path)

    assert [d.source_path for d in accepted] == expected_accepted
    assert [(r.path, r.code) for r in rejected] == expected_rejected


@settings(max_examples=150)
@given(batch=batches())
def test_every_rejection_has_a_reason_and_every_input_is_accounted_for(
    batch: list[RawDocument],
) -> None:
    accepted, rejected = validate_documents(batch, CONFIG)
    assert all(r.code and r.message for r in rejected)
    assert sorted([d.source_path for d in accepted] + [r.path for r in rejected]) == sorted(
        r.path for r in batch
    )
    assert len({d.doc_id for d in accepted}) == len(accepted)


@settings(max_examples=150)
@given(batch=batches())
def test_valid_documents_are_unaffected_by_invalid_ones(batch: list[RawDocument]) -> None:
    accepted, _ = validate_documents(batch, CONFIG)
    only_valid = [r for r in batch if not isinstance(parse_document(r, CONFIG), Rejection)]
    accepted_alone, rejected_alone = validate_documents(only_valid, CONFIG)
    assert accepted == accepted_alone
    assert all(r.code == "duplicate_doc_id" for r in rejected_alone)


@settings(max_examples=100)
@given(batch=batches())
def test_validation_is_deterministic(batch: list[RawDocument]) -> None:
    assert validate_documents(batch, CONFIG) == validate_documents(batch, CONFIG)
