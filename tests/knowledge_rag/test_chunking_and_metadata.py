"""Tasks 12.4 and 12.5: normalization, section chunker, chunk IDs and metadata."""

from __future__ import annotations

import json

import pytest

from buildsage.contracts.enums import FailureCategory
from buildsage.knowledge_rag.chunking import (
    chunk_document,
    chunk_sections,
    completeness_warnings,
    normalize_markdown,
    split_sections,
    split_text,
)
from buildsage.knowledge_rag.config import KnowledgeRagConfig
from buildsage.knowledge_rag.metadata import (
    build_records,
    category_key,
    content_hash,
    embedding_text,
    make_chunk_id,
)
from buildsage.knowledge_rag.models import KnowledgeDocument, RawDocument
from buildsage.knowledge_rag.validation import validate_documents

CONFIG = KnowledgeRagConfig()


def document(body: str, doc_type: str = "guide", **kw: object) -> KnowledgeDocument:
    values: dict[str, object] = {
        "doc_id": "KB-UT-900",
        "title": "Title",
        "doc_type": doc_type,
        "categories": (FailureCategory.UNIT_TEST,),
        "version": 3,
        "error_signatures": ("sig",) if doc_type == "incident" else (),
        "body": body,
        "source_path": "guides/x.md",
    }
    return KnowledgeDocument(**{**values, **kw})  # type: ignore[arg-type]


# --------------------------------------------------------------------------- normalization
def test_normalization_cleans_line_endings_and_control_characters() -> None:
    raw = "\ufeffa  \r\nb\x00\x07\r\n\r\n\r\n\r\nc\t \rd"
    assert normalize_markdown(raw) == "a\nb\n\nc\nd"


@pytest.mark.parametrize("text", ["", "a\n\n\n\nb", "  x  \r\n y", "\x00\x01"])
def test_normalization_is_idempotent(text: str) -> None:
    once = normalize_markdown(text)
    assert normalize_markdown(once) == once


# --------------------------------------------------------------------------- sections
GUIDE = """# Guide title

Intro text.

## Causes

### Cause: A

Text A.

### Cause: B

Text B.

## Fixes

Do the thing.
"""


def test_guides_are_split_by_heading_with_the_heading_path() -> None:
    sections = split_sections(GUIDE)
    assert [(s.path, s.text) for s in sections] == [
        (("Overview",), "Intro text."),
        (("Causes", "Cause: A"), "Text A."),
        (("Causes", "Cause: B"), "Text B."),
        (("Fixes",), "Do the thing."),
    ]
    assert sections[1].label == "Causes > Cause: A"


def test_incidents_become_one_section_per_field() -> None:
    body = "\n".join(
        f"## {name}\n\ntext of {name}\n"
        for name in ("Symptoms", "Error Signature", "Root Cause", "Fix")
    )
    sections = split_sections(body)
    assert [s.path for s in sections] == [
        ("Symptoms",),
        ("Error Signature",),
        ("Root Cause",),
        ("Fix",),
    ]
    chunks = chunk_sections("INC-1", sections, CONFIG)
    assert len(chunks) == 4  # one chunk per field group


def test_headings_inside_code_fences_are_not_sections() -> None:
    body = "## Symptoms\n\n```\n# not a heading\n## still not\n```\n\n## Fixes\n\nfix"
    sections = split_sections(body)
    assert [s.path for s in sections] == [("Symptoms",), ("Fixes",)]
    assert "## still not" in sections[0].text


def test_repeated_headings_get_distinct_paths() -> None:
    sections = split_sections("## Notes\n\none\n\n## Notes\n\ntwo\n\n## Notes\n\nthree")
    assert [s.path for s in sections] == [("Notes",), ("Notes (2)",), ("Notes (3)",)]


def test_empty_sections_are_dropped_and_a_body_without_headings_is_the_overview() -> None:
    assert [s.path for s in split_sections("## A\n\n## B\n\ntext")] == [("B",)]
    assert [s.path for s in split_sections("just text")] == [("Overview",)]
    assert split_sections("") == []


# --------------------------------------------------------------------------- long sections
def test_long_sections_split_at_paragraph_boundaries_within_the_limit() -> None:
    paragraphs = [f"Paragraph {i} " + "word " * 40 for i in range(12)]
    text = "\n\n".join(paragraphs)
    pieces = split_text(text, 500)
    assert len(pieces) > 1
    assert all(len(p) <= 500 for p in pieces)
    assert all(p in text for p in pieces)
    for piece in pieces:
        assert piece.startswith("Paragraph")  # no piece starts in the middle of a paragraph
        assert piece.rstrip().endswith("word")


def test_a_long_paragraph_splits_at_lines_and_a_long_line_is_cut() -> None:
    lines = "\n".join(f"log line {i} " + "x" * 50 for i in range(40))
    pieces = split_text(lines, 400)
    assert all(len(p) <= 400 for p in pieces)
    assert "\n".join(pieces).count("log line") == 40
    giant = "y" * 1000
    cut = split_text(giant, 300)
    assert [len(p) for p in cut] == [300, 300, 300, 100]
    assert "".join(cut) == giant


def test_short_and_blank_text() -> None:
    assert split_text("short", 500) == ["short"]
    assert split_text("   ", 500) == []
    assert split_text("", 10) == []


def test_every_chunk_keeps_its_document_id_and_section_path() -> None:
    body = "## Causes\n\n" + "\n\n".join(["para " * 60] * 10) + "\n\n## Fixes\n\nshort fix"
    doc = document(body)
    chunks = chunk_document(doc, KnowledgeRagConfig(max_chunk_chars=400))
    assert chunks
    assert {c.doc_id for c in chunks} == {"KB-UT-900"}
    assert {c.section_path for c in chunks} == {("Causes",), ("Fixes",)}
    causes = [c for c in chunks if c.section_path == ("Causes",)]
    assert [c.part for c in causes] == list(range(len(causes)))
    assert all(len(c.text) <= 400 for c in chunks)


def test_a_chunk_is_a_slice_of_its_section() -> None:
    doc = document(GUIDE + "\n" + "\n\n".join(["long paragraph " * 30] * 8))
    cfg = KnowledgeRagConfig(max_chunk_chars=500)
    sections = {s.path: s.text for s in split_sections(doc.body)}
    for chunk in chunk_document(doc, cfg):
        assert chunk.text in sections[chunk.section_path]


def test_chunker_rejects_an_unreasonable_limit() -> None:
    with pytest.raises(ValueError, match="at least 200"):
        KnowledgeRagConfig(max_chunk_chars=10)


# --------------------------------------------------------------------------- real corpus
def test_the_real_corpus_chunks_within_the_limit(raw_documents: list[RawDocument]) -> None:
    accepted, _ = validate_documents(raw_documents, CONFIG)
    total = 0
    for doc in accepted:
        chunks = chunk_document(doc, CONFIG)
        assert chunks, doc.doc_id
        assert all(len(c.text) <= CONFIG.max_chunk_chars for c in chunks)
        assert all(c.doc_id == doc.doc_id for c in chunks)
        total += len(chunks)
    assert total > len(accepted)


def test_incomplete_documents_are_ingested_with_a_warning(raw_documents: list[RawDocument]) -> None:
    accepted, _ = validate_documents(raw_documents, CONFIG)
    by_id = {d.doc_id: d for d in accepted}
    incomplete = completeness_warnings(by_id["KB-CB-006"], split_sections(by_id["KB-CB-006"].body))
    assert {w.message for w in incomplete} >= {
        "missing recommended section: Causes",
        "missing recommended section: Fixes",
        "missing recommended section: Verification",
    }
    complete = completeness_warnings(
        by_id["INC-2025-010"], split_sections(by_id["INC-2025-010"].body)
    )
    assert complete == []
    assert completeness_warnings(by_id["INC-2025-051"], split_sections(by_id["INC-2025-051"].body))


# --------------------------------------------------------------------------- metadata (12.5)
def test_chunk_ids_are_stable_and_distinguish_documents_sections_and_parts() -> None:
    a = make_chunk_id("KB-UT-001", ("Causes", "A"), 0)
    assert a == make_chunk_id("KB-UT-001", ("Causes", "A"), 0)
    assert a.startswith("kc_")
    assert len(a) == 27
    others = {
        make_chunk_id("KB-UT-002", ("Causes", "A"), 0),
        make_chunk_id("KB-UT-001", ("Causes", "B"), 0),
        make_chunk_id("KB-UT-001", ("Causes", "A"), 1),
        make_chunk_id("KB-UT-001", ("Causes", "A", "x"), 0),
        make_chunk_id("KB-UT-001", ("Causes A",), 0),
    }
    assert a not in others
    assert len(others) == 5


def test_chunk_ids_do_not_change_when_content_or_version_changes() -> None:
    first = build_records(
        document("## A\n\none"), chunk_document(document("## A\n\none"), CONFIG), "m"
    )
    changed = document("## A\n\ntwo", version=4)
    second = build_records(changed, chunk_document(changed, CONFIG), "m")
    assert [r.chunk_id for r in first] == [r.chunk_id for r in second]
    assert first[0].metadata["content_hash"] != second[0].metadata["content_hash"]
    assert second[0].metadata["version"] == 4


def test_ids_are_the_same_across_runs(raw_documents: list[RawDocument]) -> None:
    accepted, _ = validate_documents(raw_documents, CONFIG)
    run = lambda: [  # noqa: E731
        r.chunk_id for d in accepted for r in build_records(d, chunk_document(d, CONFIG), "m")
    ]
    first = run()
    assert first == run()
    assert len(set(first)) == len(first)


def test_the_record_carries_all_metadata_fields() -> None:
    doc = document(
        "## Causes\n\ntext",
        categories=(FailureCategory.UNIT_TEST, FailureCategory.CONFIG_ENV),
        status="deprecated",
    )
    (record,) = build_records(doc, chunk_document(doc, CONFIG), "BAAI/bge-small-en-v1.5")
    meta = record.metadata
    assert meta["doc_id"] == "KB-UT-900"
    assert meta["title"] == "Title"
    assert meta["kb_doc_type"] == "guide"
    assert meta["doc_type"] == "doc"
    assert meta["section"] == "Causes"
    assert json.loads(str(meta["section_path"])) == ["Causes"]
    assert meta["version"] == 3
    assert meta["status"] == "deprecated"
    assert meta["embedding_model"] == "BAAI/bge-small-en-v1.5"
    assert meta["content_hash"] == content_hash("text")
    assert meta["source_path"] == "guides/x.md"
    assert meta["categories"] == "unit_test,config_env"
    assert meta[category_key(FailureCategory.UNIT_TEST)] is True
    assert meta[category_key(FailureCategory.CONFIG_ENV)] is True
    assert meta[category_key(FailureCategory.DOCKER_BUILD)] is False
    assert all(isinstance(v, str | int | float | bool) for v in meta.values())


def test_incidents_map_to_the_incident_contract_type() -> None:
    doc = document("## Symptoms\n\ntext", doc_type="incident")
    (record,) = build_records(doc, chunk_document(doc, CONFIG), "m")
    assert record.metadata["doc_type"] == "incident"


def test_the_embedding_text_is_title_section_path_and_text() -> None:
    assert embedding_text("My title", ("Causes", "A"), "body") == "My title\nCauses > A\n\nbody"
    doc = document("## Causes\n\ntext")
    (record,) = build_records(doc, chunk_document(doc, CONFIG), "m")
    assert record.embedding_text == "Title\nCauses\n\ntext"
    assert record.text == "text"


def test_a_real_heading_cannot_collide_with_a_generated_suffix() -> None:
    # Regression: "Fix", "Fix", "Fix (2)" used to give two sections the path ("Fix (2)",), so two
    # chunks had the same ID and one document could make a good index unreadable.
    for body in (
        "## Fix\n\na\n\n## Fix\n\nb\n\n## Fix (2)\n\nc",
        "## Fix (2)\n\na\n\n## Fix\n\nb\n\n## Fix\n\nc",
    ):
        paths = [s.path for s in split_sections(body)]
        assert len(paths) == len(set(paths)) == 3, paths
        doc = document(body)
        ids = [r.chunk_id for r in build_records(doc, chunk_document(doc, CONFIG), "m")]
        assert len(ids) == len(set(ids))
