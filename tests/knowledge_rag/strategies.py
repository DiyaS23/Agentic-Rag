"""Hypothesis strategies for knowledge documents (Developer B)."""

from __future__ import annotations

import json
import string
from typing import Any

from hypothesis import strategies as st
from hypothesis.strategies import DrawFn, SearchStrategy, composite

from buildsage.contracts.enums import FailureCategory
from buildsage.knowledge_rag.models import RawDocument

WORDS = [
    "null",
    "pointer",
    "test",
    "mock",
    "setup",
    "docker",
    "image",
    "build",
    "copy",
    "file",
    "jar",
    "maven",
    "dependency",
    "artifact",
    "version",
    "token",
    "secret",
    "variable",
    "profile",
    "property",
    "compile",
    "symbol",
    "import",
    "release",
    "jdk",
    "runner",
]
CATEGORIES = [c.value for c in FailureCategory]
ID_POOL = [f"KB-UT-{n:03d}" for n in range(1, 7)]


def sentence() -> SearchStrategy[str]:
    return st.lists(st.sampled_from(WORDS), min_size=2, max_size=12).map(" ".join)


def paragraph(max_sentences: int = 4, *, long: bool = False) -> SearchStrategy[str]:
    base = st.lists(sentence(), min_size=1, max_size=max_sentences).map(". ".join)
    if long:
        return st.lists(base, min_size=8, max_size=20).map(" ".join)
    return base


@composite
def markdown_body(draw: DrawFn, *, allow_long: bool = True) -> str:
    """A body with headings of levels 2 and 3, paragraphs, code fences and optional long text."""
    parts: list[str] = [f"# {draw(sentence())}"]
    if draw(st.booleans()):
        parts.append(draw(paragraph()))
    for _ in range(draw(st.integers(min_value=1, max_value=5))):
        level = draw(st.sampled_from(("##", "###")))
        parts.append(f"{level} {draw(sentence())}")
        for _ in range(draw(st.integers(min_value=0, max_value=4))):
            if draw(st.integers(min_value=0, max_value=5)) == 0:
                parts.append("```\n# not a heading\n" + draw(sentence()) + "\n```")
            else:
                parts.append(draw(paragraph(long=allow_long and draw(st.integers(0, 4)) == 0)))
    return "\n\n".join(parts)


def front_matter(**overrides: Any) -> str:
    values: dict[str, Any] = {
        "doc_id": "KB-UT-001",
        "title": "A title",
        "doc_type": "guide",
        "categories": ["unit_test"],
        "version": 1,
    }
    values.update(overrides)
    return json.dumps({k: v for k, v in values.items() if v is not _MISSING})


_MISSING = object()


def make_raw(path: str, front: str, body: str) -> RawDocument:
    return RawDocument(path=path, text=f"---\n{front}\n---\n{body}")


@composite
def valid_documents(draw: DrawFn, index: int = 0, *, allow_long: bool = True) -> RawDocument:
    doc_id = draw(st.sampled_from(ID_POOL))
    kind = draw(st.sampled_from(("guide", "incident", "failure_pattern")))
    cats = draw(st.lists(st.sampled_from(CATEGORIES), min_size=1, max_size=3, unique=True))
    extra: dict[str, Any] = {}
    if kind != "guide" or draw(st.booleans()):
        extra["error_signatures"] = draw(st.lists(sentence(), min_size=1, max_size=3))
    if draw(st.booleans()):
        extra["status"] = draw(st.sampled_from(("active", "deprecated")))
    front = front_matter(
        doc_id=doc_id,
        title=draw(sentence()),
        doc_type=kind,
        categories=cats,
        version=draw(st.integers(min_value=1, max_value=9)),
        **extra,
    )
    return make_raw(f"guides/d{index}.md", front, draw(markdown_body(allow_long=allow_long)))


@composite
def invalid_documents(draw: DrawFn, index: int = 0) -> RawDocument:
    mode = draw(
        st.sampled_from(
            (
                "no_front_matter",
                "bad_json",
                "missing_field",
                "bad_category",
                "bad_doc_type",
                "bad_version",
                "unknown_field",
                "empty_body",
                "bad_doc_id",
            )
        )
    )
    path = f"invalid/i{index}.md"
    body = "# T\n\n## A\n\ntext"
    if mode == "no_front_matter":
        return RawDocument(path=path, text=body)
    if mode == "bad_json":
        return make_raw(path, "{doc_id: nope,}", body)
    if mode == "missing_field":
        name = draw(st.sampled_from(("doc_id", "title", "doc_type", "categories", "version")))
        return make_raw(path, front_matter(**{name: _MISSING}), body)
    if mode == "bad_category":
        return make_raw(path, front_matter(categories=["not_a_category"]), body)
    if mode == "bad_doc_type":
        return make_raw(path, front_matter(doc_type="memo"), body)
    if mode == "bad_version":
        return make_raw(
            path, front_matter(version=draw(st.sampled_from((0, -1, "1", 2.5, None)))), body
        )
    if mode == "unknown_field":
        return make_raw(
            path, front_matter(extra_field=draw(st.text(string.ascii_letters, max_size=5))), body
        )
    if mode == "bad_doc_id":
        return make_raw(
            path,
            front_matter(doc_id=draw(st.sampled_from(("", "lower-case", "A", "KB UT 1")))),
            body,
        )
    return make_raw(path, front_matter(), "\n  \n")


@composite
def batches(draw: DrawFn) -> list[RawDocument]:
    """A batch mixing valid documents (with repeated IDs) and every kind of invalid document."""
    size = draw(st.integers(min_value=0, max_value=10))
    docs: list[RawDocument] = []
    for index in range(size):
        if draw(st.booleans()):
            docs.append(draw(valid_documents(index, allow_long=False)))
        else:
            docs.append(draw(invalid_documents(index)))
    return docs


@composite
def corpora(draw: DrawFn) -> list[RawDocument]:
    """1 to 4 valid documents with unique IDs, for ingestion tests."""
    count = draw(st.integers(min_value=1, max_value=4))
    ids = draw(st.lists(st.sampled_from(ID_POOL), min_size=count, max_size=count, unique=True))
    docs = []
    for index, doc_id in enumerate(ids):
        raw = draw(valid_documents(index, allow_long=True))
        text = raw.text.replace(
            '"doc_id": "' + _first_id(raw.text) + '"', '"doc_id": "' + doc_id + '"', 1
        )
        docs.append(RawDocument(path=raw.path, text=text))
    return docs


def _first_id(text: str) -> str:
    start = text.index('"doc_id": "') + len('"doc_id": "')
    return text[start : text.index('"', start)]
