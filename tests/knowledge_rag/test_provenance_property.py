"""Property 15: knowledge chunk provenance (task 13.2).

Feature: buildsage-requirements, Property 15: Knowledge chunk provenance

For generated documents, every chunk's document ID and section path identify a section of that
document that contains the chunk text. Every retrieval result maps to exactly one document.
"""

from __future__ import annotations

from uuid import uuid4

from hypothesis import assume, given, settings
from hypothesis import strategies as st

from buildsage.contracts.evidence import KnowledgeRef
from buildsage.contracts.retrieval import KnowledgeResultMetadata, RetrievalQuery
from buildsage.contracts.testing.fake_embedder import FakeEmbedder
from buildsage.knowledge_rag.chunking import chunk_document, split_sections
from buildsage.knowledge_rag.config import KnowledgeRagConfig
from buildsage.knowledge_rag.index import KnowledgeIndex
from buildsage.knowledge_rag.ingest import ingest_documents
from buildsage.knowledge_rag.models import KnowledgeDocument, RawDocument
from buildsage.knowledge_rag.retriever import KnowledgeRetriever
from buildsage.knowledge_rag.validation import validate_documents
from tests.knowledge_rag.contract_registration import shared_store_directory
from tests.knowledge_rag.strategies import WORDS, corpora, valid_documents

CONFIG = KnowledgeRagConfig(max_chunk_chars=300)


@settings(max_examples=150)
@given(raw=valid_documents())
def test_every_chunk_lies_inside_a_section_of_its_document(raw: RawDocument) -> None:
    accepted, _ = validate_documents([raw], CONFIG)
    assume(len(accepted) == 1)  # a document with headings but no text is rejected, not chunked
    (doc,) = accepted
    sections = {s.path: s.text for s in split_sections(doc.body)}
    chunks = chunk_document(doc, CONFIG)
    assert chunks
    for chunk in chunks:
        assert chunk.doc_id == doc.doc_id
        assert chunk.section_path in sections
        assert chunk.text in sections[chunk.section_path]
        assert 0 < len(chunk.text) <= CONFIG.max_chunk_chars
    # No text is lost: the chunks of a section cover all of its words in order.
    for path, text in sections.items():
        joined = " ".join(c.text for c in chunks if c.section_path == path)
        assert joined.split() == text.split()


def _documents(raws: list[RawDocument]) -> dict[str, KnowledgeDocument]:
    accepted, _ = validate_documents(raws, CONFIG)
    return {d.doc_id: d for d in accepted}


@settings(max_examples=100)
@given(corpus=corpora(), words=st.lists(st.sampled_from(WORDS), min_size=1, max_size=5))
def test_every_retrieval_result_maps_to_exactly_one_document(
    corpus: list[RawDocument], words: list[str]
) -> None:
    documents = _documents(corpus)
    assume(documents)
    embedder = FakeEmbedder(dimension=16)
    index = KnowledgeIndex(
        shared_store_directory(),
        KnowledgeRagConfig(max_chunk_chars=300, collection_name=f"prov-{uuid4().hex[:16]}"),
    )
    try:
        ingest_documents(corpus, index, embedder, CONFIG, source="generated")
        response = KnowledgeRetriever(index, embedder, include_deprecated=True).retrieve(
            RetrievalQuery(text=" ".join(words), top_k=20)
        )
        owners = {c.chunk_id: c.metadata["doc_id"] for c in index.stored_chunks()}
        for result in response.results:
            ref, meta = result.evidence_ref, result.metadata
            assert isinstance(ref, KnowledgeRef)
            assert isinstance(meta, KnowledgeResultMetadata)
            assert ref.doc_id == meta.doc_id == owners[result.result_id]
            document = documents[ref.doc_id]
            assert ref.version == str(document.version)
            sections = {" > ".join(s.path): s.text for s in split_sections(document.body)}
            assert ref.section in sections
            assert result.content in sections[ref.section]
            matching = [
                d for d in documents.values() if any(result.content in s for s in _section_texts(d))
            ]
            assert ref.doc_id in {d.doc_id for d in matching}
    finally:
        index.drop()


def _section_texts(document: KnowledgeDocument) -> list[str]:
    return [s.text for s in split_sections(document.body)]
