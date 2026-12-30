"""Developer B registers the real Knowledge RAG retriever with the shared contract suites.

Owner: Developer B. Nothing in ``tests/contracts`` needs to change.

TEST-ONLY. This module only feeds the shared contract test suites. The application does not load
it. Production registration is ``src/buildsage/knowledge_rag/registration.py``.

When the real retriever exists (task 13.3), build a factory that ingests the given corpus with the
given ``FakeEmbedder`` and returns the retriever, then register it::

    from buildsage.contracts.enums import SourceType
    from tests.contracts.retriever_registry import register_retriever_factory

    def real_knowledge_retriever(*, corpus, embedder, tau_rel, tau_conf):
        ...  # ingest ``corpus`` (result_id == entry_id) and return the KnowledgeRetriever

    register_retriever_factory("knowledge_rag.real", SourceType.KNOWLEDGE, real_knowledge_retriever)

Until then this module registers nothing. The registry imports it automatically.
"""

from __future__ import annotations
