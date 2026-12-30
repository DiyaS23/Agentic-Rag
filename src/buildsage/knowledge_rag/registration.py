"""Production registration of the Knowledge RAG retriever.

Owner: Developer B. Developer A never edits this file.

The application finds the retriever through this module
(``buildsage.common.retriever_registry.discover_retrievers``). It is runtime code. It has nothing
to do with test registration (``tests/knowledge_rag/contract_registration.py``), which only feeds
the shared contract test suites.

The real retriever is implemented in Phase 2 (tasks 12 and 13). Until then nothing is registered,
and asking the registry for a ``knowledge`` retriever raises a clear ``ConfigurationError``. Then
it looks like this::

    from buildsage.common.settings import Settings
    from buildsage.contracts.retrieval import Retriever

    def _build(settings: Settings) -> Retriever:
        return KnowledgeRetriever(...)  # open the index and load the embedder here, not at import

    def register(registrar: RetrieverRegistrar) -> None:
        registrar.register("knowledge_rag", _build)
"""

from __future__ import annotations

from buildsage.common.retriever_registry import RetrieverRegistrar


def register(registrar: RetrieverRegistrar) -> None:
    """Register the Knowledge RAG retriever. Nothing is registered until Phase 2."""
    del registrar
