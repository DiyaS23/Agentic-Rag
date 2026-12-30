"""Production registration of the Code-Aware RAG retriever.

Owner: Developer A. Developer B never edits this file.

The application finds the retriever through this module
(``buildsage.common.retriever_registry.discover_retrievers``). It is runtime code. It has nothing
to do with test registration (``tests/code_rag/contract_registration.py``), which only feeds the
shared contract test suites.

The real retriever is implemented in Phase 2 (tasks 9 and 10). Until then nothing is registered,
and asking the registry for a ``code`` retriever raises a clear ``ConfigurationError``. Then it
looks like this::

    from buildsage.common.settings import Settings
    from buildsage.contracts.retrieval import Retriever

    def _build(settings: Settings) -> Retriever:
        return CodeRetriever(...)  # open the index and load the embedder here, not at import time

    def register(registrar: RetrieverRegistrar) -> None:
        registrar.register("code_rag", _build)
"""

from __future__ import annotations

from buildsage.common.retriever_registry import RetrieverRegistrar


def register(registrar: RetrieverRegistrar) -> None:
    """Register the Code-Aware RAG retriever. Nothing is registered until Phase 2."""
    del registrar
