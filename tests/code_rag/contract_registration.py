"""Developer A registers the real Code-Aware RAG retriever with the shared contract suites.

Owner: Developer A. Nothing in ``tests/contracts`` needs to change.

TEST-ONLY. This module only feeds the shared contract test suites. The application does not load
it. Production registration is ``src/buildsage/code_rag/registration.py``.

When the real retriever exists (task 10.3), build a factory that indexes the given corpus with the
given ``FakeEmbedder`` and returns the retriever, then register it::

    from buildsage.contracts.enums import SourceType
    from tests.contracts.retriever_registry import register_retriever_factory

    def real_code_retriever(*, corpus, embedder, tau_rel, tau_conf):
        ...  # index ``corpus`` (result_id == entry_id) and return the CodeRetriever

    register_retriever_factory("code_rag.real", SourceType.CODE, real_code_retriever)

Until then this module registers nothing. The registry imports it automatically.
"""

from __future__ import annotations
