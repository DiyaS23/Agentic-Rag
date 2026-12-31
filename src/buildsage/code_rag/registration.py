"""Production registration of the Code-Aware RAG retriever.

Owner: Developer A. Developer B never edits this file.

The application finds the retriever through this module
(``buildsage.common.retriever_registry.discover_retrievers``). It is runtime code. It has nothing
to do with test registration (``tests/code_rag/contract_registration.py``), which only feeds the
shared contract test suites.

Registration is cheap. Importing this module, or calling :func:`register`, opens no index and loads
no model. The factory does the work, and only when the application asks for the retriever.
"""

from __future__ import annotations

from buildsage.common.errors import ConfigurationError
from buildsage.common.retriever_registry import RetrieverRegistrar
from buildsage.common.settings import Settings
from buildsage.contracts.retrieval import Retriever

NAME = "code_rag"


def build_retriever(settings: Settings) -> Retriever:
    """Build the production code retriever from the validated settings.

    Raises:
        ConfigurationError: ``CODE_TAU_REL`` is not set. The relevance threshold has no default
            (OD-11). It is set from evaluation results (task 10.5) after approval.
    """
    if settings.code_tau_rel is None:
        msg = (
            "CODE_TAU_REL is not set. The relevance threshold has no default (OD-11): "
            "set it from the evaluation results in evaluation/code_rag/README.md"
        )
        raise ConfigurationError(msg, code="config.threshold_missing")
    from buildsage.code_rag.embedding import build_code_embedder
    from buildsage.code_rag.index import CodeIndex
    from buildsage.code_rag.retriever import CodeRetriever

    return CodeRetriever(
        CodeIndex(settings.code_index_dir),
        build_code_embedder(settings),
        tau_rel=settings.code_tau_rel,
        tau_conf=settings.code_tau_conf,
    )


def register(registrar: RetrieverRegistrar) -> None:
    """Register the Code-Aware RAG retriever."""
    registrar.register(NAME, build_retriever)
