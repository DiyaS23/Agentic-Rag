"""Production registration of the Knowledge RAG retriever.

Owner: Developer B. Developer A never edits this file.

The application finds the retriever through this module
(``buildsage.common.retriever_registry.discover_retrievers``). It is runtime code. It has nothing
to do with test registration (``tests/knowledge_rag/contract_registration.py``), which only feeds
the shared contract test suites.

Registration is cheap. Importing this module, or calling :func:`register`, opens no index and loads
no model. The factory does the work, and only when the application asks for the retriever.
"""

from __future__ import annotations

from buildsage.common.errors import ConfigurationError
from buildsage.common.retriever_registry import RetrieverRegistrar
from buildsage.common.settings import Settings
from buildsage.contracts.retrieval import Retriever

NAME = "knowledge_rag"


def build_retriever(settings: Settings) -> Retriever:
    """Build the production knowledge retriever from the validated settings.

    Raises:
        ConfigurationError: ``KNOWLEDGE_TAU_REL`` is not set. The relevance threshold has no
            default (OD-11). It is set from evaluation results. Run the evaluation harness and
            approve a value first.
    """
    if settings.knowledge_tau_rel is None:
        msg = (
            "KNOWLEDGE_TAU_REL is not set. The relevance threshold has no default (OD-11): "
            "set it from the evaluation results in evaluation/knowledge_rag/README.md"
        )
        raise ConfigurationError(msg, code="config.threshold_missing")
    from buildsage.knowledge_rag.config import KnowledgeRagConfig
    from buildsage.knowledge_rag.embedding import SentenceTransformerEmbedder
    from buildsage.knowledge_rag.index import KnowledgeIndex
    from buildsage.knowledge_rag.retriever import KnowledgeRetriever

    config = KnowledgeRagConfig.from_settings(settings)
    embedder = SentenceTransformerEmbedder(
        settings.knowledge_embedding_model, batch_size=settings.embed_batch_size
    )
    index = KnowledgeIndex(settings.knowledge_index_dir, config)
    return KnowledgeRetriever(
        index,
        embedder,
        tau_rel=settings.knowledge_tau_rel,
        tau_conf=settings.knowledge_tau_conf,
        include_deprecated=config.include_deprecated,
    )


def register(registrar: RetrieverRegistrar) -> None:
    """Register the Knowledge RAG retriever."""
    registrar.register(NAME, build_retriever)
