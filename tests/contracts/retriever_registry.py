"""Registry of retriever factories for the shared retrieval contract suites (tasks 2.10, 2.11).

TEST-ONLY. This registry feeds the shared contract test suites and nothing else. The running
application never imports it. Production retrievers are discovered at runtime through
``buildsage.common.retriever_registry``, from ``buildsage.code_rag.registration`` (Developer A)
and ``buildsage.knowledge_rag.registration`` (Developer B). Test registration and production
registration are separate on purpose.

The suites in ``test_retrieval_contract_property.py`` and ``test_retrieval_determinism_property.py``
run against every registered factory. Both stubs are registered here, in this shared file.

The real retrievers register from **their owner's own test folder**, so Developer A and
Developer B never edit the same file:

* Developer A: ``tests/code_rag/contract_registration.py``
* Developer B: ``tests/knowledge_rag/contract_registration.py``

Both files exist as templates today. Each one calls :func:`register_retriever_factory` at import
time, with a name prefixed by the owner (for example ``"code_rag.real"``). This module finds them
on its own: it imports ``tests.<package>.contract_registration`` for every package under
``tests/`` that has one, so a new registration module needs no change here.
Factory contract. A factory builds a retriever over a given corpus::

    def factory(*, corpus, embedder, tau_rel, tau_conf) -> Retriever

* ``corpus``: ``CorpusEntry`` items. The factory must index them so that a result's ``result_id``
  equals the entry's ``entry_id`` and its metadata equals the entry's metadata. Entries without an
  ``evidence_ref`` model chunks that lost their reference and must be omitted and counted.
* ``embedder``: a ``FakeEmbedder``. The factory must use it, so rankings are reproducible and
  relevance equals ``max(0, cosine)``.
* ``tau_rel`` and ``tau_conf``: configured thresholds, or ``None``.
"""

from __future__ import annotations

import importlib
import importlib.util
import pkgutil
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from buildsage.contracts.enums import SourceType
from buildsage.contracts.protocols import Embedder
from buildsage.contracts.retrieval import Retriever
from buildsage.contracts.testing.stub_retrievers import (
    CorpusEntry,
    StubCodeRetriever,
    StubKnowledgeRetriever,
)

REGISTRATION_MODULE = "contract_registration"


class RetrieverFactory(Protocol):
    """Builds a retriever over ``corpus``. See the module docstring for the contract."""

    def __call__(
        self,
        *,
        corpus: Sequence[CorpusEntry],
        embedder: Embedder,
        tau_rel: float | None,
        tau_conf: float | None,
    ) -> Retriever: ...


@dataclass(frozen=True, slots=True)
class RetrieverRegistration:
    """A named factory and the kind of corpus it serves."""

    name: str
    source_type: SourceType
    factory: RetrieverFactory


_REGISTRY: dict[str, RetrieverRegistration] = {}


def register_retriever_factory(
    name: str, source_type: SourceType, factory: RetrieverFactory
) -> None:
    """Register a factory for the shared contract suites.

    Raises:
        ValueError: A factory with this name is already registered, or ``source_type`` is ``log``.
    """
    if source_type is SourceType.LOG:
        msg = "retrievers serve code or knowledge, never log"
        raise ValueError(msg)
    if name in _REGISTRY:
        msg = f"retriever factory {name!r} is already registered"
        raise ValueError(msg)
    _REGISTRY[name] = RetrieverRegistration(name, source_type, factory)


def _stub_code(
    *,
    corpus: Sequence[CorpusEntry],
    embedder: Embedder,
    tau_rel: float | None,
    tau_conf: float | None,
) -> Retriever:
    return StubCodeRetriever(corpus, embedder=embedder, tau_rel=tau_rel, tau_conf=tau_conf)


def _stub_knowledge(
    *,
    corpus: Sequence[CorpusEntry],
    embedder: Embedder,
    tau_rel: float | None,
    tau_conf: float | None,
) -> Retriever:
    return StubKnowledgeRetriever(corpus, embedder=embedder, tau_rel=tau_rel, tau_conf=tau_conf)


def discover_registration_modules() -> list[str]:
    """Names of ``tests.<package>.contract_registration`` modules that exist, sorted."""
    import tests

    found: list[str] = []
    for info in pkgutil.iter_modules(tests.__path__):
        if info.ispkg and importlib.util.find_spec(f"tests.{info.name}.{REGISTRATION_MODULE}"):
            found.append(f"tests.{info.name}.{REGISTRATION_MODULE}")
    return sorted(found)


def _load_registrations() -> None:
    for module in discover_registration_modules():
        importlib.import_module(module)


def unregister_retriever_factory(name: str) -> None:
    """Remove a factory. Only tests of the registry itself need this."""
    _REGISTRY.pop(name, None)


register_retriever_factory("stub_code", SourceType.CODE, _stub_code)
register_retriever_factory("stub_knowledge", SourceType.KNOWLEDGE, _stub_knowledge)
_load_registrations()


def registered() -> list[RetrieverRegistration]:
    """All registered factories, in registration order."""
    return list(_REGISTRY.values())
