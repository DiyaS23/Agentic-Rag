"""Production retriever registry: how the running application finds the two real retrievers.

This is **runtime** code. It is separate from the test registry in
``tests/contracts/retriever_registry.py``, which only feeds the shared contract test suites and is
never imported by the application.

Each RAG owns one registration module inside its own source package:

* Developer A: ``buildsage.code_rag.registration``
* Developer B: ``buildsage.knowledge_rag.registration``

A registration module defines ``register(registrar)``. It calls ``registrar.register(name,
factory)`` once per retriever it offers. The factory receives the validated ``Settings`` and
returns an object that satisfies the ``Retriever`` protocol. Registration must be cheap: importing
the module or calling ``register`` must not open an index or load a model. Heavy work belongs in
the factory, which runs only when the application asks for the retriever.

Neither developer edits the other's module, and neither edits this file. The registrar is bound to
one source type, so the Code RAG module can only register ``code`` retrievers and the Knowledge RAG
module only ``knowledge`` retrievers.

The application builds a registry once at startup with :func:`discover_retrievers` and passes it
to the components that need retrievers (constructor injection). There is no module-level registry.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from buildsage.common.errors import ConfigurationError
from buildsage.common.settings import Settings
from buildsage.contracts.enums import SourceType
from buildsage.contracts.retrieval import Retriever

RetrieverFactory = Callable[[Settings], Retriever]
"""Builds a ready-to-use retriever from the application settings."""

PRODUCTION_MODULES: Final[Mapping[SourceType, str]] = MappingProxyType(
    {
        SourceType.CODE: "buildsage.code_rag.registration",
        SourceType.KNOWLEDGE: "buildsage.knowledge_rag.registration",
    }
)
"""The registration module of each RAG. There are exactly two RAG systems."""


@dataclass(frozen=True, slots=True)
class RetrieverRegistration:
    """A named production retriever factory."""

    name: str
    source_type: SourceType
    factory: RetrieverFactory


class RetrieverRegistrar:
    """The object a registration module receives. It can only register one source type."""

    def __init__(self, source_type: SourceType, target: dict[str, RetrieverRegistration]) -> None:
        self._source_type = source_type
        self._target = target

    @property
    def source_type(self) -> SourceType:
        """The only source type this registrar accepts."""
        return self._source_type

    def register(self, name: str, factory: RetrieverFactory) -> None:
        """Offer a retriever to the application.

        Raises:
            ConfigurationError: The name is empty or already taken.
        """
        if not name.strip():
            msg = "a retriever needs a name"
            raise ConfigurationError(msg, code="config.retriever_registration")
        if name in self._target:
            msg = f"retriever {name!r} is already registered"
            raise ConfigurationError(msg, code="config.retriever_registration")
        self._target[name] = RetrieverRegistration(name, self._source_type, factory)


class RetrieverRegistry:
    """Read-only view of the production retrievers found at startup."""

    def __init__(self, registrations: Mapping[str, RetrieverRegistration]) -> None:
        self._registrations = dict(registrations)

    def names(self, source_type: SourceType | None = None) -> tuple[str, ...]:
        """Registered names, sorted. Optionally only those of one source type."""
        return tuple(
            sorted(
                n
                for n, r in self._registrations.items()
                if source_type is None or r.source_type is source_type
            )
        )

    def has(self, source_type: SourceType) -> bool:
        """Whether at least one retriever is registered for ``source_type``."""
        return bool(self.names(source_type))

    def build(self, name: str, settings: Settings) -> Retriever:
        """Build the named retriever.

        Raises:
            ConfigurationError: No retriever has that name.
        """
        try:
            registration = self._registrations[name]
        except KeyError:
            msg = f"no retriever named {name!r} is registered"
            raise ConfigurationError(msg, code="config.retriever_missing") from None
        return registration.factory(settings)

    def build_for(self, source_type: SourceType, settings: Settings) -> Retriever:
        """Build the single retriever registered for ``source_type``.

        Raises:
            ConfigurationError: None is registered, or several are (name one with ``build``).
        """
        names = self.names(source_type)
        if not names:
            msg = f"no {source_type.value} retriever is registered (is the RAG implemented?)"
            raise ConfigurationError(msg, code="config.retriever_missing")
        if len(names) > 1:
            msg = f"several {source_type.value} retrievers are registered: {', '.join(names)}"
            raise ConfigurationError(msg, code="config.retriever_ambiguous")
        return self.build(names[0], settings)


def discover_retrievers(
    modules: Mapping[SourceType, str] = PRODUCTION_MODULES,
) -> RetrieverRegistry:
    """Import each RAG's registration module and collect what it registers.

    A module that does not exist yet is skipped, so the application starts before both RAGs are
    implemented. Asking for the missing retriever later fails with a clear
    ``ConfigurationError``. A module that exists but fails to import, or has no ``register``
    function, is a defect and raises.

    Args:
        modules: Registration module name per source type. Tests inject fake modules.

    Returns:
        The registry of everything that was registered.

    Raises:
        ConfigurationError: A registration module is malformed or registers a duplicate name.
        ImportError: A registration module exists but cannot be imported.
    """
    found: dict[str, RetrieverRegistration] = {}
    for source_type, module_name in modules.items():
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            missing = exc.name or ""
            if module_name == missing or module_name.startswith(missing + "."):
                continue  # the registration module (or its package) does not exist yet
            raise
        register = getattr(module, "register", None)
        if not callable(register):
            msg = f"{module_name} must define register(registrar)"
            raise ConfigurationError(msg, code="config.retriever_registration")
        register(RetrieverRegistrar(source_type, found))
    return RetrieverRegistry(found)
