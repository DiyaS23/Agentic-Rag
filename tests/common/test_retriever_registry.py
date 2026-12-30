"""Production retriever discovery (decision record, "Retriever registration").

The production registry is runtime code. It is independent of the test-only registry used by the
shared contract suites.
"""

from __future__ import annotations

import ast
import sys
import types
from collections.abc import Iterator
from pathlib import Path

import pytest

from buildsage.common.errors import ConfigurationError
from buildsage.common.retriever_registry import (
    PRODUCTION_MODULES,
    RetrieverRegistrar,
    RetrieverRegistry,
    discover_retrievers,
)
from buildsage.common.settings import Settings, load_settings
from buildsage.contracts.enums import SourceType
from buildsage.contracts.retrieval import RetrievalQuery, Retriever
from buildsage.contracts.testing.factories import (
    make_code_corpus_entry,
    make_knowledge_corpus_entry,
)
from buildsage.contracts.testing.stub_retrievers import StubCodeRetriever, StubKnowledgeRetriever

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "buildsage"


def _install(name: str, register: object | None) -> None:
    module = types.ModuleType(name)
    if register is not None:
        module.register = register  # type: ignore[attr-defined]
    sys.modules[name] = module


@pytest.fixture
def fake_modules() -> Iterator[dict[SourceType, str]]:
    names = {
        SourceType.CODE: "fake_prod.code_registration",
        SourceType.KNOWLEDGE: "fake_prod.knowledge_registration",
    }
    yield names
    for name in names.values():
        sys.modules.pop(name, None)
    sys.modules.pop("fake_prod", None)


def _settings() -> Settings:
    return load_settings(env_file=None)


def _code_register(registrar: RetrieverRegistrar) -> None:
    def build(settings: Settings) -> Retriever:
        return StubCodeRetriever((make_code_corpus_entry("c1", "null pointer"),))

    registrar.register("code_rag", build)


def _knowledge_register(registrar: RetrieverRegistrar) -> None:
    def build(settings: Settings) -> Retriever:
        return StubKnowledgeRetriever((make_knowledge_corpus_entry("k1", "null pointer"),))

    registrar.register("knowledge_rag", build)


# --------------------------------------------------------------------------- the real modules
def test_the_production_modules_are_in_each_rags_own_source_package() -> None:
    assert PRODUCTION_MODULES[SourceType.CODE] == "buildsage.code_rag.registration"
    assert PRODUCTION_MODULES[SourceType.KNOWLEDGE] == "buildsage.knowledge_rag.registration"
    assert (SRC / "code_rag" / "registration.py").is_file()
    assert (SRC / "knowledge_rag" / "registration.py").is_file()
    assert "Owner: Developer A" in (SRC / "code_rag" / "registration.py").read_text("utf-8")
    assert "Owner: Developer B" in (SRC / "knowledge_rag" / "registration.py").read_text("utf-8")


def test_the_real_modules_import_and_each_rag_registers_only_its_own_kind() -> None:
    """Developer B has registered ``knowledge_rag``. The Code RAG module may still be empty."""
    registry = discover_retrievers()
    assert registry.names(SourceType.KNOWLEDGE) == ("knowledge_rag",)
    assert registry.names(SourceType.CODE) in ((), ("code_rag",))
    if not registry.has(SourceType.CODE):
        with pytest.raises(ConfigurationError, match=r"no code retriever is registered"):
            registry.build_for(SourceType.CODE, _settings())


def test_production_code_never_imports_test_modules() -> None:
    offenders: list[str] = []
    for path in SRC.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            offenders.extend(
                f"{path.relative_to(ROOT)} imports {n}"
                for n in names
                if n == "tests" or n.startswith("tests.")
            )
    assert not offenders, offenders


def test_the_test_registry_does_not_feed_production_and_vice_versa() -> None:
    test_registry = (ROOT / "tests" / "contracts" / "retriever_registry.py").read_text("utf-8")
    assert "buildsage.common.retriever_registry" in test_registry  # named in the docstring only
    tree = ast.parse(test_registry)
    imported = {
        n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module is not None
    }
    assert "buildsage.common.retriever_registry" not in imported
    assert not any(m.endswith("registration") for m in imported)


# --------------------------------------------------------------------------- discovery
def test_both_production_retrievers_are_discoverable_independently(
    fake_modules: dict[SourceType, str],
) -> None:
    _install(fake_modules[SourceType.CODE], _code_register)
    _install(fake_modules[SourceType.KNOWLEDGE], _knowledge_register)
    registry = discover_retrievers(fake_modules)
    assert registry.names() == ("code_rag", "knowledge_rag")
    assert registry.names(SourceType.CODE) == ("code_rag",)
    assert registry.names(SourceType.KNOWLEDGE) == ("knowledge_rag",)
    code = registry.build_for(SourceType.CODE, _settings())
    knowledge = registry.build_for(SourceType.KNOWLEDGE, _settings())
    assert code.retrieve(RetrievalQuery(text="null pointer")).results[0].result_id == "c1"
    assert knowledge.retrieve(RetrievalQuery(text="null pointer")).results[0].result_id == "k1"


def test_one_rag_can_be_present_without_the_other(fake_modules: dict[SourceType, str]) -> None:
    _install(fake_modules[SourceType.CODE], _code_register)
    registry = discover_retrievers(fake_modules)  # the knowledge module does not exist yet
    assert registry.has(SourceType.CODE)
    assert not registry.has(SourceType.KNOWLEDGE)
    with pytest.raises(ConfigurationError, match="knowledge retriever"):
        registry.build_for(SourceType.KNOWLEDGE, _settings())


def test_each_retriever_gets_the_source_type_of_the_module_that_registered_it(
    fake_modules: dict[SourceType, str],
) -> None:
    """The registrar is bound to its module's slot, so a module cannot claim the other kind."""
    _install(fake_modules[SourceType.CODE], _code_register)
    _install(fake_modules[SourceType.KNOWLEDGE], _knowledge_register)
    registry = discover_retrievers(fake_modules)
    assert registry.names(SourceType.CODE) == ("code_rag",)
    assert "code_rag" not in registry.names(SourceType.KNOWLEDGE)


def test_the_two_modules_cannot_collide_or_overwrite_each_other(
    fake_modules: dict[SourceType, str],
) -> None:
    _install(fake_modules[SourceType.CODE], _code_register)
    _install(fake_modules[SourceType.KNOWLEDGE], _code_register)  # same name, other module
    with pytest.raises(ConfigurationError, match="already registered"):
        discover_retrievers(fake_modules)


def test_several_retrievers_of_one_kind_need_an_explicit_name(
    fake_modules: dict[SourceType, str],
) -> None:
    def register(registrar: RetrieverRegistrar) -> None:
        _code_register(registrar)
        registrar.register("code_rag_alt", lambda settings: StubCodeRetriever())

    _install(fake_modules[SourceType.CODE], register)
    registry = discover_retrievers({SourceType.CODE: fake_modules[SourceType.CODE]})
    with pytest.raises(ConfigurationError, match="several code retrievers"):
        registry.build_for(SourceType.CODE, _settings())
    assert isinstance(registry.build("code_rag_alt", _settings()), StubCodeRetriever)
    with pytest.raises(ConfigurationError, match="no retriever named"):
        registry.build("nope", _settings())


def test_registration_is_cheap_the_factory_runs_only_when_asked(
    fake_modules: dict[SourceType, str],
) -> None:
    built: list[str] = []

    def register(registrar: RetrieverRegistrar) -> None:
        def factory(settings: Settings) -> Retriever:
            built.append("built")
            return StubCodeRetriever()

        registrar.register("code_rag", factory)

    _install(fake_modules[SourceType.CODE], register)
    registry = discover_retrievers({SourceType.CODE: fake_modules[SourceType.CODE]})
    assert built == []
    registry.build_for(SourceType.CODE, _settings())
    assert built == ["built"]


def test_a_broken_module_is_an_error_not_a_silent_skip(
    fake_modules: dict[SourceType, str],
) -> None:
    _install(fake_modules[SourceType.CODE], None)  # no register()
    with pytest.raises(ConfigurationError, match="register"):
        discover_retrievers({SourceType.CODE: fake_modules[SourceType.CODE]})


def test_an_import_error_inside_a_registration_module_is_not_hidden(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "broken_rag_pkg.py").write_text("import module_that_does_not_exist_xyz\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(ModuleNotFoundError, match="module_that_does_not_exist_xyz"):
        discover_retrievers({SourceType.CODE: "broken_rag_pkg"})
    sys.modules.pop("broken_rag_pkg", None)


def test_registrar_rejects_empty_names_and_is_bound_to_one_source_type() -> None:
    target: dict = {}  # type: ignore[type-arg]
    registrar = RetrieverRegistrar(SourceType.KNOWLEDGE, target)
    assert registrar.source_type is SourceType.KNOWLEDGE
    with pytest.raises(ConfigurationError, match="needs a name"):
        registrar.register("  ", lambda settings: StubKnowledgeRetriever())
    registrar.register("k", lambda settings: StubKnowledgeRetriever())
    assert target["k"].source_type is SourceType.KNOWLEDGE
    assert isinstance(RetrieverRegistry(target), RetrieverRegistry)
