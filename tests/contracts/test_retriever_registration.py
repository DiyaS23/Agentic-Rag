"""Retriever registration: Developer A and Developer B register independently (decision 12)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from buildsage.contracts.enums import SourceType
from buildsage.contracts.testing.fake_embedder import FakeEmbedder
from buildsage.contracts.testing.stub_retrievers import StubCodeRetriever
from tests.contracts import retriever_registry as registry

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def clean_registry() -> Iterator[None]:
    before = {r.name for r in registry.registered()}
    yield
    for r in registry.registered():
        if r.name not in before:
            registry.unregister_retriever_factory(r.name)


def _factory(**kw: object) -> StubCodeRetriever:
    return StubCodeRetriever(kw.get("corpus", ()), embedder=FakeEmbedder())  # type: ignore[arg-type]


def test_each_developer_has_a_registration_module_in_their_own_test_folder() -> None:
    assert (ROOT / "tests" / "code_rag" / "contract_registration.py").is_file()
    assert (ROOT / "tests" / "knowledge_rag" / "contract_registration.py").is_file()
    shared = (ROOT / "tests" / "contracts" / "retriever_registry.py").read_text(encoding="utf-8")
    assert (
        "code_rag.real" not in shared.split('"""', 2)[2]
    )  # no real registration in the shared file
    for owner, folder in (("A", "code_rag"), ("B", "knowledge_rag")):
        text = (ROOT / "tests" / folder / "contract_registration.py").read_text(encoding="utf-8")
        assert f"Owner: Developer {owner}" in text


def test_the_registry_discovers_both_modules_without_a_hardcoded_list() -> None:
    found = registry.discover_registration_modules()
    assert "tests.code_rag.contract_registration" in found
    assert "tests.knowledge_rag.contract_registration" in found
    assert not hasattr(registry, "OPTIONAL_REGISTRATION_MODULES")


def test_only_the_stubs_and_the_owners_real_retrievers_are_registered() -> None:
    names = {r.name for r in registry.registered()}
    assert {"stub_code", "stub_knowledge"} <= names
    assert names <= {"stub_code", "stub_knowledge", "code_rag.real", "knowledge_rag.real"}


def test_a_new_factory_is_picked_up_and_duplicates_are_rejected(clean_registry: None) -> None:
    registry.register_retriever_factory("probe.code", SourceType.CODE, _factory)
    assert "probe.code" in {r.name for r in registry.registered()}
    with pytest.raises(ValueError, match="already registered"):
        registry.register_retriever_factory("probe.code", SourceType.CODE, _factory)
    registry.register_retriever_factory("probe.knowledge", SourceType.KNOWLEDGE, _factory)
    names = [r.name for r in registry.registered()]
    assert names.count("probe.code") == names.count("probe.knowledge") == 1


def test_a_real_registration_cannot_be_registered_twice() -> None:
    names = {r.name for r in registry.registered()}
    if "knowledge_rag.real" in names:
        with pytest.raises(ValueError, match="already registered"):
            registry.register_retriever_factory(
                "knowledge_rag.real", SourceType.KNOWLEDGE, _factory
            )


def test_log_is_not_a_retriever_source(clean_registry: None) -> None:
    with pytest.raises(ValueError, match="never log"):
        registry.register_retriever_factory("bad", SourceType.LOG, _factory)
