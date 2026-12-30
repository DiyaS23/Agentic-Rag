"""Property 16: contract serialization round trip (task 2.9).

Feature: buildsage-requirements, Property 16: Contract serialization round trip

For every contract model, JSON serialization followed by parsing returns an equal instance. Each
model is exercised with at least 100 generated examples.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import BaseModel

import buildsage.contracts
from buildsage.contracts.base import ContractModel
from tests.contracts.strategies import contract_strategies

STRATEGIES = contract_strategies()
EXAMPLES = 100


def _discover_contract_models() -> set[type[ContractModel]]:
    """All concrete contract models defined in ``buildsage.contracts`` (and the stub corpus)."""
    found: set[type[ContractModel]] = set()
    for info in pkgutil.walk_packages(buildsage.contracts.__path__, "buildsage.contracts."):
        module = importlib.import_module(info.name)
        for _, cls in inspect.getmembers(module, inspect.isclass):
            if (
                issubclass(cls, ContractModel)
                and cls is not ContractModel
                and cls.__module__ == module.__name__
                and not cls.__pydantic_generic_metadata__["origin"]
            ):
                found.add(cls)
    return found


def test_every_contract_model_has_a_strategy() -> None:
    missing = sorted(m.__name__ for m in _discover_contract_models() - set(STRATEGIES))
    assert not missing, f"models without a Hypothesis strategy: {missing}"


def test_strategy_registry_has_no_stale_entries() -> None:
    stale = sorted(m.__name__ for m in set(STRATEGIES) - _discover_contract_models())
    assert not stale, f"strategies for models that no longer exist: {stale}"


@pytest.mark.parametrize("model", list(STRATEGIES), ids=lambda m: m.__name__)
@settings(max_examples=EXAMPLES)
@given(data=st.data())
def test_json_round_trip_returns_an_equal_instance(
    model: type[ContractModel], data: st.DataObject
) -> None:
    instance: Any = data.draw(STRATEGIES[model])
    assert isinstance(instance, model)
    concrete = type(instance)  # generic envelopes are parametrized, so use the concrete class
    restored = concrete.model_validate_json(instance.model_dump_json())
    assert restored == instance
    assert type(restored) is concrete
    # A second trip is stable.
    assert restored.model_dump_json() == instance.model_dump_json()


@pytest.mark.parametrize("model", list(STRATEGIES), ids=lambda m: m.__name__)
def test_every_model_has_a_json_schema(model: type[BaseModel]) -> None:
    """Agent outputs are sent to Ollama as JSON schemas, so every model must produce one."""
    if model.__pydantic_generic_metadata__["parameters"]:
        pytest.skip("unparametrized generic envelope")
    assert model.model_json_schema()
