"""Smoke tests: the package imports and exposes the shared version."""

from __future__ import annotations

import importlib

import buildsage
from buildsage.contracts.version import SCHEMA_VERSION


def test_package_imports() -> None:
    assert buildsage.__doc__


def test_schema_version_is_defined() -> None:
    assert SCHEMA_VERSION == "1.1"


def test_every_layout_package_is_importable() -> None:
    for name in (
        "contracts",
        "contracts.testing",
        "common",
        "pipeline",
        "pipeline.github",
        "pipeline.logs",
        "pipeline.classification",
        "code_rag",
        "agents",
        "agents.log_analysis",
        "agents.code_investigation",
        "agents.knowledge_retrieval",
        "agents.fix_recommendation",
        "knowledge_rag",
        "synthesis",
        "validation",
        "reporting",
        "orchestration",
        "persistence",
        "api",
    ):
        assert importlib.import_module(f"buildsage.{name}")
