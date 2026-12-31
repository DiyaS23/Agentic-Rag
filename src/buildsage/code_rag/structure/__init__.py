"""Source structure extraction for Code-Aware RAG (task 9.4)."""

from __future__ import annotations

from buildsage.code_rag.structure.java import (
    JavaElement,
    JavaStructure,
    JavaStructureError,
    extract_java_structure,
)

__all__ = [
    "JavaElement",
    "JavaStructure",
    "JavaStructureError",
    "extract_java_structure",
]
