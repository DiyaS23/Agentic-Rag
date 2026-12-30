"""Import-boundary test (task 2.12).

Uses the standard-library ``ast`` module. It fails if

* Developer A's packages import Developer B's packages,
* Developer B's packages import Developer A's packages, or
* either side imports ``orchestration``, ``api`` or ``ui``.

Shared packages (``contracts``, ``common``, the orchestration adapters, ...) may import both sides.
Developers' tests count as part of their side. The checker also detects an import that is hidden
behind ``importlib.import_module("...")`` or ``__import__("...")`` with a constant string.

This file carries no marker, so it runs in CI.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

A_PREFIXES = (
    "buildsage.pipeline",
    "buildsage.code_rag",
    "buildsage.agents.log_analysis",
    "buildsage.agents.code_investigation",
    "tests.pipeline",
    "tests.code_rag",
    "tests.agents.log_analysis",
    "tests.agents.code_investigation",
)
B_PREFIXES = (
    "buildsage.knowledge_rag",
    "buildsage.agents.knowledge_retrieval",
    "buildsage.agents.fix_recommendation",
    "tests.knowledge_rag",
    "tests.agents.knowledge_retrieval",
    "tests.agents.fix_recommendation",
)
SHARED_ONLY_PREFIXES = (
    "buildsage.orchestration",
    "buildsage.api",
    "buildsage.ui",
    "ui",
    "tests.orchestration",
    "tests.api",
)
SCAN_ROOTS = ("src", "tests")


@dataclass(frozen=True, slots=True)
class Violation:
    """One forbidden import."""

    file: str
    line: int
    importer_side: str
    imported: str
    rule: str

    def __str__(self) -> str:
        return (
            f"{self.file}:{self.line}: {self.importer_side} imports {self.imported} ({self.rule})"
        )


def _matches(module: str, prefixes: tuple[str, ...]) -> bool:
    return any(module == p or module.startswith(p + ".") for p in prefixes)


def module_name(path: Path, root: Path) -> str:
    """Dotted module name of ``path`` relative to ``root`` (``src/`` is not part of the name)."""
    parts = list(path.relative_to(root).with_suffix("").parts)
    if parts and parts[0] == "src":
        parts = parts[1:]
    return ".".join(parts)


def _resolve_from(module: str, is_package: bool, node: ast.ImportFrom) -> list[str]:
    """Absolute dotted names that ``from X import a, b`` may refer to."""
    if node.level:
        package = module.split(".") if is_package else module.split(".")[:-1]
        base = package[: len(package) - (node.level - 1)] if node.level > 1 else package
        target = ".".join([*base, node.module] if node.module else base)
    else:
        target = node.module or ""
    names = [target]
    names.extend(f"{target}.{alias.name}" for alias in node.names if alias.name != "*")
    return names


def _dynamic_import_targets(node: ast.Call) -> list[str]:
    func = node.func
    name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
    if name in {"import_module", "__import__"} and node.args:
        first = node.args[0]
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            return [first.value]
    return []


def imports_of(source: str, module: str, *, is_package: bool = False) -> list[tuple[int, str]]:
    """Every ``(line, absolute module name)`` imported by ``source``."""
    found: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found.extend((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            found.extend((node.lineno, name) for name in _resolve_from(module, is_package, node))
        elif isinstance(node, ast.Call):
            found.extend((node.lineno, name) for name in _dynamic_import_targets(node))
    return found


def find_violations(root: Path) -> list[Violation]:
    """Scan ``root/src`` and ``root/tests`` and return every forbidden import."""
    violations: list[Violation] = []
    for scan_root in SCAN_ROOTS:
        base = root / scan_root
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            module = module_name(path, root)
            if _matches(module, A_PREFIXES):
                side, forbidden = "A", (*B_PREFIXES, *SHARED_ONLY_PREFIXES)
            elif _matches(module, B_PREFIXES):
                side, forbidden = "B", (*A_PREFIXES, *SHARED_ONLY_PREFIXES)
            else:
                continue
            rel = path.relative_to(root).as_posix()
            for line, imported in imports_of(
                path.read_text(encoding="utf-8"), module, is_package=path.name == "__init__.py"
            ):
                if _matches(imported, forbidden):
                    rule = (
                        "orchestration, api and ui are off limits"
                        if _matches(imported, SHARED_ONLY_PREFIXES)
                        else "A and B must not import each other"
                    )
                    violations.append(Violation(rel, line, side, imported, rule))
    return violations


# --------------------------------------------------------------------------- the real tree
def test_repository_has_no_forbidden_imports() -> None:
    violations = find_violations(REPO_ROOT)
    assert not violations, "\n".join(str(v) for v in violations)


def test_scan_actually_covers_the_developer_packages() -> None:
    """Guards against a layout change that would make the scan vacuous."""
    for prefix in (*A_PREFIXES, *B_PREFIXES):
        relative = Path(*prefix.split("."))
        candidates = [REPO_ROOT / "src" / relative, REPO_ROOT / relative]
        assert any(c.is_dir() for c in candidates), f"{prefix} does not exist"


def test_this_test_has_no_ci_excluding_marker() -> None:
    source = Path(__file__).read_text(encoding="utf-8")
    for marker in ("ollama", "eval", "slow"):
        assert "pytest.mark." + marker not in source


# --------------------------------------------------------------------------- seeded violations
def _write(root: Path, relative: str, body: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


@pytest.mark.parametrize(
    ("relative", "body", "imported"),
    [
        (
            "src/buildsage/code_rag/bad.py",
            "from buildsage.knowledge_rag.index import KnowledgeIndex\n",
            "buildsage.knowledge_rag.index",
        ),
        ("src/buildsage/pipeline/github/bad.py", "import buildsage.knowledge_rag\n", None),
        (
            "src/buildsage/agents/log_analysis/bad.py",
            "from buildsage.agents import fix_recommendation\n",
            "buildsage.agents.fix_recommendation",
        ),
        (
            "src/buildsage/knowledge_rag/bad.py",
            "from buildsage.code_rag import retriever\n",
            "buildsage.code_rag",
        ),
        (
            "src/buildsage/agents/fix_recommendation/bad.py",
            "import buildsage.pipeline.classification as c\n",
            "buildsage.pipeline.classification",
        ),
        (
            "src/buildsage/agents/knowledge_retrieval/bad.py",
            "from buildsage.orchestration.graph import build_graph\n",
            "buildsage.orchestration.graph",
        ),
        ("src/buildsage/code_rag/bad.py", "from buildsage.api import app\n", "buildsage.api"),
        ("src/buildsage/knowledge_rag/bad.py", "import ui.app\n", "ui.app"),
        (
            "src/buildsage/code_rag/sub/bad.py",
            "from ...knowledge_rag import x\n",
            "buildsage.knowledge_rag",
        ),
        (
            "src/buildsage/code_rag/bad.py",
            "import importlib\nimportlib.import_module('buildsage.knowledge_rag.index')\n",
            "buildsage.knowledge_rag.index",
        ),
        (
            "tests/code_rag/test_bad.py",
            "from buildsage.knowledge_rag import x\n",
            "buildsage.knowledge_rag",
        ),
        (
            "tests/knowledge_rag/test_bad.py",
            "from tests.code_rag.helpers import y\n",
            "tests.code_rag.helpers",
        ),
    ],
)
def test_a_seeded_violation_is_detected(
    tmp_path: Path, relative: str, body: str, imported: str | None
) -> None:
    _write(tmp_path, relative, body)
    violations = find_violations(tmp_path)
    assert violations, f"violation not detected in {relative}"
    if imported is not None:
        assert any(v.imported == imported for v in violations), [str(v) for v in violations]


def test_allowed_imports_are_not_flagged(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/buildsage/code_rag/ok.py",
        "from buildsage.contracts.retrieval import Retriever\n"
        "from buildsage.common.settings import Settings\n"
        "from buildsage.code_rag import other\n"
        "from . import sibling\n"
        "import os\n",
    )
    _write(
        tmp_path,
        "src/buildsage/knowledge_rag/ok.py",
        "from buildsage.contracts.testing.stub_retrievers import StubCodeRetriever\n",
    )
    # Shared packages may import both sides: that is how the graph wires them together.
    _write(
        tmp_path,
        "src/buildsage/orchestration/wiring.py",
        "from buildsage.code_rag import x\nfrom buildsage.knowledge_rag import y\n",
    )
    assert find_violations(tmp_path) == []


def test_a_prefix_name_clash_is_not_a_violation(tmp_path: Path) -> None:
    """``buildsage.knowledge_rag_extra`` is not inside ``buildsage.knowledge_rag``."""
    _write(
        tmp_path,
        "src/buildsage/code_rag/ok.py",
        "from buildsage.knowledge_rag_extra import z\n",
    )
    assert find_violations(tmp_path) == []
