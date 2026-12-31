"""Java structure extractor (task 9.4, requirement 6.2, decision OD-9: tree-sitter).

``extract_java_structure`` parses one Java source file and returns its types (classes,
interfaces, enums, records, annotation types), methods, constructors and fields with names,
signatures and 1-based inclusive line ranges.

Line model: identical to ``buildsage.code_rag.chunking`` (lines end with ``\\n``, ``\\r\\n`` or a
lone ``\\r``), so ``start_line``/``end_line`` can be used directly with ``split_lines``. The
tree-sitter row numbers are not used, because tree-sitter only counts ``\\n``.

Ranges: ``start_line`` is the first line of the declaration including its annotations and
modifiers; ``end_line`` is the line of its last token (closing brace or semicolon).
``doc_start_line`` is the first line of an immediately preceding Javadoc comment, or ``None``.
Several fields declared together (``int a, b;``) give one element each with the same range.

Signature: modifiers (without annotations), type parameters, return type, name, parameters and
``throws`` clause, with whitespace collapsed to single spaces. Annotations are in
``annotations`` (as written, for example ``@Test`` or ``@Value("x")``). For types the
signature is the header up to the body (``public class A<T> extends B implements C``).
Fields are ``<modifiers> <type> <name>`` without the initializer.

Scope: members of types are extracted, including nested types. Local and anonymous classes
inside method bodies and enum constants are not extracted.

Syntax errors: tree-sitter recovers from errors, so ranges next to an error cannot be trusted.
By default ``JavaStructureError`` (a ``StructureParseError``, so the chunker registry falls back
to line windows) is raised, with the 1-based ``error_lines``. With ``allow_errors=True`` the
partial structure is returned with ``has_errors`` and ``error_lines`` set.

Test detection (``is_test``): a method is a test if it has a JUnit or TestNG test annotation.
A type is a test if the path is a test path (``src/test/``), its name ends with ``Test``,
``Tests`` or ``IT``, it has ``@Nested``, or it declares a test method.

``tree_sitter`` is imported lazily, so importing this module stays cheap.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass, replace
from functools import cache
from typing import TYPE_CHECKING, Literal

from buildsage.code_rag.chunking import StructureParseError, decode_text, is_test_path, split_lines

if TYPE_CHECKING:
    from tree_sitter import Node, Parser

ElementKind = Literal[
    "class", "interface", "enum", "record", "annotation", "method", "constructor", "field"
]

_TYPE_NODES: dict[str, ElementKind] = {
    "class_declaration": "class",
    "interface_declaration": "interface",
    "enum_declaration": "enum",
    "record_declaration": "record",
    "annotation_type_declaration": "annotation",
}
_BODY_NODES = frozenset(
    {"class_body", "interface_body", "enum_body", "annotation_type_body", "enum_body_declarations"}
)
_TEST_ANNOTATIONS = frozenset(
    {"Test", "ParameterizedTest", "RepeatedTest", "TestFactory", "TestTemplate"}
)
_TEST_CLASS_NAME = re.compile(r"(Test|Tests|IT)$")
_SPACES = re.compile(r"\s+")
_PAREN_SPACE = re.compile(r"(?<=\() | (?=\))")


class JavaStructureError(StructureParseError):
    """The Java source has syntax errors (or could not be parsed)."""

    def __init__(self, message: str, error_lines: tuple[int, ...] = ()) -> None:
        super().__init__(message)
        self.error_lines = error_lines


@dataclass(frozen=True)
class JavaElement:
    """A type, method, constructor or field of a Java file."""

    kind: ElementKind
    name: str
    qualified_name: str  # Outer.Inner.member (no package)
    signature: str
    start_line: int
    end_line: int
    parent: str | None  # qualified name of the enclosing type
    annotations: tuple[str, ...] = ()
    doc_start_line: int | None = None
    is_test: bool = False


@dataclass(frozen=True)
class JavaStructure:
    """Extraction result, elements in source order (a type before its members)."""

    path: str
    line_count: int
    package: str | None
    elements: tuple[JavaElement, ...]
    has_errors: bool = False
    error_lines: tuple[int, ...] = ()


@cache
def _parser() -> Parser:
    import tree_sitter_java
    from tree_sitter import Language, Parser

    return Parser(Language(tree_sitter_java.language()))


class _Lines:
    """Maps UTF-8 byte offsets to 1-based line numbers using the chunking line model."""

    def __init__(self, lines: list[str]) -> None:
        self.starts: list[int] = []
        offset = 0
        for line in lines:
            self.starts.append(offset)
            offset += len(line.encode("utf-8"))
        self.count = len(lines)

    def line_at(self, byte_offset: int) -> int:
        if not self.starts:
            return 1
        return min(bisect_right(self.starts, byte_offset), self.count)


def _text(node: Node) -> str:
    return (node.text or b"").decode("utf-8", errors="replace")


def _collapse(text: str) -> str:
    return _PAREN_SPACE.sub("", _SPACES.sub(" ", text).strip())


def _error_nodes(root: Node) -> list[Node]:
    found: list[Node] = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == "ERROR" or node.is_missing:
            found.append(node)
        elif node.has_error:
            stack.extend(node.children)
    return found


def _modifier_parts(node: Node) -> tuple[list[str], list[str]]:
    """Return (annotations, modifier keywords) of a declaration."""
    annotations: list[str] = []
    keywords: list[str] = []
    for child in node.children:
        if child.type != "modifiers":
            continue
        for part in child.children:
            if part.type in ("annotation", "marker_annotation"):
                annotations.append(_collapse(_text(part)))
            else:
                keywords.append(_collapse(_text(part)))
    return annotations, keywords


def _annotation_simple_name(annotation: str) -> str:
    name = re.split(r"[(\s]", annotation[1:], maxsplit=1)[0]
    return name.rsplit(".", 1)[-1]


def _signature(node: Node, keywords: list[str], body: Node | None, drop_semicolon: bool) -> str:
    """Modifiers (no annotations) plus the source from the first non-modifier child to the body."""
    rest = [c for c in node.children if c.type != "modifiers"]
    if not rest:
        return _collapse(" ".join(keywords))
    end = body.start_byte if body is not None else node.end_byte
    data = node.text or b""
    chunk = data[rest[0].start_byte - node.start_byte : end - node.start_byte]
    text = chunk.decode("utf-8", errors="replace").strip()
    if drop_semicolon and text.endswith(";"):
        text = text[:-1]
    return _collapse(" ".join([*keywords, text]))


def _doc_start(node: Node, lines: _Lines) -> int | None:
    prev = node.prev_sibling
    if prev is None or prev.type != "block_comment" or not _text(prev).startswith("/**"):
        return None
    if lines.line_at(prev.end_byte - 1) < lines.line_at(node.start_byte) - 1:
        return None
    return lines.line_at(prev.start_byte)


class _Extractor:
    def __init__(self, path: str, lines: _Lines) -> None:
        self.lines = lines
        self.path_is_test = is_test_path(path)
        self.elements: list[JavaElement] = []

    def _make(
        self,
        kind: ElementKind,
        name: str,
        node: Node,
        parent: str | None,
        signature: str,
        annotations: list[str],
        is_test: bool,
    ) -> JavaElement:
        return JavaElement(
            kind=kind,
            name=name,
            qualified_name=f"{parent}.{name}" if parent else name,
            signature=signature,
            start_line=self.lines.line_at(node.start_byte),
            end_line=self.lines.line_at(max(node.end_byte - 1, node.start_byte)),
            parent=parent,
            annotations=tuple(annotations),
            doc_start_line=_doc_start(node, self.lines),
            is_test=is_test,
        )

    def visit_container(self, container: Node, parent: str | None) -> None:
        for child in container.children:
            if child.type in _TYPE_NODES:
                self.visit_type(child, parent)
            elif child.type in ("method_declaration", "annotation_type_element_declaration"):
                self.visit_method(child, parent)
            elif child.type in ("constructor_declaration", "compact_constructor_declaration"):
                self.visit_constructor(child, parent)
            elif child.type in ("field_declaration", "constant_declaration"):
                self.visit_field(child, parent)
            elif child.type in _BODY_NODES:
                self.visit_container(child, parent)

    def visit_type(self, node: Node, parent: str | None) -> None:
        name_node = node.child_by_field_name("name")
        body = node.child_by_field_name("body")
        if name_node is None or body is None:
            return
        name = _text(name_node)
        annotations, keywords = _modifier_parts(node)
        kind = _TYPE_NODES[node.type]
        signature = _signature(node, keywords, body, drop_semicolon=False)
        index = len(self.elements)
        tested = (
            self.path_is_test
            or bool(_TEST_CLASS_NAME.search(name))
            or any(_annotation_simple_name(a) == "Nested" for a in annotations)
        )
        element = self._make(kind, name, node, parent, signature, annotations, tested)
        self.elements.append(element)
        self.visit_container(body, element.qualified_name)
        if not tested and any(
            e.is_test and e.kind == "method" and e.parent == element.qualified_name
            for e in self.elements[index + 1 :]
        ):
            self.elements[index] = replace(element, is_test=True)

    def visit_method(self, node: Node, parent: str | None) -> None:
        name_node = node.child_by_field_name("name")
        if name_node is None:
            return
        annotations, keywords = _modifier_parts(node)
        body = node.child_by_field_name("body")
        tested = any(_annotation_simple_name(a) in _TEST_ANNOTATIONS for a in annotations)
        signature = _signature(node, keywords, body, drop_semicolon=True)
        self.elements.append(
            self._make("method", _text(name_node), node, parent, signature, annotations, tested)
        )

    def visit_constructor(self, node: Node, parent: str | None) -> None:
        name_node = node.child_by_field_name("name")
        if name_node is None:
            return
        annotations, keywords = _modifier_parts(node)
        body = node.child_by_field_name("body")
        signature = _signature(node, keywords, body, drop_semicolon=True)
        self.elements.append(
            self._make("constructor", _text(name_node), node, parent, signature, annotations, False)
        )

    def visit_field(self, node: Node, parent: str | None) -> None:
        type_node = node.child_by_field_name("type")
        if type_node is None:
            return
        annotations, keywords = _modifier_parts(node)
        type_text = _collapse(_text(type_node))
        for declarator in node.children_by_field_name("declarator"):
            name_node = declarator.child_by_field_name("name")
            if name_node is None:
                continue
            name = _text(name_node)
            dims = declarator.child_by_field_name("dimensions")
            suffix = _collapse(_text(dims)) if dims is not None else ""
            signature = _collapse(" ".join([*keywords, type_text, f"{name}{suffix}"]))
            self.elements.append(
                self._make("field", name, node, parent, signature, annotations, False)
            )


def _package_name(root: Node) -> str | None:
    for child in root.children:
        if child.type == "package_declaration":
            for part in child.children:
                if part.type in ("scoped_identifier", "identifier"):
                    return _collapse(_text(part))
    return None


def extract_java_structure(
    source: str | bytes, path: str = "", *, allow_errors: bool = False
) -> JavaStructure:
    """Extract the structure of one Java file. See the module docstring.

    Raises ``JavaStructureError`` on syntax errors unless ``allow_errors`` is true.
    """
    text = decode_text(source) if isinstance(source, bytes) else source
    lines = _Lines(split_lines(text))
    try:
        tree = _parser().parse(text.encode("utf-8"))
    except Exception as exc:  # any parser failure triggers the fallback
        raise JavaStructureError(f"Java parser failed: {exc}") from exc
    root = tree.root_node
    errors = _error_nodes(root) if root.has_error else []
    error_lines = tuple(sorted({lines.line_at(e.start_byte) for e in errors}))
    if errors and not allow_errors:
        shown = ", ".join(str(n) for n in error_lines[:5])
        raise JavaStructureError(f"Java syntax error near line(s) {shown}", error_lines)
    extractor = _Extractor(path, lines)
    extractor.visit_container(root, None)
    return JavaStructure(
        path=path,
        line_count=lines.count,
        package=_package_name(root),
        elements=tuple(extractor.elements),
        has_errors=bool(errors),
        error_lines=error_lines,
    )
