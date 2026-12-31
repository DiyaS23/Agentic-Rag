"""Tests for the Java structure extractor (task 9.4, requirement 6.2)."""

from __future__ import annotations

from pathlib import Path

import pytest

from buildsage.code_rag.chunking import StructureParseError, split_lines
from buildsage.code_rag.structure import (
    JavaElement,
    JavaStructureError,
    extract_java_structure,
)

APP = Path(__file__).resolve().parents[2] / "datasets" / "dev_a" / "java_app"


def _by_name(elements: tuple[JavaElement, ...]) -> dict[str, JavaElement]:
    return {e.qualified_name: e for e in elements}


def test_synthetic_app_ranges_match_files() -> None:
    files = sorted(APP.glob("src/**/*.java"))
    assert len(files) == 15
    for file in files:
        path = file.relative_to(APP).as_posix()
        lines = split_lines(file.read_text(encoding="utf-8"))
        structure = extract_java_structure(file.read_bytes(), path)
        assert structure.line_count == len(lines)
        assert structure.package is not None
        types = [e for e in structure.elements if e.parent is None]
        assert [t.name for t in types] == [file.stem]
        interfaces = {e.name for e in structure.elements if e.kind == "interface"}
        for e in structure.elements:
            assert 1 <= e.start_line <= e.end_line <= len(lines)
            first = lines[e.start_line - 1]
            last = lines[e.end_line - 1].rstrip()
            if e.kind == "field":
                assert e.name in "".join(lines[e.start_line - 1 : e.end_line])
                assert last.endswith(";")
            elif e.kind in ("method", "constructor") and e.parent in interfaces:
                assert last.endswith(";")
            else:
                assert last.endswith("}")
            if e.kind != "field":
                assert e.name in "".join(lines[e.start_line - 1 : e.end_line])
            assert first.strip()
            for annotation in e.annotations:
                assert annotation in "".join(lines[e.start_line - 1 : e.end_line])


def test_synthetic_app_order_service_and_tests() -> None:
    path = "src/main/java/com/example/orders/service/OrderService.java"
    structure = extract_java_structure((APP / path).read_text(encoding="utf-8"), path)
    found = _by_name(structure.elements)
    assert found["OrderService"].kind == "class"
    assert (found["OrderService"].start_line, found["OrderService"].end_line) == (12, 48)
    assert found["OrderService"].annotations == ("@Service",)
    create = found["OrderService.createOrder"]
    assert (create.start_line, create.end_line) == (23, 30)
    assert create.signature == "public Order createOrder(Long customerId, BigDecimal total)"
    assert found["OrderService.OrderService"].kind == "constructor"
    assert found["OrderService.orderRepository"].kind == "field"
    assert not any(e.is_test for e in structure.elements)

    test_path = "src/test/java/com/example/orders/service/OrderServiceTest.java"
    tested = extract_java_structure((APP / test_path).read_text(encoding="utf-8"), test_path)
    tests = [e.name for e in tested.elements if e.is_test and e.kind == "method"]
    assert tests == [
        "createOrder_ShouldReturnOrder",
        "createOrder_UnknownCustomer_ShouldThrow",
        "cancelOrder_ShouldSetCancelledStatus",
    ]
    assert _by_name(tested.elements)["OrderServiceTest"].is_test


def test_interface_enum_and_javadoc() -> None:
    path = "src/main/java/com/example/orders/repository/CustomerRepository.java"
    structure = extract_java_structure((APP / path).read_text(encoding="utf-8"), path)
    found = _by_name(structure.elements)
    assert found["CustomerRepository"].kind == "interface"
    assert found["CustomerRepository.findById"].doc_start_line == 7
    assert found["CustomerRepository.findById"].signature == "Customer findById(Long id)"
    enum = extract_java_structure(
        (APP / "src/main/java/com/example/orders/model/OrderStatus.java").read_text(), "x.java"
    )
    assert [(e.kind, e.name) for e in enum.elements] == [("enum", "OrderStatus")]


COMPLEX = """\
package a.b;

import java.util.*;

/**
 * Doc.
 */
@Deprecated
public abstract class Outer<T extends Comparable<T>>
        extends Base implements Runnable {

    private static final int A = 1, B[] = {2};

    @Override
    public <R> Map<String, List<R>> convert(
            List<? extends T> in,
            Function<T, R> fn)
            throws IOException {
        Runnable r = new Runnable() { public void run() {} };
        class Local { void hidden() {} }
        return null;
    }

    abstract void todo();

    Outer(int x) { }

    /** Inner doc. */
    static class Inner {
        @Test
        void checks() { }
    }

    enum Color { RED, GREEN; int code() { return 1; } }

    record Point(int x, int y) {
        Point { }
        int sum() { return x + y; }
    }

    @interface Marker { String value(); }
}
"""


def test_nested_generics_multiline_annotations_and_javadoc() -> None:
    structure = extract_java_structure(COMPLEX, "src/main/java/a/b/Outer.java")
    found = _by_name(structure.elements)
    lines = split_lines(COMPLEX)

    outer = found["Outer"]
    assert (outer.start_line, outer.end_line, outer.doc_start_line) == (8, 42, 5)
    assert outer.annotations == ("@Deprecated",)
    assert outer.signature == (
        "public abstract class Outer<T extends Comparable<T>> extends Base implements Runnable"
    )
    assert lines[outer.start_line - 1].startswith("@Deprecated")

    convert = found["Outer.convert"]
    assert (convert.start_line, convert.end_line) == (14, 22)
    assert convert.signature == (
        "public <R> Map<String, List<R>> convert(List<? extends T> in, Function<T, R> fn) "
        "throws IOException"
    )
    assert "hidden" not in found
    assert "Outer.hidden" not in found
    assert "Outer.run" not in found

    assert found["Outer.A"].signature == "private static final int A"
    assert found["Outer.B"].signature == "private static final int B[]"
    assert found["Outer.A"].start_line == found["Outer.B"].start_line == 12
    assert found["Outer.todo"].signature == "abstract void todo()"
    assert found["Outer.todo"].end_line == 24
    assert found["Outer.Outer"].kind == "constructor"

    inner = found["Outer.Inner"]
    assert (inner.kind, inner.parent, inner.doc_start_line) == ("class", "Outer", 28)
    assert found["Outer.Inner.checks"].is_test
    assert inner.is_test  # declares a test method
    assert not outer.is_test

    assert found["Outer.Color"].kind == "enum"
    assert found["Outer.Color.code"].kind == "method"
    assert found["Outer.Point"].kind == "record"
    assert found["Outer.Point.Point"].kind == "constructor"
    assert found["Outer.Point.sum"].kind == "method"
    assert found["Outer.Marker"].kind == "annotation"
    assert structure.package == "a.b"
    assert not structure.has_errors


@pytest.mark.parametrize(
    ("path", "source", "expected"),
    [
        ("src/main/java/FooTest.java", "class FooTest {}", True),
        ("src/main/java/FooTests.java", "class FooTests {}", True),
        ("src/main/java/FooIT.java", "class FooIT {}", True),
        ("src/test/java/Helper.java", "class Helper {}", True),
        ("src/main/java/Foo.java", "class Foo {}", False),
        ("src/main/java/Foo.java", "@Nested class Foo {}", True),
        ("src/main/java/Foo.java", "class Foo { @ParameterizedTest void t() {} }", True),
    ],
)
def test_test_class_detection(path: str, source: str, expected: bool) -> None:
    structure = extract_java_structure(source, path)
    assert structure.elements[0].is_test is expected


def test_syntax_error_raises_with_lines() -> None:
    source = "class A {\n    void ok() { }\n    void bad( {\n}\n"
    with pytest.raises(JavaStructureError) as info:
        extract_java_structure(source, "A.java")
    assert isinstance(info.value, StructureParseError)
    assert info.value.error_lines
    assert all(1 <= n <= 4 for n in info.value.error_lines)


def test_syntax_error_allowed_reports_flag() -> None:
    source = "class A {\n    void ok() { }\n    int x = ;\n}\n"
    structure = extract_java_structure(source, "A.java", allow_errors=True)
    assert structure.has_errors
    assert 3 in structure.error_lines
    assert "A" in _by_name(structure.elements)


def test_empty_and_line_endings() -> None:
    assert extract_java_structure("", "E.java").elements == ()
    source = "class A {\r\n  void m() {\r\n  }\r\n}\r\n"
    found = _by_name(extract_java_structure(source).elements)
    assert (found["A.m"].start_line, found["A.m"].end_line) == (2, 3)
    cr_only = "class A {\r  void m() {\r  }\r}\r"
    found = _by_name(extract_java_structure(cr_only).elements)
    assert (found["A.m"].start_line, found["A.m"].end_line) == (2, 3)


def test_non_ascii_source_keeps_line_numbers() -> None:
    source = 'class A {\n    String s = "héllo ✓";\n    void m() { }\n}\n'
    found = _by_name(extract_java_structure(source.encode("utf-8")).elements)
    assert found["A.s"].start_line == 2
    assert found["A.m"].start_line == 3


def test_import_is_lazy() -> None:
    import subprocess
    import sys

    code = (
        "import sys, buildsage.code_rag.structure.java as j;assert 'tree_sitter' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)  # noqa: S603
