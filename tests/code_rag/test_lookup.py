"""Task 10.2: exact symbol and path lookup of the code retriever (FR-12.1, FR-12.8).

Offline: ``FakeEmbedder``, a tmp ChromaDB store. The fixture test extracts every stack frame from
the ``datasets/dev_a`` logs with the Log Analysis parser, indexes the source variant of the
scenario (``java_app`` plus ``patch.diff``) and checks each frame.
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest

from buildsage.agents.log_analysis.prepare import extract_facts
from buildsage.code_rag.index import CodeIndex
from buildsage.code_rag.indexer import CodeIndexer
from buildsage.code_rag.retriever import CodeRetriever, normalize_method_name, parse_class_name
from buildsage.code_rag.sources import LocalDirectorySource
from buildsage.contracts.enums import RetrievalStatus, SourceType
from buildsage.contracts.evidence import CodeRef
from buildsage.contracts.pipeline import RepositoryRef, StackFrame
from buildsage.contracts.protocols import CodeLookup, CodeLookupQuery
from buildsage.contracts.retrieval import RetrievalResponse
from buildsage.contracts.testing.fake_embedder import FakeEmbedder
from buildsage.pipeline.logs.processor import LogProcessor

DATASET = Path(__file__).resolve().parents[2] / "datasets" / "dev_a"
APP = DATASET / "java_app"
REPO = "acme/orders"
SHA = "a" * 40
SHA2 = "b" * 40
SERVICE = "src/main/java/com/example/orders/service/OrderService.java"

NESTED_JAVA = """package com.acme.orders;

public class Outer {

    private int count;

    public int total() {
        return count;
    }

    public static class Inner {

        public String label() {
            return "inner";
        }
    }
}
"""
OTHER_PACKAGE_JAVA = NESTED_JAVA.replace("com.acme.orders", "com.acme.billing")


def revalidate(response: RetrievalResponse) -> None:
    assert RetrievalResponse.model_validate(response.model_dump(mode="json")) == response


def build(tmp_path: Path, source: Path, name: str = "store") -> CodeIndex:
    index = CodeIndex(tmp_path / name)
    indexer = CodeIndexer(index, FakeEmbedder())
    for sha in (SHA, SHA2):
        indexer.ensure_index(LocalDirectorySource(RepositoryRef.parse(REPO), sha, source))
    return index


def ask(
    retriever: CodeRetriever,
    *,
    class_name: str | None = None,
    method_name: str | None = None,
    path: str | None = None,
    line: int | None = None,
    sha: str = SHA,
    top_k: int = 10,
) -> RetrievalResponse:
    query = CodeLookupQuery(
        repository=RepositoryRef.parse(REPO),
        commit_sha=sha,
        class_name=class_name,
        method_name=method_name,
        path=path,
        top_k=top_k,
    )
    response = retriever.lookup(query, line=line)
    revalidate(response)
    return response


def spans(response: RetrievalResponse) -> list[tuple[str, int, int]]:
    out = []
    for r in response.results:
        assert isinstance(r.evidence_ref, CodeRef)
        out.append((r.evidence_ref.path, r.evidence_ref.start_line, r.evidence_ref.end_line))
    return out


@pytest.fixture
def app(tmp_path: Path) -> Iterator[CodeRetriever]:
    index = build(tmp_path, APP)
    yield CodeRetriever(index, FakeEmbedder())
    index.close()


@pytest.fixture
def nested(tmp_path: Path) -> Iterator[CodeRetriever]:
    root = tmp_path / "src"
    for package, text in (("orders", NESTED_JAVA), ("billing", OTHER_PACKAGE_JAVA)):
        target = root / "src/main/java/com/acme" / package / "Outer.java"
        target.parent.mkdir(parents=True)
        target.write_text(text)
    index = build(tmp_path, root)
    yield CodeRetriever(index, FakeEmbedder())
    index.close()


# ------------------------------------------------------------------------------ parsing helpers
@pytest.mark.parametrize(
    ("raw", "package", "qualified"),
    [
        ("OrderService", None, "OrderService"),
        ("Outer.Inner", None, "Outer.Inner"),
        ("com.acme.Outer$Inner", "com/acme", "Outer.Inner"),
        ("com.acme.Outer$1", "com/acme", "Outer"),
        ("com.acme.Outer$$EnhancerBySpring$$abc", "com/acme", "Outer"),
    ],
)
def test_parse_class_name(raw: str, package: str | None, qualified: str) -> None:
    parsed = parse_class_name(raw)
    assert parsed is not None
    assert (parsed.package_dir, parsed.qualified) == (package, qualified)


@pytest.mark.parametrize("raw", ["com.acme", "Bad Name", "a-b.C-d"])
def test_parse_class_name_rejects_unusable(raw: str) -> None:
    assert parse_class_name(raw) is None


def test_normalize_method_name() -> None:
    cls = parse_class_name("com.acme.Outer")
    assert normalize_method_name("lambda$run$0", cls) == "run"
    assert normalize_method_name("<init>", cls) == "Outer"
    assert normalize_method_name("<clinit>", cls) is None
    assert normalize_method_name("access$000", cls) is None
    assert normalize_method_name("run(Foo.java:3)", cls) == "run"


# ------------------------------------------------------------------------------ unit tests
def test_retriever_implements_the_code_lookup_protocol(app: CodeRetriever) -> None:
    assert isinstance(app, CodeLookup)


def test_lookup_by_class_and_method(app: CodeRetriever) -> None:
    response = ask(app, class_name="OrderService", method_name="createOrder")
    assert response.status is RetrievalStatus.SUCCESS
    assert [r.relevance for r in response.results] == [1.0]
    (result,) = response.results
    assert result.source_type is SourceType.CODE
    assert result.metadata.kind == "code"
    assert result.metadata.method_name == "createOrder"
    assert result.evidence_ref.path == SERVICE  # type: ignore[union-attr]


def test_lookup_by_path_returns_all_chunks_in_order(app: CodeRetriever) -> None:
    response = ask(app, path=SERVICE)
    assert response.status is RetrievalStatus.SUCCESS
    found = spans(response)
    assert found == sorted(found, key=lambda s: (s[0], s[1]))
    assert {p for p, _, _ in found} == {SERVICE}
    assert [r.rank for r in response.results] == list(range(1, len(found) + 1))
    assert all(r.relevance == 1.0 for r in response.results)


def test_package_qualified_class_and_method(app: CodeRetriever) -> None:
    response = ask(
        app, class_name="com.example.orders.service.OrderService", method_name="cancelOrder"
    )
    assert [s[0] for s in spans(response)] == [SERVICE]


def test_wrong_package_is_not_found(app: CodeRetriever) -> None:
    response = ask(app, class_name="org.other.service.OrderService", method_name="createOrder")
    assert response.status is RetrievalStatus.NO_RELEVANT_RESULTS
    assert response.results == ()


def test_constructor_and_lambda_names_map_to_members(app: CodeRetriever) -> None:
    ctor = ask(app, class_name="com.example.orders.service.OrderService", method_name="<init>")
    assert ctor.status is RetrievalStatus.SUCCESS
    lam = ask(
        app,
        class_name="com.example.orders.service.OrderServiceTest",
        method_name="lambda$createOrder_UnknownCustomer_ShouldThrow$0",
    )
    assert lam.status is RetrievalStatus.SUCCESS
    assert lam.results[0].metadata.method_name == "createOrder_UnknownCustomer_ShouldThrow"  # type: ignore[union-attr]


def test_line_in_a_method_prefers_the_method_over_the_class(app: CodeRetriever) -> None:
    response = ask(app, path=SERVICE, line=25)
    assert response.status is RetrievalStatus.SUCCESS
    top = response.results[0]
    assert top.metadata.method_name == "createOrder"  # type: ignore[union-attr]
    found = spans(response)
    widths = [e - s for _, s, e in found]
    assert widths == sorted(widths)
    assert all(s <= 25 <= e for _, s, e in found)


def test_line_outside_every_chunk_is_not_found(app: CodeRetriever) -> None:
    response = ask(app, path=SERVICE, line=9999)
    assert response.status is RetrievalStatus.NO_RELEVANT_RESULTS
    assert response.results == ()


def test_invalid_line_is_an_error(app: CodeRetriever) -> None:
    response = ask(app, path=SERVICE, line=0)
    assert response.status is RetrievalStatus.ERROR
    assert response.error is not None
    assert response.error.code == "retrieval.invalid_line"


def test_unknown_symbol_and_path_are_not_found(app: CodeRetriever) -> None:
    for kwargs in (
        {"class_name": "NoSuchClass"},
        {"class_name": "OrderService", "method_name": "noSuchMethod"},
        {"path": "src/main/java/Nope.java"},
        {"class_name": "com.acme"},  # package only: no class remains
    ):
        response = ask(app, **kwargs)  # type: ignore[arg-type]
        assert response.status is RetrievalStatus.NO_RELEVANT_RESULTS
        assert response.results == ()
        assert response.error is None
        assert response.embedding_model is not None


def test_all_given_keys_must_match(app: CodeRetriever) -> None:
    response = ask(
        app, class_name="OrderService", path="src/main/java/com/example/orders/model/Order.java"
    )
    assert response.status is RetrievalStatus.NO_RELEVANT_RESULTS


def test_top_k_and_determinism(app: CodeRetriever) -> None:
    full = ask(app, path=SERVICE)
    assert len(full.results) > 2
    small = ask(app, path=SERVICE, top_k=2)
    assert [r.result_id for r in small.results] == [r.result_id for r in full.results[:2]]
    assert ask(app, path=SERVICE) == full


def test_lookup_is_scoped_to_the_snapshot(app: CodeRetriever) -> None:
    response = ask(app, path=SERVICE, sha=SHA2)
    assert response.results
    assert {r.evidence_ref.commit_sha for r in response.results} == {SHA2}  # type: ignore[union-attr]
    other = CodeLookupQuery(
        repository=RepositoryRef.parse("acme/other"), commit_sha=SHA, path=SERVICE
    )
    missing = app.lookup(other)
    assert missing.status is RetrievalStatus.ERROR
    assert missing.error is not None
    assert missing.error.code == "index.missing"


def test_missing_and_corrupt_index_are_errors(tmp_path: Path) -> None:
    index = CodeIndex(tmp_path / "empty")
    try:
        response = ask(CodeRetriever(index, FakeEmbedder()), path=SERVICE)
    finally:
        index.close()
    assert response.status is RetrievalStatus.ERROR
    assert response.error is not None
    assert response.error.code == "index.missing"

    built = build(tmp_path, APP, "corrupt")
    try:
        built._meta_path(REPO, SHA).write_text("{not json")
        corrupt = ask(CodeRetriever(built, FakeEmbedder()), path=SERVICE)
    finally:
        built.close()
    assert corrupt.status is RetrievalStatus.ERROR
    assert corrupt.error is not None
    assert corrupt.error.code == "index.corrupted"


# ------------------------------------------------------------------------------ nested classes
def test_nested_class_by_qualified_name(nested: CodeRetriever) -> None:
    response = ask(nested, class_name="Outer.Inner", method_name="label")
    paths = sorted(p for p, _, _ in spans(response))
    assert paths == [
        "src/main/java/com/acme/billing/Outer.java",
        "src/main/java/com/acme/orders/Outer.java",
    ]


def test_nested_class_by_binary_name_uses_the_package(nested: CodeRetriever) -> None:
    response = ask(nested, class_name="com.acme.orders.Outer$Inner", method_name="label")
    assert [p for p, _, _ in spans(response)] == ["src/main/java/com/acme/orders/Outer.java"]


def test_nested_class_by_simple_name(nested: CodeRetriever) -> None:
    response = ask(nested, class_name="Inner", method_name="label")
    assert response.status is RetrievalStatus.SUCCESS
    assert len(response.results) == 2
    assert all(r.metadata.class_name == "Outer.Inner" for r in response.results)  # type: ignore[union-attr]
    scoped = ask(nested, class_name="com.acme.billing.Inner", method_name="label")
    assert [p for p, _, _ in spans(scoped)] == ["src/main/java/com/acme/billing/Outer.java"]


def test_anonymous_class_frame_means_the_outer_class(nested: CodeRetriever) -> None:
    response = ask(nested, class_name="com.acme.orders.Outer$1", method_name="total")
    assert [p for p, _, _ in spans(response)] == ["src/main/java/com/acme/orders/Outer.java"]


# ------------------------------------------------------------------------------ dev_a fixtures
def _scenario_ids() -> list[str]:
    return sorted(p.parent.name for p in (DATASET / "scenarios").glob("*/scenario.json"))


def _frames(scenario_id: str) -> list[StackFrame]:
    """Every stack frame of every log of a scenario, from the Log Analysis fact extractor."""
    frames: list[StackFrame] = []
    for log in sorted((DATASET / "github" / scenario_id / "logs").glob("*.txt")):
        processed = LogProcessor().process(log.read_bytes(), run_id=1, job_id=int(log.stem))
        frames.extend(extract_facts(processed.processed.segments).stack_frames)
    return frames


def _source_variant(scenario_id: str, target: Path) -> Path:
    """Copy ``java_app`` and apply the scenario patch (an empty patch changes nothing)."""
    shutil.copytree(APP, target)
    patch = DATASET / "scenarios" / scenario_id / "patch.diff"
    if patch.read_text().strip():
        subprocess.run(  # noqa: S603
            ["patch", "-p1", "-s", "-d", str(target), "-i", str(patch)],  # noqa: S607
            check=True,
            capture_output=True,
        )
    return target


def _is_project_frame(frame: StackFrame) -> bool:
    return bool(frame.symbol and frame.symbol.startswith("com.example.orders."))


@pytest.mark.skipif(shutil.which("patch") is None, reason="needs the patch tool")
@pytest.mark.parametrize("scenario_id", _scenario_ids())
def test_every_fixture_stack_frame_resolves_or_is_reported_not_found(
    scenario_id: str, tmp_path: Path
) -> None:
    frames = _frames(scenario_id)
    if not frames:
        pytest.skip("no stack frames in the logs of this scenario")
    index = build(tmp_path, _source_variant(scenario_id, tmp_path / "variant"))
    retriever = CodeRetriever(index, FakeEmbedder())
    try:
        for frame in frames:
            assert frame.line is not None
            if frame.symbol:
                owner, _, method = frame.symbol.rpartition(".")
                response = ask(retriever, class_name=owner, method_name=method, line=frame.line)
            else:
                assert frame.file is not None
                response = ask(retriever, path=frame.file, line=frame.line)
            label = f"{scenario_id}: {frame}"
            if _is_project_frame(frame) or frame.symbol is None:
                assert response.status is RetrievalStatus.SUCCESS, label
                for start, end in ((s, e) for _, s, e in spans(response)):
                    assert start <= frame.line <= end, label
                assert frame.file is not None
                assert all(p.endswith(frame.file) for p, _, _ in spans(response)), label
                assert all(r.relevance == 1.0 for r in response.results), label
            else:  # a JDK or library frame is not in the repository
                assert response.status is RetrievalStatus.NO_RELEVANT_RESULTS, label
                assert response.results == (), label
    finally:
        index.close()


def test_the_fixtures_contain_resolvable_and_library_frames() -> None:
    frames = [f for s in _scenario_ids() for f in _frames(s)]
    assert any(_is_project_frame(f) for f in frames)
    assert any(f.symbol and not _is_project_frame(f) for f in frames)
    assert any(f.symbol is None for f in frames)  # compiler locations
