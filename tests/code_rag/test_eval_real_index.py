"""Tests for the real-index part of the code retrieval evaluation (task 10.4, FR-21).

Everything runs offline with ``FakeEmbedder`` over ``datasets/dev_a``. The ``eval`` test runs the
whole command line and can use a real model when the extra and the model are available.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest
from evaluation.code_rag import run_eval
from evaluation.code_rag.dataset_index import (
    DATASET_ROOT,
    EVAL_REPOSITORY,
    ScopedRetriever,
    build_dataset_indexes,
    build_embedder,
    tree_sha256,
)
from evaluation.code_rag.run_eval import main

from buildsage.common.errors import EmbeddingUnavailableError
from buildsage.contracts.enums import RetrievalStatus
from buildsage.contracts.retrieval import CodeFilters, RetrievalQuery
from buildsage.contracts.testing.fake_embedder import FakeEmbedder

QUERIES = DATASET_ROOT / "retrieval" / "queries.jsonl"
SCENARIO = "unit_test_npe_null_customer"


def _run(tmp_path: Path, *extra: str) -> tuple[int, Path]:
    out = tmp_path / "report.json"
    code = main(["--output", str(out), "--k", "5", *extra])
    return code, out


def _small_queries(tmp_path: Path) -> Path:
    lines = [
        line
        for line in QUERIES.read_text(encoding="utf-8").splitlines()
        if json.loads(line)["scenario_id"] in (None, SCENARIO)
    ]
    path = tmp_path / "queries.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# --- unit tests ------------------------------------------------------------------------------


def test_tree_hash_is_deterministic_and_content_sensitive(tmp_path: Path) -> None:
    app = tmp_path / "app"
    shutil.copytree(DATASET_ROOT / "java_app", app)
    first = tree_sha256(app)
    assert first == tree_sha256(DATASET_ROOT / "java_app")
    assert re.fullmatch(r"[0-9a-f]{64}", first)
    next(app.rglob("*.java")).write_text("class X {}\n", encoding="utf-8")
    assert tree_sha256(app) != first


def test_build_embedder_fake_and_errors() -> None:
    assert isinstance(build_embedder("fake", None), FakeEmbedder)
    with pytest.raises(ValueError, match="unknown embedder"):
        build_embedder("other", None)
    with pytest.raises(ValueError, match="model name"):
        build_embedder("real", "  ")


def test_build_embedder_real_without_the_extra_fails_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(EmbeddingUnavailableError, match="not installed"):
        build_embedder("real", "some/model")


def test_cli_real_without_the_extra_exits_with_a_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    code, out = _run(tmp_path, "--embedder", "real", "--model", "some/model")
    assert code == run_eval.EXIT_BACKEND
    assert "embedding.unavailable" in capsys.readouterr().err
    assert not out.exists()


def test_scoped_retriever_adds_snapshot_scope_to_filters(tmp_path: Path) -> None:
    indexes = build_dataset_indexes(
        [], embedder=FakeEmbedder(), index_dir=tmp_path / "idx", work_dir=tmp_path / "w"
    )
    try:
        factory = indexes.retriever_factory(tau_rel=None, tau_conf=None)
        retriever = factory(None)
        assert isinstance(retriever, ScopedRetriever)
        query = RetrievalQuery(
            text="createOrder customer",
            top_k=3,
            filters=CodeFilters(is_test=False),
            purpose="test",
        )
        response = retriever.retrieve(query)
        assert response.status is RetrievalStatus.SUCCESS
        assert len(response.results) == 3
        assert indexes.tree_hashes[None] == tree_sha256(DATASET_ROOT / "java_app")
        assert indexes.snapshots[None] == indexes.tree_hashes[None][:40]
        assert EVAL_REPOSITORY
    finally:
        indexes.index.close()


def test_unknown_scenario_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown scenario"):
        build_dataset_indexes(
            ["nope"], embedder=FakeEmbedder(), index_dir=tmp_path / "i", work_dir=tmp_path / "w"
        )


# --- end to end with FakeEmbedder ------------------------------------------------------------


def test_cli_end_to_end_records_configuration_and_hashes(tmp_path: Path) -> None:
    queries = _small_queries(tmp_path)
    code, out = _run(
        tmp_path,
        "--queries", str(queries),
        "--tau-rel", "0.1",
        "--tau-conf", "0.3",
        "--max-chunk-lines", "40",
    )  # fmt: skip
    assert code == 0
    data: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
    config = data["config"]
    assert config["embedding_model"] == "fake-embedder-v1"
    assert config["dimension"] == 32
    assert (config["k"], config["tau_rel"], config["tau_conf"]) == (5, 0.1, 0.3)
    assert config["chunking"]["max_chunk_lines"] == 40
    assert config["index_version"] == "cidx-1"
    meta = data["run_metadata"]
    assert meta["dataset"]["queries_sha256"] == hashlib.sha256(queries.read_bytes()).hexdigest()
    assert set(meta["dataset"]["source_trees"]) == {"base", SCENARIO}
    assert re.fullmatch(r"[0-9a-f]{64}", meta["dataset"]["source_tree_sha256"])
    assert meta["started_at"] <= meta["finished_at"]
    commit = meta["git_commit"]
    assert commit is None or re.fullmatch(r"[0-9a-f]{40,64}", commit)
    assert data["counts"]["errors"] == 0
    assert data["counts"]["scored"] == data["counts"]["queries"] > 0
    assert data["per_query"][0]["retrieved"]
    assert "token" not in out.read_text(encoding="utf-8").lower()


def test_cli_default_threshold_run_and_sweep(tmp_path: Path) -> None:
    queries = _small_queries(tmp_path)
    code, out = _run(tmp_path, "--queries", str(queries), "--tau-rel", "none", "0.2", "0.9")
    assert code == 0
    summary = json.loads(out.read_text(encoding="utf-8"))
    assert [e["tau_rel"] for e in summary["sweep"]] == [None, 0.2, 0.9]
    assert "tau_rel" not in summary["config"]
    files = {e["report_file"] for e in summary["sweep"]}
    assert files == {"report-taunone.json", "report-tau0.2.json", "report-tau0.9.json"}
    returned = []
    for name in sorted(files):
        report = json.loads((tmp_path / name).read_text(encoding="utf-8"))
        returned.append(sum(q["n_returned"] for q in report["per_query"]))
    assert min(returned) < max(returned)  # a higher threshold returns fewer chunks


def test_default_output_path_has_timestamp_and_model() -> None:
    from datetime import UTC, datetime

    path = run_eval.default_output_path("BAAI/bge small", datetime(2025, 1, 2, 3, 4, 5, tzinfo=UTC))
    assert path == Path("evaluation/results/code_rag/20250102T030405Z-BAAI_bge_small.json")


@pytest.mark.eval
def test_full_dev_a_run_with_default_embedder(tmp_path: Path) -> None:
    """All 67 queries over the base app and 16 variants. Uses the real model when available."""
    extra: list[str] = []
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        pass
    else:
        extra = ["--embedder", "real", "--model", "BAAI/bge-small-en-v1.5"]
    code, out = _run(tmp_path, "--tau-rel", "none", *extra)
    if code == run_eval.EXIT_BACKEND and extra:
        pytest.skip("embedding model not available offline")
    assert code == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["counts"]["queries"] == 67
    assert data["counts"]["errors"] == 0
