"""Task 12.9: the ``buildsage-ingest-knowledge`` command, run against a temporary store."""

from __future__ import annotations

import io
import json
import tomllib
from collections.abc import Sequence
from pathlib import Path

import pytest

from buildsage.common.errors import EmbeddingUnavailableError
from buildsage.common.settings import Settings, load_settings
from buildsage.contracts.protocols import Embedder
from buildsage.contracts.testing.fake_embedder import FakeEmbedder
from buildsage.knowledge_rag.cli import build_parser, main
from buildsage.knowledge_rag.index import KnowledgeIndex
from tests.knowledge_rag.conftest import KNOWLEDGE_BASE, ROOT


def run(
    args: Sequence[str], settings: Settings, embedder: Embedder | None = None
) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(
        list(args),
        settings=settings,
        embedder_factory=lambda s: embedder or FakeEmbedder(dimension=32),
        stdout=out,
        stderr=err,
    )
    return code, out.getvalue(), err.getvalue()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return load_settings(
        env_file=None,
        knowledge_index_dir=tmp_path / "knowledge",
        code_index_dir=tmp_path / "code",
    )


def test_it_runs_offline_on_the_knowledge_base_and_prints_the_report(settings: Settings) -> None:
    code, out, err = run(["--source", str(KNOWLEDGE_BASE)], settings)
    assert code == 0, err
    assert "documents found: 57" in out
    assert "accepted: 47" in out
    assert "rejected: 10" in out
    assert "rejected invalid/bad_json.md: invalid_front_matter_json" in out
    assert "warning KB-CB-006: missing recommended section: Causes" in out
    assert err == ""
    index = KnowledgeIndex(settings.knowledge_index_dir)
    assert index.info().state == "complete"
    index.close()


def test_running_it_twice_is_idempotent(settings: Settings) -> None:
    run(["--source", str(KNOWLEDGE_BASE)], settings)
    index = KnowledgeIndex(settings.knowledge_index_dir)
    first = [(c.chunk_id, c.text) for c in index.stored_chunks()]
    index.close()
    code, out, _ = run(["--source", str(KNOWLEDGE_BASE)], settings)
    assert code == 0
    assert "stale chunks removed: 0" in out
    index = KnowledgeIndex(settings.knowledge_index_dir)
    assert [(c.chunk_id, c.text) for c in index.stored_chunks()] == first
    index.close()


def test_json_output_is_the_ingestion_report(settings: Settings) -> None:
    code, out, _ = run(["--source", str(KNOWLEDGE_BASE), "--json"], settings)
    data = json.loads(out)
    assert code == 0
    assert data["embedding_model"] == "fake-embedder-v1"
    assert len(data["accepted"]) == 47
    assert {r["code"] for r in data["rejected"]} >= {"duplicate_doc_id", "empty_body"}


def test_a_store_option_overrides_the_configured_directory(
    settings: Settings, tmp_path: Path
) -> None:
    other = tmp_path / "elsewhere"
    code, _, _ = run(["--source", str(KNOWLEDGE_BASE), "--store", str(other)], settings)
    assert code == 0
    assert (other / "index_meta.json").is_file()
    assert not settings.knowledge_index_dir.exists()


def test_prune_and_reset(settings: Settings, tmp_path: Path) -> None:
    source = tmp_path / "kb"
    (source / "guides").mkdir(parents=True)
    for name in ("a", "b"):
        (source / "guides" / f"{name}.md").write_text(
            f'---\n{{"doc_id": "KB-UT-90{1 if name == "a" else 2}", "title": "T", '
            '"doc_type": "guide", "categories": ["unit_test"], "version": 1}\n'
            f"---\n## A\n\ntext {name}\n",
            encoding="utf-8",
        )
    assert run(["--source", str(source)], settings)[0] == 0
    (source / "guides" / "b.md").unlink()
    run(["--source", str(source)], settings)
    index = KnowledgeIndex(settings.knowledge_index_dir)
    assert index.doc_ids() == ["KB-UT-901", "KB-UT-902"]
    index.close()
    code, out, _ = run(["--source", str(source), "--prune"], settings)
    assert code == 0
    assert "stale chunks removed: 1" in out
    index = KnowledgeIndex(settings.knowledge_index_dir)
    assert index.doc_ids() == ["KB-UT-901"]
    index.close()
    # A different embedding model needs --reset.
    other = FakeEmbedder(dimension=32, model_name="other-model")
    assert run(["--source", str(source)], settings, other)[0] == 3
    assert run(["--source", str(source), "--reset"], settings, other)[0] == 0


def test_a_missing_source_is_a_configuration_error(settings: Settings, tmp_path: Path) -> None:
    code, out, err = run(["--source", str(tmp_path / "nope")], settings)
    assert code == 2
    assert out == ""
    assert "configuration error" in err


def test_an_embedding_failure_exits_with_3_and_creates_no_index(settings: Settings) -> None:
    class Down(FakeEmbedder):
        def embed_batch(
            self, texts: Sequence[str], *, batch_size: int | None = None
        ) -> list[list[float]]:
            raise EmbeddingUnavailableError("model not available")

    code, out, err = run(["--source", str(KNOWLEDGE_BASE)], settings, Down())
    assert code == 3
    assert out == ""
    assert "ingestion failed" in err
    assert not (settings.knowledge_index_dir / "index_meta.json").exists()


def test_the_console_script_is_declared() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert project["project"]["scripts"]["buildsage-ingest-knowledge"] == (
        "buildsage.knowledge_rag.cli:main"
    )
    assert build_parser().prog == "buildsage-ingest-knowledge"
