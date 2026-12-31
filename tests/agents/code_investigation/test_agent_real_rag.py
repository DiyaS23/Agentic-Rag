"""Behaviour tests for the Code Investigation Agent with the real Code-Aware RAG (task 15.4).

The agent runs end to end over a real ``CodeIndexer``, ``CodeIndex`` (ChromaDB in ``tmp_path``) and
``CodeRetriever``, for five reference scenarios of task 5.2, one per supported category. The
index is built from the patched scenario source. The LLM is faked. ``FakeEmbedder`` is used in CI.
The ``slow`` tests use the real model ``BAAI/bge-small-en-v1.5`` and skip when the extra or the
cached model is absent. No Knowledge RAG code is involved.

Orchestration order checked here (task 23.7): ``run_with_evidence().evidence`` must be registered
BEFORE ``CodeInvestigationOutput.location_problems`` runs.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from buildsage.code_rag.embedding import build_code_embedder
from buildsage.code_rag.index import CodeIndex
from buildsage.code_rag.indexer import CodeIndexer
from buildsage.code_rag.retriever import CodeRetriever
from buildsage.common.errors import EmbeddingUnavailableError
from buildsage.common.settings import Settings
from buildsage.contracts.agents import CodeInvestigationOutput
from buildsage.contracts.enums import AgentStatus, EpistemicStatus, RetrievalStatus
from buildsage.contracts.evidence import CodeRef, EvidenceItem
from buildsage.contracts.protocols import Embedder, IndexBuildResult
from buildsage.contracts.testing.fake_embedder import FakeEmbedder
from buildsage.contracts.testing.fake_llm import FakeLLMClient, FakeLLMMode
from tests.agents.code_investigation.test_agent_stub import (
    CONFIG_URL,
    DOCKER_TAG,
    MISSING_DEP,
    MISSING_SEMICOLON,
    Case,
    _agent,
    _case,
    _hits,
    _log_ids,
    _npe_draft,
)
from tests.agents.code_investigation.test_retrieval import NPE, ORDER_SERVICE, REPO, SHA

SCENARIOS = [
    (MISSING_SEMICOLON, "compilation_build"),
    (NPE, "unit_test"),
    (MISSING_DEP, "missing_dependency"),
    (DOCKER_TAG, "docker_build"),
    (CONFIG_URL, "config_env"),
]
REAL_MODEL = "BAAI/bge-small-en-v1.5"


# ------------------------------------------------------------------------------------- helpers
@dataclass
class Stack:
    """The real Code RAG over one scenario snapshot."""

    case: Case
    index: CodeIndex
    indexer: CodeIndexer
    retriever: CodeRetriever

    def chunk_spans(self) -> set[tuple[str, int, int]]:
        return {
            (h.metadata.path, h.metadata.start_line, h.metadata.end_line)
            for h in self.index.stored_chunks(REPO.full_name, SHA)
        }

    def agent(self, llm: FakeLLMClient | None = None) -> Any:
        return _agent(
            self.case,
            llm or FakeLLMClient(FakeLLMMode.UNAVAILABLE),
            self.retriever,
            indexer=self.indexer,
            lookup=self.retriever,
        )


def _stack(tmp_path: Path, name: str, embedder: Embedder) -> Stack:
    case = _case(tmp_path, name)
    index = CodeIndex(tmp_path / "index")
    indexer = CodeIndexer(index, embedder)
    return Stack(case, index, indexer, CodeRetriever(index, embedder))


@pytest.fixture
def opened() -> Iterator[list[Stack]]:
    stacks: list[Stack] = []
    yield stacks
    for stack in stacks:
        stack.index.close()


def _open(opened: list[Stack], tmp_path: Path, name: str, embedder: Embedder) -> Stack:
    stack = _stack(tmp_path, name, embedder)
    opened.append(stack)
    return stack


def _register(evidence: Sequence[EvidenceItem]) -> dict[str, EvidenceItem]:
    """Simulates the orchestrator registering the agent's evidence."""
    return {e.evidence_id: e for e in evidence}


def _paths(out: Any) -> set[str]:
    return {loc.path for loc in out.payload.relevant_locations}


def _assert_real_evidence(stack: Stack, out: Any, evidence: Sequence[EvidenceItem]) -> None:
    """Evidence is propagated, anchored in real chunks of this snapshot, and registerable."""
    assert out.payload is not None
    registry = _register(evidence)
    assert len(registry) == len(evidence)
    spans = stack.chunk_spans()
    for item in evidence:
        ref = item.reference
        assert isinstance(ref, CodeRef)
        assert (ref.repository, ref.commit_sha) == (REPO.full_name, SHA)
        assert (ref.path, ref.start_line, ref.end_line) in spans
    cited = {loc.evidence_id for loc in out.payload.relevant_locations}
    for finding in (*out.payload.findings, *out.payload.relationships):
        cited |= {c.evidence_id for c in finding.citations}
    cited -= _log_ids(stack.case.agent_input)
    assert cited <= registry.keys()
    # Orchestration order: unregistered evidence makes every location unknown.
    unregistered = out.payload.location_problems({})
    assert len(unregistered) == len(out.payload.relevant_locations) > 0
    assert all("unknown evidence" in problem for problem in unregistered)
    assert out.payload.location_problems(registry) == ()


def _check_scenario(stack: Stack, name: str, category: str) -> None:
    case = stack.case
    classification = case.agent_input.payload.classification
    assert classification.category is not None
    assert classification.category.value == category
    result = stack.agent().run_with_evidence(case.agent_input)
    out = result.output
    assert out.status is AgentStatus.DEGRADED  # the LLM is unavailable: deterministic output
    assert out.payload is not None
    assert out.payload.retrieval_status in {
        RetrievalStatus.SUCCESS,
        RetrievalStatus.LOW_CONFIDENCE,
    }
    assert _hits(out, case.expected), (
        name,
        sorted(f"{p.path}:{p.start_line}-{p.end_line}" for p in out.payload.relevant_locations),
    )
    _assert_real_evidence(stack, out, result.evidence)


# ----------------------------------------------------------------- scenarios, FakeEmbedder (CI)
@pytest.mark.parametrize(("name", "category"), SCENARIOS)
def test_expected_locations_are_found_with_the_real_index(
    tmp_path: Path, opened: list[Stack], name: str, category: str
) -> None:
    _check_scenario(_open(opened, tmp_path, name, FakeEmbedder()), name, category)


def test_npe_scripted_llm_cites_real_chunks(tmp_path: Path, opened: list[Stack]) -> None:
    stack = _open(opened, tmp_path, NPE, FakeEmbedder())
    first = stack.agent().run_with_evidence(stack.case.agent_input)
    log_id = sorted(_log_ids(stack.case.agent_input))[0]
    llm = FakeLLMClient(response=_npe_draft(first.evidence, log_id))
    result = stack.agent(llm).run_with_evidence(stack.case.agent_input)
    out = result.output
    assert out.status is AgentStatus.OK
    assert out.payload is not None
    assert any(h.startswith(ORDER_SERVICE) for h in _hits(out, stack.case.expected))
    llm_findings = [f for f in out.payload.findings if f.produced_by == "code_investigation.llm"]
    assert llm_findings
    registry = _register(result.evidence)
    for finding in llm_findings:
        code_ids = [c.evidence_id for c in finding.citations if c.evidence_id in registry]
        assert code_ids
    _assert_real_evidence(stack, out, result.evidence)
    edges = [r for r in out.payload.relationships if r.kind == "test_to_subject"]
    assert [(e.from_symbol, e.to_symbol) for e in edges] == [("OrderServiceTest", "OrderService")]


def test_deterministic_findings_are_valid_and_identical_across_runs(
    tmp_path: Path, opened: list[Stack]
) -> None:
    stack = _open(opened, tmp_path, NPE, FakeEmbedder())
    first = stack.agent().run_with_evidence(stack.case.agent_input)
    second = stack.agent().run_with_evidence(stack.case.agent_input)
    assert first.output.payload is not None
    assert first.output.payload.findings
    assert first.output.model_dump(mode="json") == second.output.model_dump(mode="json")
    assert first.evidence == second.evidence
    observed = [
        f
        for f in first.output.payload.findings
        if f.status is EpistemicStatus.CONFIRMED_OBSERVATION
    ]
    assert observed
    registry = _register(first.evidence)
    for finding in observed:
        for citation in finding.citations:
            if citation.evidence_id in registry:
                assert citation.observed_excerpt is not None
                assert " ".join(citation.observed_excerpt.split()) in " ".join(
                    registry[citation.evidence_id].content.split()
                )
    again = CodeInvestigationOutput.model_validate(first.output.payload.model_dump(mode="json"))
    assert again == first.output.payload


def test_a_missing_source_file_is_a_mismatch_with_the_real_index(
    tmp_path: Path, opened: list[Stack]
) -> None:
    stack = _open(opened, tmp_path, NPE, FakeEmbedder())
    (stack.case.app / ORDER_SERVICE).unlink()  # the index is built without the logged file
    stack.indexer.ensure_index(stack.case.source_for(REPO, SHA))
    result = stack.agent().run_with_evidence(stack.case.agent_input)
    assert result.output.payload is not None
    assert ORDER_SERVICE not in _paths(result.output)
    assert any(m.path == ORDER_SERVICE for m in result.output.payload.mismatches)
    assert all(e.reference.path != ORDER_SERVICE for e in result.evidence)  # type: ignore[union-attr]
    assert result.output.payload.location_problems(_register(result.evidence)) == ()


# ------------------------------------------------------------------ failures degrade safely
class _NoopIndexer:
    """An indexer that builds nothing, so the retriever meets the index as it is."""

    def ensure_index(self, source: Any) -> IndexBuildResult:
        return IndexBuildResult(
            repository=source.repository,
            commit_sha=source.commit_sha,
            index_version="v",
            embedding_model="m",
            chunk_count=0,
            built=False,
        )


class _FailingEmbedder:
    """Fails like an unavailable model."""

    model_name = "failing-embedder"
    dimension = 32

    def embed_batch(self, texts: Sequence[str], *, batch_size: int | None = None) -> list[Any]:
        raise EmbeddingUnavailableError("model unavailable")


def _assert_safe_failure(result: Any, code_prefix: str | None = None) -> None:
    out = result.output
    assert out.status is AgentStatus.FAILED
    assert out.payload is None  # no invented locations
    assert out.error is not None
    if code_prefix is not None:
        assert out.error.code.startswith(code_prefix), out.error.code
    assert result.evidence == ()


def test_missing_index_fails_safely(tmp_path: Path, opened: list[Stack]) -> None:
    stack = _open(opened, tmp_path, NPE, FakeEmbedder())
    agent = _agent(
        stack.case,
        FakeLLMClient(),
        stack.retriever,
        indexer=_NoopIndexer(),
        lookup=stack.retriever,
    )
    _assert_safe_failure(agent.run_with_evidence(stack.case.agent_input), "index")


def test_incomplete_index_fails_safely_and_is_repaired_by_the_real_indexer(
    tmp_path: Path, opened: list[Stack]
) -> None:
    stack = _open(opened, tmp_path, NPE, FakeEmbedder())
    broken = CodeIndexer(stack.index, _FailingEmbedder())
    with pytest.raises(EmbeddingUnavailableError):
        broken.ensure_index(stack.case.source_for(REPO, SHA))  # leaves state "building"
    with_noop = _agent(
        stack.case,
        FakeLLMClient(),
        stack.retriever,
        indexer=_NoopIndexer(),
        lookup=stack.retriever,
    )
    _assert_safe_failure(with_noop.run_with_evidence(stack.case.agent_input), "index")
    # The real indexer rebuilds the incomplete snapshot (Q-14), then the agent succeeds.
    result = stack.agent().run_with_evidence(stack.case.agent_input)
    assert result.output.status is AgentStatus.DEGRADED
    assert _hits(result.output, stack.case.expected)


def test_failing_embedder_at_indexing_time_fails_safely(
    tmp_path: Path, opened: list[Stack]
) -> None:
    case = _case(tmp_path, NPE)
    index = CodeIndex(tmp_path / "index")
    stack = Stack(
        case, index, CodeIndexer(index, _FailingEmbedder()), CodeRetriever(index, FakeEmbedder())
    )
    opened.append(stack)
    _assert_safe_failure(stack.agent().run_with_evidence(case.agent_input), "embedding")


def test_failing_query_embedder_keeps_the_exact_lookups(
    tmp_path: Path, opened: list[Stack]
) -> None:
    stack = _open(opened, tmp_path, NPE, FakeEmbedder())
    stack.indexer.ensure_index(stack.case.source_for(REPO, SHA))
    stack.retriever = CodeRetriever(stack.index, _FailingEmbedder())
    result = stack.agent().run_with_evidence(stack.case.agent_input)
    out = result.output
    assert out.status is AgentStatus.DEGRADED
    assert out.payload is not None
    assert any("retrieval call(s) failed" in note for note in out.limitations)
    assert _hits(out, stack.case.expected)  # stack-frame lookups still locate the code
    real = stack.chunk_spans()
    for item in result.evidence:
        ref = item.reference
        assert isinstance(ref, CodeRef)
        assert (ref.path, ref.start_line, ref.end_line) in real
    assert out.payload.location_problems(_register(result.evidence)) == ()


def test_wrong_commit_sha_fails_safely(tmp_path: Path, opened: list[Stack]) -> None:
    stack = _open(opened, tmp_path, NPE, FakeEmbedder())
    stack.indexer.ensure_index(stack.case.source_for(REPO, SHA))
    payload = stack.case.agent_input.payload.model_copy(update={"commit_sha": "0" * 14})
    agent_input = stack.case.agent_input.model_copy(update={"payload": payload})
    agent = _agent(
        stack.case,
        FakeLLMClient(),
        stack.retriever,
        indexer=_NoopIndexer(),
        lookup=stack.retriever,
    )
    _assert_safe_failure(agent.run_with_evidence(agent_input))


# --------------------------------------------------------------------- slow: the real model
def _real_embedder() -> Embedder:
    if importlib.util.find_spec("sentence_transformers") is None:
        pytest.skip("sentence-transformers is not installed")
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:  # pragma: no cover
        pytest.skip("huggingface_hub is not installed")
    if not isinstance(try_to_load_from_cache(REAL_MODEL, "config.json"), str):
        pytest.skip(f"model {REAL_MODEL} is not cached")
    embedder = build_code_embedder(Settings(code_embedding_model=REAL_MODEL))
    try:
        _ = embedder.dimension
    except EmbeddingUnavailableError as exc:
        pytest.skip(f"embedding model not available offline: {exc}")
    return embedder


@pytest.mark.slow
@pytest.mark.parametrize(("name", "category"), SCENARIOS)
def test_expected_locations_are_found_with_the_real_model(
    tmp_path: Path, opened: list[Stack], name: str, category: str
) -> None:
    embedder = _real_embedder()
    _check_scenario(_open(opened, tmp_path, name, embedder), name, category)
