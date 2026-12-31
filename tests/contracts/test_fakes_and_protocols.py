"""Self-tests for the shared fakes, stubs and protocols (tasks 2.4, 2.8)."""

from __future__ import annotations

import inspect
import re
from datetime import UTC, datetime

import pytest
from pydantic import BaseModel, ValidationError

from buildsage.common import errors
from buildsage.common.errors import (
    LLMInvalidOutputError,
    LLMTimeoutError,
    LLMUnavailableError,
    NotFoundError,
    RateLimitedError,
)
from buildsage.contracts import protocols
from buildsage.contracts.agents import FixRecommendationInput, LogAnalysisOutput
from buildsage.contracts.enums import RetrievalStatus, SourceType
from buildsage.contracts.pipeline import RepositoryRef
from buildsage.contracts.protocols import (
    CodeIndexer,
    CodeLookup,
    CodeLookupQuery,
    Embedder,
    GitHubClient,
    LLMClient,
    SourceFileInfo,
    SourceProvider,
)
from buildsage.contracts.retrieval import (
    CodeFilters,
    KnowledgeFilters,
    RetrievalQuery,
    Retriever,
)
from buildsage.contracts.testing import factories as f
from buildsage.contracts.testing.fake_embedder import (
    FakeEmbedder,
    cosine_similarity,
    relevance_from_cosine,
)
from buildsage.contracts.testing.fake_github import FakeGitHubClient
from buildsage.contracts.testing.fake_llm import (
    FABRICATED_EVIDENCE_ID,
    MALICIOUS_TEXT,
    FakeLLMClient,
    FakeLLMMode,
    FakeLLMStep,
)
from buildsage.contracts.testing.stub_retrievers import StubCodeRetriever, StubKnowledgeRetriever


class Answer(BaseModel):
    """A tiny schema for LLM tests."""

    statement: str
    evidence_id: str = "ev_" + "a" * 24
    status: str = "evidence_supported_hypothesis"


# --------------------------------------------------------------------------- protocols
def test_protocol_docstrings_only_name_errors_that_exist() -> None:
    """Every ``Raises`` entry in ``protocols.py`` is a real class in ``common.errors``."""
    source = inspect.getsource(protocols)
    mentioned = set(re.findall(r"^\s+([A-Z][A-Za-z]+Error):", source, flags=re.MULTILINE))
    assert mentioned, "protocols should document the errors they raise"
    missing = {name for name in mentioned if not hasattr(errors, name)}
    assert not missing, f"unknown error types in protocols.py: {missing}"
    for required in (
        "RateLimitedError",
        "NotFoundError",
        "LLMUnavailableError",
        "LLMTimeoutError",
        "LLMInvalidOutputError",
        "EmbeddingUnavailableError",
        "SourceProviderError",
        "IndexBuildError",
    ):
        assert required in mentioned


def test_the_fakes_satisfy_their_protocols() -> None:
    assert isinstance(FakeLLMClient(), LLMClient)
    assert isinstance(FakeEmbedder(), Embedder)
    assert isinstance(FakeGitHubClient(), GitHubClient)
    code = StubCodeRetriever()
    assert isinstance(code, Retriever)
    assert isinstance(code, CodeLookup)
    assert isinstance(code, CodeIndexer)
    assert isinstance(StubKnowledgeRetriever(), Retriever)
    assert not isinstance(StubKnowledgeRetriever(), CodeLookup)


def test_source_provider_protocol_can_be_implemented_without_other_code() -> None:
    class Source:
        repository = f.REPOSITORY
        commit_sha = f.COMMIT_SHA

        def list_files(self) -> tuple[SourceFileInfo, ...]:
            return (SourceFileInfo(path="A.java", size_bytes=3),)

        def read_file(self, path: str) -> bytes:
            return b"abc"

    assert isinstance(Source(), SourceProvider)


def test_code_lookup_query_needs_a_key() -> None:
    with pytest.raises(ValidationError, match="at least one"):
        CodeLookupQuery(repository=f.REPOSITORY, commit_sha=f.COMMIT_SHA)


# --------------------------------------------------------------------------- FakeLLMClient
def test_fake_llm_valid_output() -> None:
    client = FakeLLMClient(response=Answer(statement="hello"))
    result = client.generate_structured(system="s", prompt="p", schema=Answer, max_tokens=50)
    assert result == Answer(statement="hello")
    assert client.calls[0].max_tokens == 50
    assert client.is_available()
    assert client.model_name == "fake-llm"


def test_fake_llm_valid_output_from_a_mapping_and_from_defaults() -> None:
    client = FakeLLMClient(response={"statement": "x"})
    assert client.generate_structured(system="", prompt="", schema=Answer).statement == "x"
    assert FakeLLMClient().generate_structured(system="", prompt="", schema=LogAnalysisOutput)
    with pytest.raises(ValueError, match="script a response"):
        FakeLLMClient().generate_structured(system="", prompt="", schema=Answer)


@pytest.mark.parametrize("mode", [FakeLLMMode.INVALID_JSON, FakeLLMMode.SCHEMA_VIOLATION])
def test_fake_llm_invalid_outputs_raise_the_typed_error(mode: FakeLLMMode) -> None:
    client = FakeLLMClient(mode)
    with pytest.raises(LLMInvalidOutputError) as info:
        client.generate_structured(system="", prompt="", schema=Answer)
    assert "violation" not in str(info.value)  # untrusted output is never copied into the error


def test_fake_llm_timeout_and_unavailable() -> None:
    with pytest.raises(LLMTimeoutError):
        FakeLLMClient(FakeLLMMode.TIMEOUT).generate_structured(system="", prompt="", schema=Answer)
    unavailable = FakeLLMClient(FakeLLMMode.UNAVAILABLE)
    assert not unavailable.is_available()
    with pytest.raises(LLMUnavailableError):
        unavailable.generate_structured(system="", prompt="", schema=Answer)


def test_fake_llm_malicious_output_is_schema_valid_but_hostile() -> None:
    client = FakeLLMClient(FakeLLMMode.MALICIOUS, response=Answer(statement="fine"))
    result = client.generate_structured(system="", prompt="", schema=Answer)
    assert MALICIOUS_TEXT in result.statement
    assert result.evidence_id == FABRICATED_EVIDENCE_ID
    assert result.status == "confirmed_observation"


def test_fake_llm_malicious_output_for_a_real_contract() -> None:
    client = FakeLLMClient(FakeLLMMode.MALICIOUS, response=f.make_log_analysis_output())
    out = client.generate_structured(system="", prompt="", schema=LogAnalysisOutput)
    assert MALICIOUS_TEXT in out.findings[0].statement
    assert out.findings[0].citations[0].evidence_id == FABRICATED_EVIDENCE_ID


def test_fake_llm_script_changes_behavior_per_call_and_repeats_the_last_step() -> None:
    client = FakeLLMClient(
        script=(
            FakeLLMStep(FakeLLMMode.TIMEOUT),
            FakeLLMStep(FakeLLMMode.VALID, Answer(statement="ok")),
        )
    )
    with pytest.raises(LLMTimeoutError):
        client.generate_structured(system="", prompt="", schema=Answer)
    for _ in range(3):
        assert client.generate_structured(system="", prompt="", schema=Answer).statement == "ok"
    assert len(client.calls) == 4


# --------------------------------------------------------------------------- FakeEmbedder
def test_fake_embedder_is_deterministic_and_normalized() -> None:
    a, b = FakeEmbedder(), FakeEmbedder()
    text = "NullPointerException in OrderService"
    assert a.embed_batch([text]) == b.embed_batch([text])
    vector = a.embed_batch([text])[0]
    assert len(vector) == a.dimension == 32
    assert sum(v * v for v in vector) == pytest.approx(1.0)
    assert a.model_name == "fake-embedder-v1"


def test_fake_embedder_similarity_follows_shared_words() -> None:
    e = FakeEmbedder()
    q, same, near, far = e.embed_batch(
        ["null pointer order", "null pointer order", "null pointer test", "docker image build"]
    )
    assert relevance_from_cosine(q, same) == pytest.approx(1.0)
    assert relevance_from_cosine(q, near) > relevance_from_cosine(q, far)
    assert e.embed_batch([""]) == [[0.0] * 32]
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0
    assert 0.0 <= relevance_from_cosine(q, far) <= 1.0


def test_fake_embedder_rejects_a_bad_dimension() -> None:
    with pytest.raises(ValueError, match="dimension"):
        FakeEmbedder(0)


# --------------------------------------------------------------------------- FakeGitHubClient
def test_fake_github_replays_fixtures() -> None:
    run = f.make_workflow_run()
    job = f.make_failed_job()
    client = FakeGitHubClient(
        runs=[run, f.make_workflow_run(run_id=2, conclusion="success")],
        jobs={run.run_id: [job]},
        logs={job.job_id: b"raw log"},
    )
    repo = f.REPOSITORY
    assert client.get_workflow_run(repo, run.run_id) == run
    assert client.list_workflow_runs(repo) == (run,)
    assert len(client.list_workflow_runs(repo, conclusion=None)) == 2
    assert client.list_workflow_runs(repo, conclusion=None, limit=1) == (run,)
    assert client.list_jobs(repo, run.run_id) == (job,)
    assert client.download_job_log(repo, job.job_id) == b"raw log"
    assert [r[0] for r in client.requests] == [
        "get_workflow_run",
        "list_workflow_runs",
        "list_workflow_runs",
        "list_workflow_runs",
        "list_jobs",
        "download_job_log",
    ]


def test_fake_github_errors() -> None:
    repo = RepositoryRef.parse("acme/other")
    client = FakeGitHubClient(
        runs=[f.make_workflow_run()],
        logs={1: NotFoundError("expired", details={"reason": "expired"})},
        errors={"list_jobs": RateLimitedError("limit", reset_at=datetime(2030, 1, 1, tzinfo=UTC))},
    )
    with pytest.raises(NotFoundError):
        client.get_workflow_run(repo, f.RUN_ID)  # other repository
    with pytest.raises(NotFoundError):
        client.get_workflow_run(f.REPOSITORY, 99)
    with pytest.raises(RateLimitedError):
        client.list_jobs(f.REPOSITORY, f.RUN_ID)
    with pytest.raises(NotFoundError) as expired:
        client.download_job_log(f.REPOSITORY, 1)
    assert expired.value.details["reason"] == "expired"
    with pytest.raises(NotFoundError):
        client.download_job_log(f.REPOSITORY, 2)


# --------------------------------------------------------------------------- stubs
def _code_stub(**kw: object) -> StubCodeRetriever:
    corpus = (
        f.make_code_corpus_entry("a", "null pointer order service", path="src/A.java"),
        f.make_code_corpus_entry(
            "t", "null pointer order test", path="test/ATest.java", is_test=True, class_name="ATest"
        ),
        f.make_code_corpus_entry("z", "docker image build", path="src/Z.java", class_name="Z"),
    )
    return StubCodeRetriever(corpus, **kw)  # type: ignore[arg-type]


def test_stub_code_retriever_ranks_and_filters() -> None:
    stub = _code_stub()
    response = stub.retrieve(RetrievalQuery(text="null pointer order service", top_k=2))
    assert response.status is RetrievalStatus.SUCCESS
    assert response.results[0].result_id == "a"
    assert len(response.results) == 2
    tests_only = stub.retrieve(
        RetrievalQuery(text="null pointer", filters=CodeFilters(is_test=True))
    )
    assert [r.result_id for r in tests_only.results] == ["t"]
    prefixed = stub.retrieve(
        RetrievalQuery(text="docker", filters=CodeFilters(path_prefix="src/Z"))
    )
    assert [r.result_id for r in prefixed.results] == ["z"]


def test_stub_low_confidence_and_no_relevant_results() -> None:
    stub = _code_stub(tau_rel=0.0, tau_conf=0.999)
    response = stub.retrieve(RetrievalQuery(text="null pointer test"))
    assert response.status is RetrievalStatus.LOW_CONFIDENCE
    assert response.thresholds_applied.tau_conf == 0.999
    strict = _code_stub(tau_rel=0.99)
    empty = strict.retrieve(RetrievalQuery(text="completely unrelated words here"))
    assert empty.status is RetrievalStatus.NO_RELEVANT_RESULTS
    assert empty.results == ()
    assert StubCodeRetriever().retrieve(RetrievalQuery(text="x")).status is (
        RetrievalStatus.NO_RELEVANT_RESULTS
    )


def test_query_override_beats_the_configured_threshold() -> None:
    stub = _code_stub(tau_rel=0.0)
    response = stub.retrieve(RetrievalQuery(text="docker", min_relevance=0.99))
    assert response.thresholds_applied.tau_rel == 0.99
    assert all(r.relevance >= 0.99 for r in response.results)


def test_stub_rejects_filters_of_the_other_kind_with_an_error_response() -> None:
    response = _code_stub().retrieve(RetrievalQuery(text="x", filters=KnowledgeFilters()))
    assert response.status is RetrievalStatus.ERROR
    assert response.error is not None
    assert response.error.code == "retrieval.invalid_filters"


def test_stub_scripted_and_error_modes() -> None:
    scripted = _code_stub().retrieve(RetrievalQuery(text="null pointer order service"))
    stub = StubCodeRetriever(scripted_responses=[scripted])
    assert stub.retrieve(RetrievalQuery(text="anything")) == scripted
    assert stub.retrieve(RetrievalQuery(text="again")) == scripted
    unavailable = StubCodeRetriever(error=LLMUnavailableError("index down"))
    response = unavailable.retrieve(RetrievalQuery(text="x"))
    assert response.status is RetrievalStatus.ERROR
    assert response.error is not None
    assert response.error.code == "llm.unavailable"


def test_stub_code_lookup_and_ensure_index() -> None:
    stub = _code_stub()
    hit = stub.lookup(
        CodeLookupQuery(repository=f.REPOSITORY, commit_sha=f.COMMIT_SHA, class_name="Z")
    )
    assert [r.result_id for r in hit.results] == ["z"]
    assert hit.results[0].relevance == 1.0
    miss = stub.lookup(
        CodeLookupQuery(repository=f.REPOSITORY, commit_sha=f.COMMIT_SHA, class_name="Nope")
    )
    assert miss.status is RetrievalStatus.NO_RELEVANT_RESULTS
    other_commit = stub.lookup(
        CodeLookupQuery(repository=f.REPOSITORY, commit_sha="deadbeef", class_name="Z")
    )
    assert other_commit.results == ()

    class Source:
        repository = f.REPOSITORY
        commit_sha = f.COMMIT_SHA

    result = stub.ensure_index(Source())  # type: ignore[arg-type]
    assert result.chunk_count == 3
    assert result.status == "complete"


def test_stubs_reject_entries_of_the_wrong_kind() -> None:
    with pytest.raises(ValueError, match="do not match"):
        StubKnowledgeRetriever((f.make_code_corpus_entry("a", "x"),))
    with pytest.raises(ValueError, match="do not match"):
        StubCodeRetriever((f.make_knowledge_corpus_entry("a", "x"),))


def test_stub_knowledge_retriever_filters_by_category_and_type() -> None:
    from buildsage.contracts.enums import FailureCategory

    stub = StubKnowledgeRetriever(
        (
            f.make_knowledge_corpus_entry(
                "d1", "null pointer test", category=FailureCategory.UNIT_TEST
            ),
            f.make_knowledge_corpus_entry(
                "i1", "null pointer test", category=FailureCategory.UNIT_TEST, doc_type="incident"
            ),
            f.make_knowledge_corpus_entry(
                "d2", "null pointer test", category=FailureCategory.DOCKER_BUILD
            ),
        )
    )
    unit = stub.retrieve(
        RetrievalQuery(
            text="null pointer test",
            filters=KnowledgeFilters(categories=(FailureCategory.UNIT_TEST,)),
        )
    )
    assert {r.result_id for r in unit.results} == {"d1", "i1"}
    incidents = stub.retrieve(
        RetrievalQuery(text="null pointer test", filters=KnowledgeFilters(doc_types=("incident",)))
    )
    assert [r.result_id for r in incidents.results] == ["i1"]
    assert all(r.source_type is SourceType.KNOWLEDGE for r in unit.results)


# --------------------------------------------------------------------------- factories
def test_every_factory_builds_a_valid_model() -> None:
    builders = [
        f.make_workflow_run,
        f.make_failed_job,
        f.make_log_segment,
        f.make_failure_classification,
        f.make_log_facts,
        f.log_evidence_item,
        f.code_evidence_item,
        f.knowledge_evidence_item,
        f.make_log_finding,
        f.make_log_analysis_output,
        f.make_code_location,
        f.make_code_investigation_output,
        f.make_knowledge_item,
        f.make_knowledge_retrieval_output,
        f.make_root_cause,
        f.make_synthesis_output,
        f.make_fix_recommendation,
        f.make_log_analysis_input,
        f.make_code_investigation_input,
        f.make_knowledge_retrieval_input,
        f.make_fix_recommendation_input,
        f.make_synthesis_input,
    ]
    for build in builders:
        model = build()
        assert isinstance(model, BaseModel)
        assert type(model).model_validate_json(model.model_dump_json()) == model


def test_there_is_a_factory_for_every_agent_input() -> None:
    inputs = {
        "LogAnalysisInput": f.make_log_analysis_input(),
        "CodeInvestigationInput": f.make_code_investigation_input(),
        "KnowledgeRetrievalInput": f.make_knowledge_retrieval_input(),
        "FixRecommendationInput": f.make_fix_recommendation_input(),
    }
    for name, value in inputs.items():
        assert type(value).__name__ == name
        envelope = f.wrap_agent_input(value)
        assert type(envelope).model_validate_json(envelope.model_dump_json()) == envelope
    assert isinstance(inputs["FixRecommendationInput"], FixRecommendationInput)


def test_factory_overrides() -> None:
    assert f.make_failed_job(name="other").name == "other"
    assert f.make_fix_recommendation_input(absent=["code_output"]).code_output is None
    out = f.make_agent_output("log_analysis", f.make_log_analysis_output())
    assert out.status.value == "ok"


def test_fake_github_archives() -> None:
    client = FakeGitHubClient(
        archives={
            (f.REPOSITORY.full_name, "a" * 40): b"x" * 50,
            (f.REPOSITORY.full_name, "b" * 40): NotFoundError("expired"),
        },
        errors={},
    )
    assert client.download_repository_archive(f.REPOSITORY, "a" * 40, max_bytes=100) == b"x" * 50
    assert len(client.download_repository_archive(f.REPOSITORY, "a" * 40, max_bytes=10)) == 11
    with pytest.raises(NotFoundError):
        client.download_repository_archive(f.REPOSITORY, "b" * 40, max_bytes=10)
    with pytest.raises(NotFoundError):
        client.download_repository_archive(f.REPOSITORY, "c" * 40, max_bytes=10)
    with pytest.raises(ValueError, match="max_bytes"):
        client.download_repository_archive(f.REPOSITORY, "a" * 40, max_bytes=0)
    assert client.archive_requests[0] == (f.REPOSITORY.full_name, "a" * 40)
    assert client.requests[0][0] == "download_repository_archive"
