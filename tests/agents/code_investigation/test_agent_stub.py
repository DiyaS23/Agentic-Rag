"""Behaviour tests for the Code Investigation Agent against ``StubCodeRetriever`` (task 15.3).

Each scenario runs the real pipeline up to the agent: fixture log, ``LogProcessor``,
``classify_job``, the Log Analysis Agent (LLM unavailable, so deterministic facts), then
``CodeInvestigationInput``. The stub corpus is built from the PATCHED scenario source with the real
``FileFilter``, ``chunk_file`` and ``build_chunk_record``. No Knowledge RAG code is involved.

Known limitation (tasks 9.4 and OD-9): Java chunks are currently fallback line windows and the stub
ranks with the toy ``FakeEmbedder``. Location hits are therefore asserted at two levels. The
path-level hit (through the exact lookups) is always required. The line-overlap hit with
``expected_locations`` (the dataset matching rule) is required where the current chunking and
lookups reach it, and is listed explicitly in ``LINE_LEVEL_CATEGORIES``.
"""

from __future__ import annotations

import ast
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

import buildsage.agents.code_investigation as code_investigation_pkg
from buildsage.agents.code_investigation.agent import CodeInvestigationAgent
from buildsage.agents.log_analysis.agent import LogAnalysisAgent
from buildsage.code_rag.chunking import chunk_file
from buildsage.code_rag.filtering import FileFilter
from buildsage.code_rag.metadata import build_chunk_record
from buildsage.code_rag.sources import LocalDirectorySource
from buildsage.common.errors import IndexBuildError
from buildsage.common.prompting import PromptFramer
from buildsage.contracts.agents import (
    AgentInput,
    AgentOutput,
    CodeInvestigationInput,
    CodeInvestigationOutput,
    LogAnalysisInput,
    LogAnalysisOutput,
)
from buildsage.contracts.enums import AgentStatus, CitationRole, EpistemicStatus, RetrievalStatus
from buildsage.contracts.observability import ErrorInfo
from buildsage.contracts.pipeline import RepositoryRef
from buildsage.contracts.protocols import IndexBuildResult
from buildsage.contracts.retrieval import (
    AppliedThresholds,
    RetrievalQuery,
    RetrievalResponse,
)
from buildsage.contracts.testing.fake_llm import FakeLLMClient, FakeLLMMode
from buildsage.contracts.testing.stub_retrievers import CorpusEntry, StubCodeRetriever
from tests.agents.code_investigation.test_retrieval import DATASET, NPE, ORDER_SERVICE, REPO, SHA
from tests.agents.log_analysis.test_prepare import _inputs
from tests.datasets.test_dev_a_dataset import apply_unified_diff

CONTEXT = 8000
ORDER_TEST = "src/test/java/com/example/orders/service/OrderServiceTest.java"
SRC_ROOT = Path(__file__).resolve().parents[3] / "src" / "buildsage"
FORBIDDEN_MODULES = (
    "buildsage.knowledge_rag",
    "buildsage.agents.knowledge_retrieval",
    "buildsage.agents.fix_recommendation",
)

MISSING_SEMICOLON = "compilation_build_missing_semicolon"
WRONG_CANCEL = "unit_test_wrong_cancel_status"
MISSING_DEP = "missing_dependency_artifact_not_found"
DOCKER_TAG = "docker_build_bad_base_image_tag"
CONFIG_URL = "config_env_missing_db_url"

# (scenario, category) pairs with the guaranteed level of the location check, see the docstring.
CATEGORY_SCENARIOS = [
    (MISSING_SEMICOLON, "compilation_build"),
    (NPE, "unit_test"),
    (WRONG_CANCEL, "unit_test"),
    (MISSING_DEP, "missing_dependency"),
    (DOCKER_TAG, "docker_build"),
    (CONFIG_URL, "config_env"),
]


# ------------------------------------------------------------------------------------- helpers
@dataclass(frozen=True)
class Case:
    """A scenario ready to run: agent input, stub corpus and the patched source."""

    name: str
    app: Path
    corpus: list[CorpusEntry]
    agent_input: AgentInput[CodeInvestigationInput]
    expected: list[dict[str, Any]]

    def source_for(self, repository: RepositoryRef, commit_sha: str) -> LocalDirectorySource:
        return LocalDirectorySource(repository, commit_sha, self.app)


def _expected_locations(name: str) -> list[dict[str, Any]]:
    path = DATASET / "scenarios" / name / "scenario.json"
    locations: list[dict[str, Any]] = json.loads(path.read_text("utf-8"))["expected_locations"]
    return locations


def _build_corpus(app: Path) -> list[CorpusEntry]:
    included = FileFilter().filter(LocalDirectorySource(REPO, SHA, app)).included
    entries: list[CorpusEntry] = []
    for file in included:
        for chunk in chunk_file(file):
            record = build_chunk_record(
                chunk, repository=REPO, commit_sha=SHA, embedding_model="m", index_version="v"
            )
            entries.append(
                CorpusEntry(
                    entry_id=record.chunk_id,
                    content=record.text,
                    evidence_ref=record.code_ref,
                    metadata=record.metadata,
                )
            )
    return entries


def _log_analysis(payload: LogAnalysisInput) -> LogAnalysisOutput:
    """Run the Log Analysis Agent with the LLM unavailable: deterministic facts and findings."""
    agent = LogAnalysisAgent(
        FakeLLMClient(FakeLLMMode.UNAVAILABLE),
        PromptFramer(max_prompt_tokens=CONTEXT),
        clock=lambda: 1.0,
    )
    out = agent.run(
        AgentInput[LogAnalysisInput](
            investigation_id="inv-1",
            job_id=payload.job.job_id,
            payload=payload,
            context_budget=CONTEXT,
        )
    )
    assert out.payload is not None
    return out.payload


def _case(tmp_path: Path, name: str) -> Case:
    app = tmp_path / "app"
    shutil.copytree(DATASET / "java_app", app)
    diff = (DATASET / "scenarios" / name / "patch.diff").read_text(encoding="utf-8")
    apply_unified_diff(app, diff)
    payload = next(iter(_inputs(name).values()))
    agent_input = AgentInput[CodeInvestigationInput](
        investigation_id="inv-1",
        job_id=payload.job.job_id,
        payload=CodeInvestigationInput(
            job=payload.job,
            classification=payload.classification,
            log_output=_log_analysis(payload),
            repository=REPO,
            commit_sha=SHA,
        ),
        context_budget=CONTEXT,
    )
    return Case(name, app, _build_corpus(app), agent_input, _expected_locations(name))


def _agent(
    case: Case, llm: FakeLLMClient, stub: Any, indexer: Any = None, lookup: Any = None
) -> CodeInvestigationAgent:
    return CodeInvestigationAgent(
        llm,
        PromptFramer(max_prompt_tokens=CONTEXT),
        stub,
        lookup if lookup is not None else stub,
        indexer if indexer is not None else stub,
        case.source_for,
        clock=lambda: 1.0,
    )


def _run(
    case: Case, stub: Any, llm: FakeLLMClient | None = None, lookup: Any = None
) -> tuple[AgentOutput[CodeInvestigationOutput], Any]:
    agent = _agent(case, llm or FakeLLMClient(FakeLLMMode.UNAVAILABLE), stub, lookup=lookup)
    result = agent.run_with_evidence(case.agent_input)
    return result.output, result


def _overlaps(path: str, start: int, end: int, expected: list[dict[str, Any]]) -> bool:
    """The dataset matching rule: same path and overlapping inclusive line ranges."""
    return any(
        path == e["path"] and start <= e["end_line"] and e["start_line"] <= end for e in expected
    )


def _hits(out: AgentOutput[CodeInvestigationOutput], expected: list[dict[str, Any]]) -> list[str]:
    assert out.payload is not None
    return [
        f"{loc.path}:{loc.start_line}-{loc.end_line}"
        for loc in out.payload.relevant_locations
        if _overlaps(loc.path, loc.start_line, loc.end_line, expected)
    ]


def _log_ids(agent_input: AgentInput[CodeInvestigationInput]) -> set[str]:
    findings = agent_input.payload.log_output.findings
    return {c.evidence_id for f in findings for c in f.citations}


def _assert_locations_valid(out: AgentOutput[CodeInvestigationOutput], result: Any) -> None:
    assert out.payload is not None
    registry = {e.evidence_id: e for e in result.evidence}
    assert out.payload.location_problems(registry) == ()
    for loc in out.payload.relevant_locations:
        assert loc.evidence_id in registry


def _norm(text: str) -> str:
    return " ".join(text.split())


def _first_class_line(content: str) -> str:
    lines = [line.strip() for line in content.split("\n") if line.strip()]
    return next((line for line in lines if "class " in line), lines[0])


def _npe_draft(result_evidence: Any, log_id: str) -> dict[str, Any]:
    """A scripted LLM response that cites the retrieved chunks of the reference case."""
    by_path = {e.reference.path: e for e in result_evidence}
    service = by_path[ORDER_SERVICE]
    test = by_path[ORDER_TEST]
    decl = _first_class_line(service.content)
    return {
        "findings": [
            {
                "statement": "OrderService is declared as a class.",
                "kind": "code_fact",
                "status": "confirmed_observation",
                "citations": [
                    {
                        "evidence_id": service.evidence_id,
                        "role": "supports",
                        "observed_excerpt": decl,
                    }
                ],
            },
            {
                "statement": "The test may pass a null customer.",
                "kind": "link",
                "status": "evidence_supported_hypothesis",
                "citations": [
                    {"evidence_id": test.evidence_id, "role": "supports"},
                    {"evidence_id": log_id, "role": "context"},
                ],
            },
        ]
    }


@pytest.fixture
def npe(tmp_path: Path) -> Case:
    return _case(tmp_path, NPE)


# ----------------------------------------------------------------------------- reference NPE case
def test_npe_degraded_locations_overlap_the_expected_ones(npe: Case) -> None:
    out, result = _run(npe, StubCodeRetriever(npe.corpus))
    assert out.status is AgentStatus.DEGRADED
    assert out.payload is not None
    assert out.payload.retrieval_status is RetrievalStatus.SUCCESS
    _assert_locations_valid(out, result)
    hits = _hits(out, npe.expected)
    assert any(h.startswith(ORDER_SERVICE) for h in hits)
    assert any(h.startswith(ORDER_TEST) for h in hits)
    edges = [r for r in out.payload.relationships if r.kind == "test_to_subject"]
    assert [(e.from_symbol, e.to_symbol) for e in edges] == [("OrderServiceTest", "OrderService")]


def test_npe_ok_with_a_scripted_llm_response(npe: Case) -> None:
    stub = StubCodeRetriever(npe.corpus)
    _, first = _run(npe, stub)
    log_id = sorted(_log_ids(npe.agent_input))[0]
    llm = FakeLLMClient(response=_npe_draft(first.evidence, log_id))
    out, result = _run(npe, stub, llm)
    assert out.status is AgentStatus.OK
    assert out.error is None
    assert out.payload is not None
    _assert_locations_valid(out, result)
    hits = _hits(out, npe.expected)
    assert any(h.startswith(ORDER_SERVICE) for h in hits)
    assert any(h.startswith(ORDER_TEST) for h in hits)
    edges = [r for r in out.payload.relationships if r.kind == "test_to_subject"]
    assert [(e.from_symbol, e.to_symbol) for e in edges] == [("OrderServiceTest", "OrderService")]
    llm_findings = [f for f in out.payload.findings if f.produced_by == "code_investigation.llm"]
    assert llm_findings
    confirmed = [f for f in llm_findings if f.status is EpistemicStatus.CONFIRMED_OBSERVATION]
    registry = {e.evidence_id: e for e in result.evidence}
    for finding in confirmed:
        assert any(
            c.role is CitationRole.SUPPORTS
            and c.observed_excerpt
            and _norm(c.observed_excerpt) in _norm(registry[c.evidence_id].content)
            for c in finding.citations
        )


# -------------------------------------------------------------------------------- each category
@pytest.mark.parametrize(("name", "category"), CATEGORY_SCENARIOS)
def test_each_category_locates_an_expected_location(
    tmp_path: Path, name: str, category: str
) -> None:
    case = _case(tmp_path, name)
    assert case.agent_input.payload.classification.category is not None
    assert case.agent_input.payload.classification.category.value == category
    out, result = _run(case, StubCodeRetriever(case.corpus))
    assert out.status is AgentStatus.DEGRADED
    assert out.payload is not None
    assert out.payload.retrieval_status is RetrievalStatus.SUCCESS
    _assert_locations_valid(out, result)
    hits = _hits(out, case.expected)
    assert out.payload.relevant_locations
    # Hit@k-style check against expected_locations, using the dataset overlap rule.
    assert hits, [
        f"{loc.path}:{loc.start_line}-{loc.end_line}" for loc in out.payload.relevant_locations
    ]


def test_missing_dependency_locates_pom_xml(tmp_path: Path) -> None:
    case = _case(tmp_path, MISSING_DEP)
    out, _ = _run(case, StubCodeRetriever(case.corpus))
    assert out.payload is not None
    assert "pom.xml" in {loc.path for loc in out.payload.relevant_locations}


def test_docker_build_locates_the_dockerfile(tmp_path: Path) -> None:
    case = _case(tmp_path, DOCKER_TAG)
    out, _ = _run(case, StubCodeRetriever(case.corpus))
    assert out.payload is not None
    assert "Dockerfile" in {loc.path for loc in out.payload.relevant_locations}


def test_config_env_locates_the_properties_or_the_config_class(tmp_path: Path) -> None:
    case = _case(tmp_path, CONFIG_URL)
    out, _ = _run(case, StubCodeRetriever(case.corpus))
    assert out.payload is not None
    paths = {loc.path for loc in out.payload.relevant_locations}
    assert paths & {
        "src/main/resources/application.properties",
        "src/main/java/com/example/orders/config/AppConfig.java",
    }


# ---------------------------------------------------------------------- missing location (12.8)
def test_a_file_absent_from_the_corpus_is_a_mismatch_not_an_invented_location(npe: Case) -> None:
    corpus = [e for e in npe.corpus if getattr(e.metadata, "path", "") != ORDER_SERVICE]
    assert len(corpus) < len(npe.corpus)
    out, result = _run(npe, StubCodeRetriever(corpus))
    assert out.payload is not None
    _assert_locations_valid(out, result)
    assert all(loc.path != ORDER_SERVICE for loc in out.payload.relevant_locations)
    mismatches = [m for m in out.payload.mismatches if m.path == ORDER_SERVICE]
    assert mismatches
    log_ids = _log_ids(npe.agent_input)
    for mismatch in mismatches:
        assert mismatch.log_evidence_ids
        assert set(mismatch.log_evidence_ids) <= log_ids
    # the evidence registry holds no chunk for the missing file either
    assert all(e.reference.path != ORDER_SERVICE for e in result.evidence)


def test_present_files_give_no_mismatch(npe: Case) -> None:
    out, _ = _run(npe, StubCodeRetriever(npe.corpus))
    assert out.payload is not None
    assert out.payload.mismatches == ()


# ------------------------------------------------------------------------ empty retrieval (12.9)
def test_empty_corpus_is_ok_with_the_no_relevant_code_finding(npe: Case) -> None:
    llm = FakeLLMClient()
    out, result = _run(npe, StubCodeRetriever(()), llm)
    assert out.status is AgentStatus.OK
    assert out.error is None
    assert out.payload is not None
    assert out.payload.retrieval_status is RetrievalStatus.NO_RELEVANT_RESULTS
    assert out.payload.relevant_locations == ()
    assert result.evidence == ()
    (finding,) = out.payload.findings
    assert "No relevant code" in finding.statement
    assert finding.status is EpistemicStatus.UNVERIFIED_POSSIBILITY
    assert llm.calls == []


def _no_results() -> RetrievalResponse:
    return RetrievalResponse(
        status=RetrievalStatus.NO_RELEVANT_RESULTS,
        query_echo=RetrievalQuery(text="x"),
        embedding_model="m",
        index_version="v",
        thresholds_applied=AppliedThresholds(top_k=5),
    )


# The exact lookups of the stub always answer ``success`` (relevance 1.0), so for the two tests
# below the lookups use an empty stub and only the semantic retriever carries the behaviour.
def test_scripted_no_relevant_results_is_ok_with_empty_evidence(npe: Case) -> None:
    llm = FakeLLMClient()
    stub = StubCodeRetriever(npe.corpus, scripted_responses=[_no_results()])
    out, result = _run(npe, stub, llm, lookup=StubCodeRetriever(()))
    assert out.status is AgentStatus.OK
    assert out.error is None
    assert out.payload is not None
    assert out.payload.retrieval_status is RetrievalStatus.NO_RELEVANT_RESULTS
    assert out.payload.relevant_locations == ()
    assert result.evidence == ()
    assert any("No relevant code" in f.statement for f in out.payload.findings)
    assert llm.calls == []


# ------------------------------------------------------------------------------ low confidence
def test_low_confidence_gives_a_limitation_and_still_valid_locations(npe: Case) -> None:
    # tau_conf = 1.0 is above every toy relevance of the stub, so each semantic result is
    # low_confidence. The empty lookup stub keeps a confident exact lookup from lifting the status.
    stub = StubCodeRetriever(npe.corpus, tau_rel=0.0, tau_conf=1.0)
    out, result = _run(npe, stub, lookup=StubCodeRetriever(()))
    assert out.status is AgentStatus.DEGRADED  # the LLM is unavailable in this run
    assert out.payload is not None
    assert out.payload.retrieval_status is RetrievalStatus.LOW_CONFIDENCE
    assert out.limitations
    assert any("confidence was low" in note.lower() for note in out.limitations)
    assert out.payload.relevant_locations
    _assert_locations_valid(out, result)


def test_exact_lookups_keep_the_status_confident_next_to_weak_semantic_results(npe: Case) -> None:
    stub = StubCodeRetriever(npe.corpus, tau_rel=0.0, tau_conf=1.0)
    out, _ = _run(npe, stub)
    assert out.payload is not None
    assert out.payload.retrieval_status is RetrievalStatus.SUCCESS


# --------------------------------------------------------------------- retriever error (12.10)
def test_retriever_error_mode_is_failed_with_error_info(npe: Case) -> None:
    error = ErrorInfo(code="index.unavailable", message="down", component="rag", retryable=True)
    llm = FakeLLMClient()
    out, result = _run(npe, StubCodeRetriever(npe.corpus, error=error), llm)
    assert out.status is AgentStatus.FAILED
    assert out.payload is None
    assert out.error == error
    assert result.evidence == ()
    assert llm.calls == []


def test_ensure_index_failure_is_failed_with_error_info(npe: Case) -> None:
    class _Failing:
        def ensure_index(self, source: Any) -> IndexBuildResult:
            raise IndexBuildError("index build failed")

    stub = StubCodeRetriever(npe.corpus)
    agent = _agent(npe, FakeLLMClient(), stub, indexer=_Failing())
    result = agent.run_with_evidence(npe.agent_input)
    assert result.output.status is AgentStatus.FAILED
    assert result.output.payload is None
    assert result.output.error is not None
    assert result.output.error.code == "index.build_failed"
    assert result.evidence == ()


# ------------------------------------------------------------------------ no Knowledge RAG (12.12)
def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            modules.add(node.module)
            modules |= {f"{node.module}.{alias.name}" for alias in node.names}
    return modules


def _forbidden(modules: set[str]) -> list[str]:
    return sorted(
        m for m in modules if any(m == f or m.startswith(f + ".") for f in FORBIDDEN_MODULES)
    )


def test_this_module_and_the_package_import_no_knowledge_rag() -> None:
    package_dir = Path(code_investigation_pkg.__file__).resolve().parent
    files = [Path(__file__).resolve(), *sorted(package_dir.rglob("*.py"))]
    assert package_dir == SRC_ROOT / "agents" / "code_investigation"
    assert len(files) > 3
    for file in files:
        assert _forbidden(_imported_modules(file)) == [], str(file)
