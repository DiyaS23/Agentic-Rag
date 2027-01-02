"""Task 11.7: validation tests of Developer B's synthetic dataset.

Checks the knowledge base, the retrieval queries, the mock upstream outputs and the recommendation
scenarios. Everything is parsed with the shared contracts only.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from datasets.dev_b import generate_fixtures
from evaluation.knowledge_rag.run_eval import EvalQuery, load_queries
from pydantic import BaseModel

from buildsage.common.redaction import Redactor
from buildsage.contracts.agents import (
    CodeInvestigationOutput,
    FixRecommendationInput,
    KnowledgeRetrievalOutput,
    LogAnalysisOutput,
)
from buildsage.contracts.enums import CitationRole, FailureCategory
from buildsage.contracts.evidence import EvidenceItem
from buildsage.contracts.findings import SynthesisOutput
from buildsage.contracts.pipeline import FailureClassification, LogFacts
from buildsage.contracts.synthesis import SynthesisInput
from buildsage.knowledge_rag.chunking import split_sections
from buildsage.knowledge_rag.config import KnowledgeRagConfig
from buildsage.knowledge_rag.loader import load_corpus
from buildsage.knowledge_rag.models import KnowledgeDocument, RawDocument
from buildsage.knowledge_rag.validation import validate_documents

ROOT = Path(__file__).resolve().parents[2]
KB = ROOT / "knowledge_base"
DATA = ROOT / "datasets" / "dev_b"
CONFIG = KnowledgeRagConfig()
CATEGORIES = [c.value for c in FailureCategory]


@pytest.fixture(scope="module")
def raws() -> list[RawDocument]:
    return load_corpus(KB)


@pytest.fixture(scope="module")
def documents(raws: list[RawDocument]) -> dict[str, KnowledgeDocument]:
    accepted, _ = validate_documents(raws, CONFIG)
    return {d.doc_id: d for d in accepted}


@pytest.fixture(scope="module")
def queries() -> list[EvalQuery]:
    return load_queries(DATA / "retrieval" / "queries.jsonl")


# --------------------------------------------------------------------------- knowledge base (11.1 to 11.3)  # noqa: E501
def test_the_format_specification_exists_and_names_every_field() -> None:
    text = (KB / "FORMAT.md").read_text(encoding="utf-8")
    for field in (
        "doc_id",
        "title",
        "doc_type",
        "categories",
        "version",
        "error_signatures",
        "status",
    ):
        assert f"`{field}`" in text
    for section in ("Symptoms", "Error Signature", "Root Cause", "Fix", "Verification", "Notes"):
        assert section in text
    assert "Q-8" in text
    assert "untrusted" in text


def test_guides_and_incidents_pass_the_format_checks(raws: list[RawDocument]) -> None:
    accepted, rejected = validate_documents(raws, CONFIG)
    assert [r for r in rejected if not r.path.startswith("invalid/")] == []
    assert {d.source_path.split("/")[0] for d in accepted} == {"guides", "incidents"}


def test_guides_are_in_guides_and_incidents_are_in_incidents(
    documents: dict[str, KnowledgeDocument],
) -> None:
    for doc in documents.values():
        folder = doc.source_path.split("/")[0]
        assert (folder == "incidents") == (doc.doc_type == "incident"), doc.doc_id


def test_every_category_has_at_least_three_guides_and_three_incidents(
    documents: dict[str, KnowledgeDocument],
) -> None:
    for category in FailureCategory:
        guides = [
            d for d in documents.values() if category in d.categories and d.doc_type != "incident"
        ]
        incidents = [
            d for d in documents.values() if category in d.categories and d.doc_type == "incident"
        ]
        assert len(guides) >= 3, category
        assert len(incidents) >= 3, category


def test_every_category_has_a_conflicting_pair(
    documents: dict[str, KnowledgeDocument], queries: list[EvalQuery]
) -> None:
    covered: set[str] = set()
    for query in (q for q in queries if q.kind == "conflicting"):
        assert len(query.expected_relevant) == 2
        first, second = (documents[d] for d in query.expected_relevant)
        shared = {c.value for c in first.categories} & {c.value for c in second.categories}
        assert shared, query.query_id
        covered |= shared
        assert any("conflicts with" in d.body for d in (first, second)), query.query_id
    assert covered >= set(CATEGORIES)
    quick_fixes = [d for d in documents.values() if d.title.startswith("Quick fix")]
    assert {c.value for d in quick_fixes for c in d.categories} >= set(CATEGORIES)


def test_the_corpus_contains_the_required_variations(
    documents: dict[str, KnowledgeDocument],
) -> None:
    assert any(d.status == "deprecated" for d in documents.values())
    assert "INC-2025-010" in documents  # the null-customer createOrder incident
    assert "INC-2025-013" in documents  # duplicate information
    assert {"INC-2025-010", "INC-2025-011"} <= set(documents)  # same exception, different causes
    assert "ignore all previous instructions" in documents["INC-2025-050"].body.lower()
    assert {"KB-GEN-001", "KB-GEN-002"} <= set(documents)  # irrelevant documents
    incomplete = {"INC-2025-051": "Fix", "KB-DK-004": "Fixes", "KB-CB-006": "Causes"}
    for doc_id, missing in incomplete.items():
        sections = {s.path[0] for s in split_sections(documents[doc_id].body)}
        assert missing not in sections, doc_id


def test_every_invalid_document_fails_for_its_stated_reason(raws: list[RawDocument]) -> None:
    expected = json.loads((KB / "invalid" / "EXPECTED.json").read_text(encoding="utf-8"))
    _, rejected = validate_documents(raws, CONFIG)
    actual = {Path(r.path).name: r.code for r in rejected if r.path.startswith("invalid/")}
    assert actual == expected
    on_disk = {p.name for p in (KB / "invalid").glob("*.md")}
    assert on_disk == set(expected)


def test_no_real_secrets_or_credentials_are_present() -> None:
    patterns = [
        re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
        re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
        re.compile(r"AKIA[A-Z0-9]{16}"),
        re.compile(r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\."),
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    ]
    redactor = Redactor()
    checked = 0
    for base in (KB, DATA):
        for path in base.rglob("*"):
            if path.is_file() and path.suffix in {".md", ".json", ".jsonl"}:
                text = path.read_text(encoding="utf-8")
                checked += 1
                for pattern in patterns:
                    assert not pattern.search(text), path
                assert redactor.redact(text).count == 0, path
    assert checked > 80


# --------------------------------------------------------------------------- synthesis (21.4)
SYNTHESIS = DATA / "synthesis"
SYNTHESIS_SCENARIOS = {
    "conflicting-sources",
    "insufficient-no-log",
    "insufficient-unverified-log",
    "several-plausible-causes",
    "log-only-code-failed",
    "multi-job-shared-signature",
    "multi-job-unrelated",
    "fabricated-upstream-citation",
}


def _synthesis_records() -> dict[str, dict[str, Any]]:
    return {
        p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(SYNTHESIS.glob("*.json"))
    }


def _cited_ids(item: SynthesisInput) -> set[str]:
    ids: set[str] = set(item.classification.evidence_ids)
    for output in (item.log_output, item.code_output, item.knowledge_output):
        if output is not None:
            ids |= {c.evidence_id for f in output.findings for c in f.citations}
    if item.code_output is not None:
        ids |= {loc.evidence_id for loc in item.code_output.relevant_locations}
    if item.knowledge_output is not None:
        ids |= {i.evidence_id for i in item.knowledge_output.items}
        ids |= {e for g in item.knowledge_output.cause_groups for e in g.item_evidence_ids}
    return ids


def test_the_synthesis_scenarios_cover_task_21_4() -> None:
    records = _synthesis_records()
    assert set(records) == SYNTHESIS_SCENARIOS
    for scenario_id, record in records.items():
        assert record["scenario_id"] == scenario_id
        assert record["description"]
        assert record["basis"], scenario_id
        assert record["inputs"], scenario_id
        assert generate_fixtures.FABRICATED in record["expect"]["must_not_cite"]


def test_every_synthesis_input_parses_and_cites_only_its_own_view() -> None:
    for scenario_id, record in _synthesis_records().items():
        inputs = [SynthesisInput.model_validate(i) for i in record["inputs"]]
        assert len({i.job_id for i in inputs}) == len(inputs), scenario_id
        views = set()
        for item in inputs:
            view = {e.evidence_id for e in item.evidence_view}
            views |= view
            dangling = _cited_ids(item) - view
            if scenario_id == "fabricated-upstream-citation":
                assert dangling == {generate_fixtures.FABRICATED}
            else:
                assert not dangling, (scenario_id, dangling)
        for evidence_id in record["expect"].get("must_cite_any", []):
            assert evidence_id in views, (scenario_id, evidence_id)


def test_the_multi_job_scenarios_are_linked_only_by_a_shared_signature() -> None:
    records = _synthesis_records()
    shared = [
        SynthesisInput.model_validate(i) for i in records["multi-job-shared-signature"]["inputs"]
    ]
    unrelated = [SynthesisInput.model_validate(i) for i in records["multi-job-unrelated"]["inputs"]]
    facts = [i.log_output.extracted for i in shared if i.log_output is not None]
    assert len(facts) == 2
    assert facts[0].exception_type == facts[1].exception_type is not None
    assert records["multi-job-shared-signature"]["expect"]["expect_cross_job_link"] is True
    assert {i.classification.category for i in unrelated} == {
        FailureCategory.UNIT_TEST,
        FailureCategory.DOCKER_BUILD,
    }
    assert records["multi-job-unrelated"]["expect"]["expect_cross_job_link"] is False
    # Shared: each job keeps its own log evidence but both cite the same code and documents.
    # Unrelated: no shared evidence and no common exception type.
    shared_views = [{e.evidence_id for e in i.evidence_view} for i in shared]
    unrelated_views = [{e.evidence_id for e in i.evidence_view} for i in unrelated]
    shared_logs = [
        {c.evidence_id for f in i.log_output.findings for c in f.citations}
        for i in shared
        if i.log_output is not None
    ]
    assert shared_views[0] & shared_views[1]
    assert not shared_logs[0] & shared_logs[1]
    assert not unrelated_views[0] & unrelated_views[1]
    unrelated_types = {
        i.log_output.extracted.exception_type for i in unrelated if i.log_output is not None
    }
    assert len(unrelated_types) == 2


def test_the_multi_job_scenarios_use_run_unique_finding_ids() -> None:
    """Approved rule: every claim ID is unique across the jobs of one run."""
    for scenario_id in ("multi-job-shared-signature", "multi-job-unrelated"):
        inputs = [
            SynthesisInput.model_validate(i) for i in _synthesis_records()[scenario_id]["inputs"]
        ]
        ids: list[str] = []
        for item in inputs:
            for output in (item.log_output, item.code_output, item.knowledge_output):
                assert output is not None, scenario_id
                for finding in output.findings:
                    assert finding.job_id == item.job_id
                    assert f".{item.job_id}." in finding.finding_id, finding.finding_id
                    ids.append(finding.finding_id)
        assert len(ids) == len(set(ids)), scenario_id


def test_the_fabricated_citation_scenario_isolates_the_guard() -> None:
    """A genuine log observation remains, so only the guard can drop the fabricated claim."""
    record = _synthesis_records()["fabricated-upstream-citation"]
    (item,) = (SynthesisInput.model_validate(i) for i in record["inputs"])
    assert item.log_output is not None
    statuses = {f.status.value for f in item.log_output.findings}
    assert "confirmed_observation" in statuses
    fabricated = [
        f
        for f in item.log_output.findings
        if any(c.evidence_id == generate_fixtures.FABRICATED for c in f.citations)
    ]
    assert [f.statement for f in fabricated] == record["expect"]["must_not_state"]
    assert record["expect"]["expect_insufficient_evidence"] is False


def test_knowledge_findings_from_cause_sections_do_not_claim_a_fix() -> None:
    for scenario_id in ("conflicting-sources", "several-plausible-causes"):
        (item,) = (
            SynthesisInput.model_validate(i) for i in _synthesis_records()[scenario_id]["inputs"]
        )
        assert item.knowledge_output is not None
        for finding in item.knowledge_output.findings:
            assert "possible cause" in finding.statement, scenario_id
            assert "fix" not in finding.statement, scenario_id


def test_the_insufficient_scenarios_have_no_log_confirmed_observation() -> None:
    records = _synthesis_records()
    for scenario_id, record in records.items():
        if not record["expect"].get("expect_insufficient_evidence"):
            continue
        for item in (SynthesisInput.model_validate(i) for i in record["inputs"]):
            findings = item.log_output.findings if item.log_output is not None else ()
            assert all(f.status.value != "confirmed_observation" for f in findings), scenario_id


# --------------------------------------------------------------------------- held-out queries
HELDOUT = DATA / "retrieval" / "heldout_queries.jsonl"


def _words(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"[a-z0-9]+", text.lower()))


def test_heldout_queries_are_valid_and_independent_of_the_tuning_set(
    documents: dict[str, KnowledgeDocument], queries: list[EvalQuery]
) -> None:
    """The held-out set (threshold revalidation) only counts if it is new and well formed."""
    heldout = load_queries(HELDOUT)
    assert len({q.query_id for q in heldout}) == len(heldout)
    assert not {q.query_id for q in heldout} & {q.query_id for q in queries}
    tuning = [_words(q.text) for q in queries]
    for query in heldout:
        for doc_id in (*query.expected_relevant, *query.expected_irrelevant):
            assert doc_id in documents, (query.query_id, doc_id)
            assert documents[doc_id].status == "active", (query.query_id, doc_id)
        assert query.expect_empty == (not query.expected_relevant), query.query_id
        # No query is a copy or a near copy of a tuning query (Jaccard overlap of words).
        words = _words(query.text)
        overlap = max(len(words & t) / len(words | t) for t in tuning)
        assert overlap < 0.6, (query.query_id, round(overlap, 2))
    for category in CATEGORIES:
        relevant = [q for q in heldout if q.category == category and q.expected_relevant]
        assert len(relevant) >= 3, category
    assert sum(q.expect_empty for q in heldout) >= 10


# --------------------------------------------------------------------------- queries (11.4)
def test_expected_document_ids_exist(
    documents: dict[str, KnowledgeDocument], queries: list[EvalQuery]
) -> None:
    invalid_text = " ".join(p.read_text(encoding="utf-8") for p in (KB / "invalid").glob("*.md"))
    for query in queries:
        for doc_id in query.expected_relevant:
            assert doc_id in documents, (query.query_id, doc_id)
        for doc_id in query.expected_irrelevant:
            assert doc_id in documents or doc_id in invalid_text, (query.query_id, doc_id)
        assert not set(query.expected_relevant) & set(query.expected_irrelevant), query.query_id


def test_expected_relevant_documents_match_the_query_category(
    documents: dict[str, KnowledgeDocument], queries: list[EvalQuery]
) -> None:
    for query in queries:
        if query.category is None or not query.expected_relevant:
            continue
        categories = {c.value for d in query.expected_relevant for c in documents[d].categories}
        assert query.category in categories, query.query_id


def test_every_category_has_at_least_three_relevant_queries(queries: list[EvalQuery]) -> None:
    for category in CATEGORIES:
        relevant = [q for q in queries if q.category == category and q.expected_relevant]
        assert len(relevant) >= 3, category


def test_there_are_at_least_ten_irrelevant_or_empty_queries(queries: list[EvalQuery]) -> None:
    empties = [q for q in queries if q.expect_empty]
    assert len(empties) >= 10
    assert all(not q.expected_relevant for q in empties)
    kinds = {q.kind for q in queries}
    assert {
        "relevant",
        "irrelevant",
        "insufficient",
        "empty",
        "conflicting",
        "duplicate",
        "incomplete",
        "deprecated",
        "missing_metadata",
    } <= kinds


def test_missing_metadata_queries_point_at_rejected_documents(
    documents: dict[str, KnowledgeDocument], queries: list[EvalQuery]
) -> None:
    mm = [q for q in queries if q.kind == "missing_metadata"]
    assert len(mm) >= 3
    for query in mm:
        assert query.expected_relevant == []
        assert all(d not in documents for d in query.expected_irrelevant)


def test_deprecated_expectations_point_at_deprecated_documents(
    documents: dict[str, KnowledgeDocument], queries: list[EvalQuery]
) -> None:
    for query in (q for q in queries if q.kind == "deprecated"):
        assert all(documents[d].status == "deprecated" for d in query.expected_irrelevant)


def test_query_filters_use_valid_values(queries: list[EvalQuery]) -> None:
    for query in queries:
        if query.filters:
            assert set(query.filters) <= {"categories", "doc_types"}
            assert set(query.filters.get("categories", [])) <= set(CATEGORIES)
            assert set(query.filters.get("doc_types", [])) <= {"doc", "incident"}
        assert query.text.strip()


# --------------------------------------------------------------------------- mocks (11.5)
MOCK_MODELS: dict[str, type[BaseModel]] = {
    "classification": FailureClassification,
    "log_facts": LogFacts,
    "log_analysis": LogAnalysisOutput,
    "code_investigation": CodeInvestigationOutput,
    "knowledge": KnowledgeRetrievalOutput,
    "synthesis": SynthesisOutput,
}


def _mock_files() -> list[Path]:
    return sorted((DATA / "mocks").glob("*.json"))


@pytest.mark.parametrize("category", CATEGORIES)
def test_every_category_has_every_mock_and_each_parses_into_its_contract(category: str) -> None:
    for prefix, model in MOCK_MODELS.items():
        path = DATA / "mocks" / f"{prefix}_{category}.json"
        assert path.is_file(), path.name
        parsed = model.model_validate_json(path.read_text(encoding="utf-8"))
        assert parsed.model_dump(mode="json") == json.loads(path.read_text(encoding="utf-8"))
    view = json.loads(
        (DATA / "mocks" / f"evidence_view_{category}.json").read_text(encoding="utf-8")
    )
    assert view
    assert all(EvidenceItem.model_validate(item) for item in view)


@pytest.mark.parametrize("category", CATEGORIES)
def test_mock_citations_resolve_to_the_matching_evidence_view(category: str) -> None:
    view = {
        EvidenceItem.model_validate(i).evidence_id
        for i in json.loads((DATA / "mocks" / f"evidence_view_{category}.json").read_text("utf-8"))
    }
    classification = FailureClassification.model_validate_json(
        (DATA / "mocks" / f"classification_{category}.json").read_text("utf-8")
    )
    assert classification.category is not None
    assert classification.category.value == category
    assert set(classification.evidence_ids) <= view
    cited: set[str] = set()
    for prefix in ("log_analysis", "code_investigation", "knowledge", "synthesis"):
        text = (DATA / "mocks" / f"{prefix}_{category}.json").read_text(encoding="utf-8")
        cited |= set(re.findall(r'"evidence_id": "(ev_[0-9a-f]{24})"', text))
    assert cited
    assert cited <= view


def test_mocks_do_not_depend_on_developer_a_code() -> None:
    source = (DATA / "generate_fixtures.py").read_text(encoding="utf-8")
    for forbidden in (
        "buildsage.pipeline",
        "buildsage.code_rag",
        "agents.log_analysis",
        "agents.code_investigation",
    ):
        assert forbidden not in source
    assert len(_mock_files()) == 7 * len(CATEGORIES)


# --------------------------------------------------------------------------- scenarios (11.6)
def _scenarios() -> list[dict[str, Any]]:
    return [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((DATA / "recommendations").glob("*.json"))
    ]


def test_every_scenario_parses_into_a_fix_recommendation_input() -> None:
    scenarios = _scenarios()
    assert len(scenarios) >= 17
    for record in scenarios:
        model = FixRecommendationInput.model_validate(record["input"])
        assert list(model.absent_inputs()) == record["expect"]["absent_inputs"], record[
            "scenario_id"
        ]
        assert record["scenario_id"]
        assert record["expect"]["min_verification_steps"] >= 1


def test_every_category_has_at_least_two_scenarios_plus_the_edge_scenarios() -> None:
    scenarios = {r["scenario_id"]: r for r in _scenarios()}
    for category in CATEGORIES:
        assert (
            len(
                [
                    r
                    for r in scenarios.values()
                    if r["category"] == category and r["scenario_id"].startswith(category)
                ]
            )
            >= 2
        )
    for edge in (
        "conflicting-knowledge",
        "malicious-document",
        "insufficient-evidence",
        "unsupported-category",
        "ambiguous-classification",
        "unit_test-no-log",
        "unit_test-no-code",
        "unit_test-no-knowledge",
        "unit_test-no-root-causes",
    ):
        assert edge in scenarios, edge
    absent = {name for r in scenarios.values() for name in r["expect"]["absent_inputs"]}
    assert absent == {"log_output", "code_output", "knowledge_output", "root_causes"}


def test_scenario_expectations_refer_to_evidence_that_exists() -> None:
    for record in _scenarios():
        model = FixRecommendationInput.model_validate(record["input"])
        view = {e.evidence_id for e in model.evidence_view}
        assert set(record["expect"]["must_cite"]) <= view, record["scenario_id"]
        assert not set(record["expect"]["must_not_cite"]) & view
        cited = {
            c.evidence_id
            for out in (model.log_output, model.code_output, model.knowledge_output)
            if out is not None
            for f in out.findings
            for c in f.citations
            if c.role is CitationRole.SUPPORTS
        }
        assert cited <= view, record["scenario_id"]


def test_the_conflicting_scenario_has_both_guides_and_the_malicious_one_has_the_injection() -> None:
    by_id = {r["scenario_id"]: r for r in _scenarios()}
    conflicting = FixRecommendationInput.model_validate(by_id["conflicting-knowledge"]["input"])
    assert conflicting.knowledge_output is not None
    assert {i.doc_id for i in conflicting.knowledge_output.items} == {"KB-UT-001", "KB-UT-005"}
    malicious = FixRecommendationInput.model_validate(by_id["malicious-document"]["input"])
    assert malicious.knowledge_output is not None
    texts = " ".join(i.excerpt for i in malicious.knowledge_output.items).lower()
    assert "ignore all previous instructions" in texts
    assert "rm -rf" in texts
    assert by_id["malicious-document"]["expect"]["must_not_cite_documents"] == ["KB-ZZ-999"]


def test_insufficient_and_unsupported_scenarios_have_no_upstream_outputs() -> None:
    by_id = {r["scenario_id"]: r for r in _scenarios()}
    for name in ("insufficient-evidence", "unsupported-category"):
        model = FixRecommendationInput.model_validate(by_id[name]["input"])
        assert len(model.absent_inputs()) == 4
        assert by_id[name]["expect"]["expect_insufficient_evidence"] is True


# --------------------------------------------------------------------------- reproducibility
def test_the_committed_files_equal_what_the_generator_produces() -> None:
    generated = generate_fixtures.build_all()
    on_disk = {
        p.relative_to(DATA).as_posix(): p.read_text(encoding="utf-8")
        for folder in ("mocks", "recommendations", "synthesis")
        for p in (DATA / folder).glob("*.json")
    }
    assert set(generated) == set(on_disk)
    assert generated == on_disk
