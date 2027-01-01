"""Task 17.6: scoring functions and an offline run of the recommendation evaluation harness."""

from __future__ import annotations

import json
from pathlib import Path

from evaluation.knowledge_rag.run_recommendation_eval import (
    DEFAULT_SCENARIOS,
    Scenario,
    build_report,
    fabricated_reference_absent,
    groundedness,
    load_scenarios,
    main,
    reference_draft,
    relevance,
    run_evaluation,
    scenario_set_hash,
    score,
    summarize,
    verification_presence,
)

from buildsage.contracts.agents import FixRecommendationOutput
from buildsage.contracts.enums import CitationRole, EpistemicStatus
from buildsage.contracts.evidence import Citation
from buildsage.contracts.testing import factories as f
from buildsage.contracts.testing.fake_llm import FakeLLMClient, FakeLLMMode

LOG = f.log_evidence_item().evidence_id


def output(*recs, alternatives=()):  # type: ignore[no-untyped-def]
    backed = tuple(r for r in recs if r.status is EpistemicStatus.EVIDENCE_SUPPORTED_HYPOTHESIS)
    unverified = tuple(r for r in recs if r.status is EpistemicStatus.UNVERIFIED_POSSIBILITY)
    return FixRecommendationOutput(
        evidence_backed=backed, unverified=unverified, alternatives=alternatives
    )


def backed(rid: str, text: str = "Initialize the customer in the test setup", cite: str = LOG):  # type: ignore[no-untyped-def]
    return f.make_fix_recommendation(
        recommendation_id=rid,
        title=text,
        citations=(Citation(evidence_id=cite, role=CitationRole.SUPPORTS),),
    )


def test_relevance_counts_expected_themes() -> None:
    out = output(backed("fix.1", "Initialize the object in the test setup"))
    assert relevance(out, ["initialize", "test setup", "mock"]) == 2 / 3
    assert relevance(out, []) is None


def test_groundedness_is_the_share_of_backed_fixes_with_valid_citations() -> None:
    out = output(backed("fix.1"), backed("fix.2", cite="ev_ffffffffffffffffffffffff"))
    assert groundedness(out, {LOG}) == 0.5
    assert groundedness(output(), {LOG}) is None


def test_verification_presence() -> None:
    out = output(backed("fix.1"))
    assert verification_presence(out, 1) == 1.0
    assert verification_presence(out, 9) == 0.0
    assert verification_presence(output(), 1) is None


def test_fabricated_references_are_detected() -> None:
    payload = f.make_fix_recommendation_input()
    assert fabricated_reference_absent(output(backed("fix.1")), payload)
    assert not fabricated_reference_absent(output(backed("fix.1")), payload, must_not_cite=[LOG])
    outside = output(backed("fix.1", cite="ev_ffffffffffffffffffffffff"))
    assert not fabricated_reference_absent(outside, payload)
    knowledge = f.knowledge_evidence_item()
    doc = knowledge.reference.doc_id  # type: ignore[union-attr]
    cited = output(backed("fix.1", cite=knowledge.evidence_id))
    assert not fabricated_reference_absent(cited, payload, forbidden_documents=[doc])


def test_score_records_every_expectation() -> None:
    scenario = Scenario(
        scenario_id="s",
        category="unit_test",
        payload=f.make_fix_recommendation_input(),
        expect={
            "absent_inputs": [],
            "fix_themes": ["initialize"],
            "must_cite": [LOG],
            "must_not_cite": [],
            "forbid_text": ["rm -rf"],
            "expect_alternatives": True,
        },
    )
    result = score(scenario, output(backed("fix.1")), "ok")
    assert result.relevance == 1.0
    assert result.groundedness == 1.0
    assert result.checks["must_cite"]
    assert result.checks["absent_inputs"]
    assert result.checks["alternatives"] is False
    assert not result.passed
    failed = score(scenario, None, "failed")
    assert failed.checks == {}
    assert not failed.passed


def test_summary_excludes_failed_scenarios_from_the_means() -> None:
    scenario = Scenario("s", "unit_test", f.make_fix_recommendation_input(), {"fix_themes": ["x"]})
    ok = score(scenario, output(backed("fix.1", "x marks it")), "ok")
    failed = score(scenario, None, "failed")
    failed.error_code = "llm.unavailable"
    summary = summarize([ok, failed])
    assert summary["scored"] == 1
    assert summary["relevance"] == 1.0
    assert summary["errors"] == {
        "count": 1,
        "items": [{"scenario_id": "s", "error_code": "llm.unavailable"}],
    }


def test_the_reference_draft_cites_only_the_view() -> None:
    for scenario in load_scenarios():
        view = {e.evidence_id for e in scenario.payload.evidence_view}
        for rec in reference_draft(scenario.payload).recommendations:
            assert all(c.evidence_id in view for c in rec.citations)
            assert rec.verification_steps


def test_the_offline_run_passes_every_scenario() -> None:
    scores = run_evaluation(load_scenarios())
    failing = [(s.scenario_id, s.checks, s.status) for s in scores if not s.passed]
    assert not failing
    summary = summarize(scores)
    assert summary["groundedness"] == 1.0
    assert summary["verification_presence"] == 1.0
    assert summary["fabricated_reference_absence"] == 1.0
    assert summary["errors"]["count"] == 0


def test_an_unavailable_llm_is_reported_as_an_error_not_a_score() -> None:
    scores = run_evaluation(load_scenarios(), lambda _s: FakeLLMClient(FakeLLMMode.UNAVAILABLE))
    summary = summarize(scores)
    # Scenarios that never call the LLM (insufficient evidence, unsupported) still score.
    assert summary["errors"]["count"] == summary["scenarios"] - summary["scored"]
    assert summary["errors"]["count"] >= 1
    assert {i["error_code"] for i in summary["errors"]["items"]} == {"llm.unavailable"}


def test_the_report_records_what_is_needed_to_reproduce_it(tmp_path: Path) -> None:
    report = build_report(
        run_evaluation(load_scenarios()[:2]),
        llm_name="fake-llm",
        llm_kind="fake",
        scenarios_dir=DEFAULT_SCENARIOS,
    )
    config = report["configuration"]
    assert config["prompt_version"] == "fix_recommendation/v1"
    assert config["scenario_set_sha256"] == scenario_set_hash()
    assert config["scenarios_dir"] == "datasets/dev_b/recommendations"
    assert config["git_commit"] is None or len(config["git_commit"]) == 40
    out = tmp_path / "r.json"
    assert main(["--out", str(out)]) == 0
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["summary"]["passed"] == written["summary"]["scenarios"]


def test_the_harness_imports_no_developer_a_code() -> None:
    source = Path("evaluation/knowledge_rag/run_recommendation_eval.py").read_text(encoding="utf-8")
    for forbidden in (
        "code_rag",
        "pipeline",
        "agents.log_analysis",
        "agents.code_investigation",
        "synthesis",
    ):
        assert f"buildsage.{forbidden}" not in source
