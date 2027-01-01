"""Property 22: Fix recommendation with absent inputs (task 17.4).

Feature: buildsage-requirements, Property 22: Fix recommendation with absent inputs

For any subset of absent optional inputs (log output, code output, knowledge output, root causes),
the agent returns a valid output whose ``missing_inputs`` equals the absent set, whatever the LLM
does.
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from buildsage.contracts.agents import AgentOutput, FixRecommendationOutput
from buildsage.contracts.enums import AgentStatus
from buildsage.contracts.testing import factories as f
from buildsage.contracts.testing.fake_llm import FakeLLMClient, FakeLLMMode
from tests.agents.fix_recommendation.conftest import make_agent, wrap
from tests.agents.fix_recommendation.strategies import absent_sets, drafts


@settings(max_examples=120)
@given(absent=absent_sets, mode=st.sampled_from(FakeLLMMode), data=st.data())
def test_missing_inputs_equals_the_absent_set(
    absent: tuple[str, ...], mode: FakeLLMMode, data: st.DataObject
) -> None:
    payload = f.make_fix_recommendation_input(absent=absent)  # type: ignore[arg-type]
    draft = data.draw(drafts(payload))
    out = make_agent(FakeLLMClient(mode, response=draft)).run(wrap(payload))

    revalidated = AgentOutput[FixRecommendationOutput].model_validate_json(out.model_dump_json())
    assert revalidated == out
    assert out.status in {AgentStatus.OK, AgentStatus.FAILED}
    assert out.missing_inputs == absent
    if out.status is AgentStatus.FAILED:
        assert out.error is not None
        assert out.payload is None
        assert mode in {
            FakeLLMMode.UNAVAILABLE,
            FakeLLMMode.TIMEOUT,
            FakeLLMMode.INVALID_JSON,
            FakeLLMMode.SCHEMA_VIOLATION,
        }
    else:
        assert out.payload is not None
        assert out.payload.missing_inputs == absent
