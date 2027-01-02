"""Tests of the optional log evidence view of ``CodeInvestigationInput`` (schema 1.2)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from buildsage.contracts.agents import CodeInvestigationInput
from buildsage.contracts.testing import factories as f


def test_view_defaults_to_empty_and_legacy_data_still_validates() -> None:
    payload = f.make_code_investigation_input()
    assert payload.evidence_view == ()
    legacy = payload.model_dump(mode="json", exclude={"evidence_view"})
    assert CodeInvestigationInput.model_validate(legacy) == payload


def test_valid_log_view_round_trips_through_json() -> None:
    payload = f.make_code_investigation_input(evidence_view=f.make_log_evidence_view())
    assert len(payload.evidence_view) == 1
    assert CodeInvestigationInput.model_validate_json(payload.model_dump_json()) == payload


def test_non_log_item_is_rejected() -> None:
    with pytest.raises(ValidationError, match="log evidence only"):
        f.make_code_investigation_input(evidence_view=(f.code_evidence_item(),))


def test_duplicate_ids_are_rejected() -> None:
    item = f.log_evidence_item()
    with pytest.raises(ValidationError, match="duplicate evidence_id"):
        f.make_code_investigation_input(evidence_view=(item, item))
