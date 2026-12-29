"""
Schema validation of Component 3's outbound record (comp3_to_comp4.schema.json).
Run with: pytest component3_socratic_educator/tests -v
"""
import json
import sys
from pathlib import Path

import jsonschema
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from component3_socratic_educator.src.schemas import EmotionalState, EvaluateOutput, RiskLevel, _validate_against_schema

CONTRACTS = Path(__file__).resolve().parents[2] / "docs" / "interface-contracts"
SCHEMA = "comp3_to_comp4.schema.json"
URGENT_REASONS = ("none", "self_harm", "harm_to_others", "acute_distress")


def _record(timestamp):
    return EvaluateOutput(session_id="S-1", risk_level=RiskLevel.LOW, emotional_state=EmotionalState.CALM,
                          self_regulation_shown=False, escalation_flag=False, dialogue_turns=1, timestamp=timestamp)


def test_a_record_with_an_iso_timestamp_validates():
    _record("2026-10-08T16:00:00+00:00").validate()


@pytest.mark.parametrize("timestamp", ["yesterday", "2026-10-08", "08/10/2026 16:00"])
def test_a_timestamp_that_is_not_a_date_time_is_rejected(timestamp):
    # 8 Oct finding: without a format checker jsonschema ignores "format": "date-time",
    # and Component 4 then fails parsing the timestamp. The check also needs the
    # rfc3339-validator package; without it this test fails instead of passing silently.
    with pytest.raises(jsonschema.ValidationError):
        _record(timestamp).validate()


def _contract_record(**fields):
    """A record as Component 4 receives it."""
    return {"session_id": "S-1", "timestamp": "2026-12-29T10:00:00+00:00", "risk_level": "moderate",
            "emotional_state": "distressed", "self_regulation_shown": False, "escalation_flag": True,
            "dialogue_turns": 3, **fields}


@pytest.mark.parametrize("reason", URGENT_REASONS)
def test_a_record_with_an_urgent_reason_validates(reason):
    _validate_against_schema(_contract_record(urgent_reason=reason), SCHEMA)


def test_a_record_without_an_urgent_reason_still_validates():
    # Every record from before the field, such as the 6 Oct and 28 Dec datasets: its urgency is unknown.
    _validate_against_schema(_contract_record(), SCHEMA)


@pytest.mark.parametrize("reason", ["", "suicide", "SELF_HARM", "urgent", None, True])
def test_an_unknown_urgent_reason_is_rejected(reason):
    with pytest.raises(jsonschema.ValidationError):
        _validate_against_schema(_contract_record(urgent_reason=reason), SCHEMA)


def test_the_example_records_are_valid_and_cover_every_reason_and_a_missing_one():
    records = json.loads((CONTRACTS / "comp3_to_comp4.examples.json").read_text(encoding="utf-8"))["records"]
    for record in records:
        _validate_against_schema(record, SCHEMA)
    assert {record.get("urgent_reason", "missing") for record in records} == {*URGENT_REASONS, "missing"}
    # The contract's promise: a reason other than none only on an escalated session.
    assert all(record["escalation_flag"] for record in records if record.get("urgent_reason", "none") != "none")
    # "none" on an escalated session (a mild escalation) and on one that is not escalated.
    assert {record["escalation_flag"] for record in records if record.get("urgent_reason") == "none"} == {True, False}


def test_component3s_copy_of_the_schema_matches_the_shared_contract():
    copy = Path(__file__).resolve().parents[1] / SCHEMA
    assert json.loads(copy.read_text(encoding="utf-8")) == json.loads((CONTRACTS / SCHEMA).read_text(encoding="utf-8"))
