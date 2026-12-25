"""
Ticket 29: Component 3's session history per child, labels only.

Every trigger the educator receives is stored with what was done with it (started, waited or merged, ticket 28's
gate), and every finished session is the existing comp3_sessions row. No conversation text is ever stored, and
nothing here reaches a model prompt (ADR 0004).
"""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from sqlalchemy import create_engine, inspect, text

from db import InvalidRecordError, configure, get_engine, init_db
from db.comp3 import (CONTENT_TYPES, RISK_CATEGORIES, SOURCE_COMPONENTS, Comp3Trigger, get_triggers_for_child, had_finished_session_in_category, save_comp3_trigger,
                      save_comp3_output)

T0 = datetime(2026, 12, 20, 16, 0, tzinfo=timezone.utc)


def trigger(**overrides):
    data = {
        "child_id": "device-child-01",
        "session_id": "sess-001",
        "timestamp": T0.isoformat(),
        "source_component": "component1_screen_monitoring",
        "risk_category": "violence",
        "confidence_score": 0.72,
        "action": "started",
    }
    data.update(overrides)
    return data


def session(session_id="sess-001", at=T0, **overrides):
    data = {
        "session_id": session_id,
        "timestamp": at.isoformat(),
        "risk_level": "moderate",
        "emotional_state": "calm",
        "self_regulation_shown": False,
        "escalation_flag": False,
        "dialogue_turns": 3,
        "dialogue_summary": "5 turns; risk_category=violence",
        "child_id": "device-child-01",
    }
    data.update(overrides)
    return data


def finished(session_id, at, category="violence", child_id="device-child-01"):
    """A trigger that started a session, and the session's record."""
    save_comp3_trigger(trigger(session_id=session_id, timestamp=at.isoformat(), risk_category=category,
                           child_id=child_id))
    save_comp3_output(session(session_id, at, child_id=child_id))


# -- the trigger record ----------------------------------------------------------------------

def test_a_trigger_is_stored_with_its_labels_and_read_back_per_child_oldest_first(temp_db):
    save_comp3_trigger(trigger(session_id="sess-002", timestamp=(T0 + timedelta(minutes=5)).isoformat(),
                           source_component="component2_hate_speech_detection", risk_category="hate_speech",
                           confidence_score=0.4, action="waited"))
    save_comp3_trigger(trigger())
    save_comp3_trigger(trigger(child_id="another-child", session_id="sess-003"))

    got = get_triggers_for_child("device-child-01")
    assert [(t["session_id"], t["action"]) for t in got] == [("sess-001", "started"), ("sess-002", "waited")]
    assert got[0] | {"id": None, "received_at": None} == {
        "id": None, "received_at": None, "child_id": "device-child-01", "session_id": "sess-001",
        "timestamp": "2026-12-20T16:00:00+00:00", "source_component": "component1_screen_monitoring",
        "risk_category": "violence", "content_type": None, "confidence_score": 0.72, "action": "started"}


def test_a_waiting_trigger_may_have_no_session_yet(temp_db):
    save_comp3_trigger(trigger(session_id=None, action="waited"))
    assert get_triggers_for_child("device-child-01")[0]["session_id"] is None


@pytest.mark.parametrize("overrides", [
    {"action": "ignored"},
    {"risk_category": "spam"},
    {"source_component": "component9"},
    {"confidence_score": 1.2},
    {"confidence_score": -0.1},
    {"content_type": "hologram"},
    {"received_at": "2026-12-20T16:00:00"},    # no offset
    {"child_id": ""},
    {"timestamp": "2026-12-20T16:00:00"},      # no offset
])
def test_a_trigger_outside_the_labels_is_rejected_and_nothing_is_written(temp_db, overrides):
    with pytest.raises(InvalidRecordError):
        save_comp3_trigger(trigger(**overrides))
    assert get_triggers_for_child("device-child-01") == []


def test_the_allowed_sources_and_categories_are_the_two_inbound_contracts():
    contracts = Path(__file__).resolve().parents[1] / "docs" / "interface-contracts"
    schemas = [json.loads((contracts / f"{name}.schema.json").read_text(encoding="utf-8"))
               for name in ("comp1_to_comp3", "comp2_to_comp3")]
    assert set(SOURCE_COMPONENTS) == {s["properties"]["source_component"]["const"] for s in schemas}
    assert set(RISK_CATEGORIES) == {c for s in schemas for c in s["properties"]["risk_category"]["enum"]}


# -- labels only -----------------------------------------------------------------------------

def test_the_trigger_table_has_label_columns_only(temp_db):
    columns = {c["name"] for c in inspect(temp_db).get_columns(Comp3Trigger.__tablename__)}
    assert columns == {"id", "child_id", "session_id", "timestamp", "source_component", "risk_category",
                       "content_type", "confidence_score", "action", "received_at"}


def test_the_allowed_content_types_are_the_two_inbound_contracts():
    contracts = Path(__file__).resolve().parents[1] / "docs" / "interface-contracts"
    schemas = [json.loads((contracts / f"{name}.schema.json").read_text(encoding="utf-8"))
               for name in ("comp1_to_comp3", "comp2_to_comp3")]
    assert set(CONTENT_TYPES) == {c for s in schemas for c in s["properties"]["content_type"]["enum"]}


def test_a_trigger_table_from_ticket_29_gains_content_type_and_keeps_its_rows(tmp_path):
    url = f"sqlite:///{tmp_path / 'old.db'}"
    engine = create_engine(url)
    with engine.begin() as conn:       # comp3_triggers as ticket 29 created it
        conn.execute(text(
            "CREATE TABLE comp3_triggers (id INTEGER PRIMARY KEY, child_id VARCHAR(64), session_id VARCHAR(128), "
            "timestamp DATETIME, source_component VARCHAR(64), risk_category VARCHAR(32), confidence_score FLOAT, "
            "action VARCHAR(16), received_at DATETIME)"))
        conn.execute(text(
            "INSERT INTO comp3_triggers VALUES (1, 'device-child-01', 'sess-001', '2026-12-20 16:00:00', "
            "'component1_screen_monitoring', 'violence', 0.72, 'started', '2026-12-20 16:00:01')"))
    engine.dispose()
    init_db(url)
    save_comp3_trigger(trigger(session_id="sess-002", content_type="video_frame"))
    got = get_triggers_for_child("device-child-01")
    assert [(t["session_id"], t["content_type"]) for t in got] == [("sess-001", None), ("sess-002", "video_frame")]
    get_engine().dispose()


def test_text_in_a_trigger_is_dropped_not_stored(temp_db):
    # Component 1's context_metadata may carry on-screen text; Component 2's carries the message's labels.
    save_comp3_trigger(trigger(content_type="on_screen_text",
                           context_metadata={"app_or_window": "chat", "text": "you are so stupid"}))
    stored = get_triggers_for_child("device-child-01")[0]
    assert "you are so stupid" not in repr(stored) and "chat" not in repr(stored)


# -- a repeat: an earlier finished session like this one -----------------------------------------

def test_a_finished_session_of_the_same_child_and_category_within_the_window_is_a_repeat(temp_db):
    finished("sess-001", T0)
    assert had_finished_session_in_category("device-child-01", "violence", since=T0 - timedelta(days=1),
                            until=T0 + timedelta(days=1))


@pytest.mark.parametrize("child_id, category, since", [
    ("another-child", "violence", T0 - timedelta(days=1)),        # another child
    ("device-child-01", "hate_speech", T0 - timedelta(days=1)),   # another category
    ("device-child-01", "violence", T0 + timedelta(seconds=1)),   # before the window
])
def test_another_child_another_category_or_an_older_session_is_not_a_repeat(temp_db, child_id, category, since):
    finished("sess-001", T0)
    assert not had_finished_session_in_category(child_id, category, since=since, until=T0 + timedelta(days=1))


def test_a_session_after_the_window_does_not_count(temp_db):
    finished("sess-001", T0)
    assert not had_finished_session_in_category("device-child-01", "violence", since=T0 - timedelta(days=1), until=T0)


def test_a_trigger_whose_session_never_finished_is_not_a_repeat(temp_db):
    save_comp3_trigger(trigger())                                    # started, but no record was saved
    save_comp3_trigger(trigger(session_id=None, action="waited"))
    assert not had_finished_session_in_category("device-child-01", "violence", since=T0 - timedelta(days=1),
                                until=T0 + timedelta(days=1))


# -- the shared database -----------------------------------------------------------------------

def test_the_history_survives_a_restart(tmp_path):
    url = f"sqlite:///{tmp_path / 'history.db'}"
    init_db(url)
    finished("sess-001", T0)
    configure(url)                      # a new engine on the same file, as after a restart
    init_db()                           # safe to re-run
    assert [t["session_id"] for t in get_triggers_for_child("device-child-01")] == ["sess-001"]
    assert had_finished_session_in_category("device-child-01", "violence", since=T0 - timedelta(days=1),
                            until=T0 + timedelta(days=1))
    get_engine().dispose()              # release the file before tmp_path is removed
