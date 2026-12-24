"""
Ticket 29: the live pipeline keeps Component 3's session history (labels only) and opens a repeat
session with the fixed repeat line. The model is always offline here, so every line is a fallback.
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import String, Text, select

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import db                                                                              # noqa: E402
from db.comp3 import Comp3Session, Comp3Trigger, get_sessions_for_child, get_triggers_for_child  # noqa: E402
from component3_socratic_educator.src import config                                    # noqa: E402
from component3_socratic_educator.src.grammar_decoder import REPEAT_OPENER             # noqa: E402
from component3_socratic_educator.src.schemas import RiskCategory, TriggerPayload      # noqa: E402
from integration.comp3_to_comp4 import DEVICE_CHILD_ID                                 # noqa: E402
from integration.end_to_end_pipeline import offline_model, run_session                 # noqa: E402

# Distinctive replies, so the text check below cannot pass by accident.
REPLIES = ["I was watching a clip my cousin sent", "idk", "it made me feel weird inside", "zebra crossing"]


@pytest.fixture
def history_db(tmp_path):
    engine = db.init_db(f"sqlite:///{tmp_path / 'history.db'}")
    yield engine
    engine.dispose()


def trigger(category=RiskCategory.VIOLENCE, at=None, confidence=0.6):
    source = ("component1_screen_monitoring" if category in (RiskCategory.VIOLENCE, RiskCategory.EXPLICIT_VISUAL)
              else "component2_hate_speech_detection")
    t = TriggerPayload.new(source_component=source,
                           content_type="video_frame" if source.startswith("component1") else "text_message",
                           risk_category=category, confidence_score=confidence, app_or_window="browser")
    if at is not None:
        t.timestamp = at.isoformat()
    return t


def session(t, child_id=DEVICE_CHILD_ID, store_history=True):
    replies = iter(REPLIES)
    return run_session(t, lambda _p: next(replies, "ok"), model_call=offline_model, child_id=child_id,
                       store_history=store_history)


def opening(log):
    return log["turns"][0]["system_text"]


def test_the_live_pipeline_stores_the_trigger_and_the_finished_session(history_db):
    t = trigger()
    log = session(t)
    [stored] = get_triggers_for_child(DEVICE_CHILD_ID)
    assert (stored["session_id"], stored["action"], stored["risk_category"], stored["source_component"],
            stored["confidence_score"]) == (t.session_id, "started", "violence", t.source_component, 0.6)
    [record] = get_sessions_for_child(DEVICE_CHILD_ID)
    assert record["session_id"] == t.session_id == log["record"]["session_id"]
    assert log["repeat"] is False


def test_a_run_without_history_writes_nothing(history_db):
    session(trigger(), store_history=False)
    assert get_triggers_for_child(DEVICE_CHILD_ID) == [] and get_sessions_for_child(DEVICE_CHILD_ID) == []


def test_the_second_session_of_a_category_opens_with_the_repeat_line(history_db):
    first = session(trigger())
    second = session(trigger(at=datetime.fromisoformat(first["record"]["timestamp"]) + timedelta(hours=1)))
    assert not opening(first).startswith(REPEAT_OPENER)
    assert opening(second).startswith(f"{REPEAT_OPENER} ") and second["repeat"] is True
    # Only the opening changes: the rest of the session is the same.
    assert [t["system_text"] for t in second["turns"][1:]] == [t["system_text"] for t in first["turns"][1:]]


def test_another_category_or_another_child_is_not_a_repeat(history_db):
    first = session(trigger())
    later = datetime.fromisoformat(first["record"]["timestamp"]) + timedelta(hours=1)
    assert session(trigger(RiskCategory.HATE_SPEECH, at=later))["repeat"] is False
    assert session(trigger(at=later), child_id="another-device-child")["repeat"] is False


def test_a_session_older_than_the_window_is_not_a_repeat(history_db):
    assert config.REPEAT_WINDOW_DAYS == 30          # a project choice, like ADR 0009's thresholds
    first = session(trigger())
    later = datetime.fromisoformat(first["record"]["timestamp"]) + timedelta(days=config.REPEAT_WINDOW_DAYS, hours=1)
    assert session(trigger(at=later))["repeat"] is False


def test_a_session_just_inside_the_window_is_a_repeat(history_db):
    first = session(trigger())
    later = datetime.fromisoformat(first["record"]["timestamp"]) + timedelta(days=config.REPEAT_WINDOW_DAYS - 1)
    assert session(trigger(at=later))["repeat"] is True


def test_a_trigger_that_breaks_its_contract_is_not_recorded(history_db):
    t = trigger()
    t.content_type = "hologram"
    with pytest.raises(Exception):
        session(t)
    assert get_triggers_for_child(DEVICE_CHILD_ID) == [] and get_sessions_for_child(DEVICE_CHILD_ID) == []


def test_no_child_reply_or_educator_line_is_stored(history_db):
    first = session(trigger())
    second = session(trigger(at=datetime.fromisoformat(first["record"]["timestamp"]) + timedelta(hours=1)))
    said = {t["child_response"] for log in (first, second) for t in log["turns"] if t["child_response"]}
    said |= {t["system_text"] for log in (first, second) for t in log["turns"]}
    said = {text for text in said | {REPEAT_OPENER} if len(text) >= 5}   # "ok" could match by chance
    with db.session_scope() as s:
        stored = [getattr(row, c.name) for table in (Comp3Trigger, Comp3Session)
                  for row in s.scalars(select(table)) for c in table.__table__.columns
                  if isinstance(c.type, (String, Text))]
    cells = [v for v in stored if isinstance(v, str)]
    assert cells and not [(text, cell) for text in said for cell in cells if text in cell]
