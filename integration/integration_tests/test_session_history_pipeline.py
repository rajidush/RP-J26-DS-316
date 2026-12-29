"""
Ticket 29: the live pipeline keeps Component 3's session history (labels only) and opens a repeat
session with the fixed repeat line. Ticket 28: the live pipeline hands every trigger to Component 3's
gate, not to the controller. The model is always offline here, so every line is a fallback.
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
from component3_socratic_educator.src.trigger_gate import TriggerGate                 # noqa: E402
from integration.end_to_end_pipeline import handle_triggers, offline_model, run_session  # noqa: E402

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
    """One trigger through the live pipeline (the gate, then the session it starts); a screen trigger, so it
    starts at once. The gate's clock reads the trigger's own time, so triggers hours apart do not merge."""
    replies = iter(REPLIES)
    respond = lambda _p: next(replies, "ok")                                       # noqa: E731
    if not store_history:
        return run_session(t, respond, model_call=offline_model, child_id=child_id)
    gate = TriggerGate(clock=lambda: datetime.fromisoformat(t.timestamp))
    [outcome] = handle_triggers([t], respond, gate, model_call=offline_model, child_id=child_id)
    assert outcome["action"] == "started"
    return outcome["session"]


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
    assert record["urgent_reason"] == "none"        # ticket 35: every new record says, urgent or not


def test_an_urgent_session_is_stored_with_its_reason_and_not_the_childs_words(history_db):
    # Ticket 35: Component 4 raises its urgent alert from the stored category; the reply itself is never stored.
    t = trigger()
    gate = TriggerGate(clock=lambda: datetime.fromisoformat(t.timestamp))
    replies = iter(["I want to hurt myself"])
    handle_triggers([t], lambda _p: next(replies, "ok"), gate, model_call=offline_model)
    [record] = get_sessions_for_child(DEVICE_CHILD_ID)
    assert (record["urgent_reason"], record["escalation_flag"]) == ("self_harm", True)
    assert "hurt myself" not in str(record)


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
    # Grooming language starts at once (ticket 28); a first hate-speech detection would wait.
    assert session(trigger(RiskCategory.GROOMING_LANGUAGE, at=later))["repeat"] is False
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


def speech(category=RiskCategory.HATE_SPEECH, confidence=0.6):
    return TriggerPayload.new(source_component="component2_hate_speech_detection", content_type="text_message",
                              risk_category=category, confidence_score=confidence, platform="chat")


def gated(triggers, gate=None):
    replies = iter(REPLIES)
    return handle_triggers(triggers, lambda _p: next(replies, "ok"), gate or TriggerGate(),
                           model_call=offline_model)


def test_a_first_speech_detection_waits_and_no_session_runs(history_db):
    [outcome] = gated([speech()])
    assert (outcome["action"], outcome["session"]) == ("waited", None)
    assert [t["action"] for t in get_triggers_for_child(DEVICE_CHILD_ID)] == ["waited"]
    assert get_sessions_for_child(DEVICE_CHILD_ID) == []


def test_the_third_speech_detection_through_the_pipeline_starts_a_session(history_db):
    gate = TriggerGate()
    outcomes = [o for t in (speech(), speech(), speech()) for o in gated([t], gate)]
    assert [o["action"] for o in outcomes] == ["waited", "waited", "started"]
    assert get_sessions_for_child(DEVICE_CHILD_ID)[0]["session_id"] == outcomes[2]["session_id"]


def test_the_screen_and_audio_of_one_video_give_one_high_risk_session_that_names_both(history_db):
    screen_t, speech_t = trigger(confidence=0.7), speech(confidence=0.6)
    first, second = gated([screen_t, speech_t])
    assert (first["action"], second["action"], second["session_id"]) == ("started", "merged", screen_t.session_id)
    record = first["session"]["record"]
    assert (record["risk_level"], record["escalation_flag"]) == ("high", True)
    assert "combined 2 detections: screen violence 0.70, speech hate_speech 0.60 -> confidence 0.88" in \
        record["dialogue_summary"]
    [stored] = get_sessions_for_child(DEVICE_CHILD_ID)
    assert stored["dialogue_summary"] == record["dialogue_summary"]
    assert [(t["action"], t["session_id"]) for t in get_triggers_for_child(DEVICE_CHILD_ID)] == [
        ("started", screen_t.session_id), ("merged", screen_t.session_id)]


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
