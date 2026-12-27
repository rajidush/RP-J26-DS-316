"""
Ticket 28 (ADR 0009): the trigger gate decides whether a detection starts a conversation now, waits, or merges
into another detection's session. Tested at the gate's seam, with a fake clock, over a temporary session history.
"""
from datetime import datetime, timedelta, timezone

import jsonschema
import pytest

import db
from component3_socratic_educator.src import config, session_history
from component3_socratic_educator.src.fsm_controller import FSMController
from component3_socratic_educator.src.grammar_decoder import GrammarConstrainedGenerator
from component3_socratic_educator.src.schemas import RiskCategory, RiskLevel, TriggerPayload
from component3_socratic_educator.src.trigger_gate import TriggerGate, escalation_rise

CHILD = "device-child-01"
T0 = datetime(2026, 12, 24, 16, 0, tzinfo=timezone.utc)


class FakeClock:
    def __init__(self, now=T0):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, **delta):
        self.now += timedelta(**delta)


@pytest.fixture
def history_db(tmp_path):
    engine = db.init_db(f"sqlite:///{tmp_path / 'gate.db'}")
    yield engine
    engine.dispose()


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def gate(history_db, clock):
    return TriggerGate(clock=clock)


def screen(category=RiskCategory.VIOLENCE, confidence=0.7):
    return TriggerPayload.new("component1_screen_monitoring", "video_frame", category, confidence,
                              app_or_window="browser")


def speech(category=RiskCategory.HATE_SPEECH, confidence=0.6):
    return TriggerPayload.new("component2_hate_speech_detection", "text_message", category, confidence,
                              platform="chat")


def test_a_screen_detection_starts_at_once(gate):
    t = screen()
    decision = gate.receive(t, CHILD)
    assert decision.action == "started"
    assert decision.session_id == t.session_id
    assert decision.trigger.confidence_score == 0.7


def test_the_first_and_second_speech_detections_wait_and_the_third_within_10_minutes_starts(gate, clock):
    first, second, third = speech(), speech(), speech()
    assert gate.receive(first, CHILD).action == "waited"
    clock.advance(minutes=4)
    waited = gate.receive(second, CHILD)
    assert (waited.action, waited.session_id, waited.trigger) == ("waited", None, None)
    clock.advance(minutes=5, seconds=59)
    decision = gate.receive(third, CHILD)
    assert (decision.action, decision.session_id) == ("started", third.session_id)


def test_a_third_speech_detection_after_10_minutes_does_not_start(gate, clock):
    gate.receive(speech(), CHILD)
    clock.advance(minutes=1)
    gate.receive(speech(), CHILD)
    clock.advance(minutes=9, seconds=1)          # 10 min 1 s after the first: only the second is in the window
    assert gate.receive(speech(), CHILD).action == "waited"
    clock.advance(seconds=29)                    # the second is still in the window, so this is the third
    assert gate.receive(speech(), CHILD).action == "started"


@pytest.mark.parametrize("category", [RiskCategory.SELF_HARM_LANGUAGE, RiskCategory.GROOMING_LANGUAGE])
def test_self_harm_and_grooming_language_start_at_once(gate, category):
    assert gate.receive(speech(category), CHILD).action == "started"


def test_the_count_restarts_after_a_conversation(gate, clock):
    for _ in range(3):
        decision = gate.receive(speech(), CHILD)
        clock.advance(minutes=1)
    assert decision.action == "started"
    assert [gate.receive(speech(), CHILD).action for _ in range(2)] == ["waited", "waited"]


def test_a_screen_started_conversation_restarts_the_speech_count_too(gate, clock):
    gate.receive(speech(), CHILD)
    clock.advance(minutes=1)
    gate.receive(speech(), CHILD)
    clock.advance(minutes=1)
    gate.receive(screen(), CHILD)
    clock.advance(minutes=1)
    assert gate.receive(speech(), CHILD).action == "waited"


def run_dialogue(trigger, on_first_reply=lambda: None):
    """The controller on the gate's trigger, offline; `on_first_reply` runs while the child answers INTERCEPT."""
    replies = iter(["I saw a fight video", "my friend sent it", "I could tell my mum", "ok"])

    def respond(_line):
        if respond.first:
            respond.first = False
            on_first_reply()
        return next(replies, "ok")
    respond.first = True
    record, _ = FSMController(generator=GrammarConstrainedGenerator(model_call=offline)).run(trigger, respond)
    return record


def offline(*_a, **_k):
    raise ConnectionError("offline")


def test_a_speech_detection_5_s_after_a_screen_detection_merges_into_one_high_risk_conversation(gate, clock):
    started = gate.receive(screen(confidence=0.7), CHILD)
    clock.advance(seconds=5)
    merged = gate.receive(speech(confidence=0.6), CHILD)
    assert (merged.action, merged.session_id, merged.trigger) == ("merged", started.session_id, None)
    assert started.trigger.confidence_score == pytest.approx(0.88)   # 1 - (1 - 0.7)(1 - 0.6)
    assert run_dialogue(started.trigger).risk_level == RiskLevel.HIGH


def test_a_merge_while_the_child_is_talking_raises_the_risk_before_evaluate(gate, clock):
    started = gate.receive(screen(confidence=0.7), CHILD)

    def speech_arrives():
        clock.advance(seconds=5)
        assert gate.receive(speech(confidence=0.6), CHILD).action == "merged"

    record = run_dialogue(started.trigger, on_first_reply=speech_arrives)
    assert (record.session_id, record.risk_level, record.escalation_flag) == (started.session_id, RiskLevel.HIGH,
                                                                               True)


def test_a_waiting_speech_detection_joins_a_screen_session_that_starts_within_30_s(gate, clock):
    waiting = gate.receive(speech(confidence=0.6), CHILD)
    clock.advance(seconds=5)
    started = gate.receive(screen(confidence=0.7), CHILD)
    assert (waiting.action, started.action) == ("waited", "started")
    assert started.trigger.confidence_score == pytest.approx(0.88)


def test_a_detection_more_than_30_s_after_the_start_does_not_merge(gate, clock):
    started = gate.receive(screen(confidence=0.7), CHILD)
    clock.advance(seconds=31)
    assert gate.receive(speech(confidence=0.6), CHILD).action == "waited"
    assert started.trigger.confidence_score == 0.7


def test_a_waiting_detection_older_than_30_s_does_not_join(gate, clock):
    gate.receive(speech(confidence=0.6), CHILD)
    clock.advance(seconds=31)
    assert gate.receive(screen(confidence=0.7), CHILD).trigger.confidence_score == 0.7


def test_a_combined_session_takes_the_more_severe_category_and_names_that_detections_source(gate, clock):
    started = gate.receive(screen(RiskCategory.VIOLENCE, 0.5), CHILD)
    clock.advance(seconds=5)
    gate.receive(speech(RiskCategory.SELF_HARM_LANGUAGE, 0.5), CHILD)
    t = started.trigger
    assert (t.risk_category, t.source_component, t.content_type, t.confidence_score) == (
        RiskCategory.SELF_HARM_LANGUAGE, "component2_hate_speech_detection", "text_message", 0.75)
    t.validate()                                   # a valid Component 2 trigger, so the controller accepts it
    assert t.session_id == started.session_id


def test_a_waiting_detection_rebuilt_from_the_history_can_be_the_more_severe_one(gate, clock):
    gate.receive(speech(RiskCategory.CYBERBULLYING, 0.4), CHILD)
    clock.advance(seconds=10)
    t = gate.receive(screen(RiskCategory.UNKNOWN_FLAGGED, 0.5), CHILD).trigger
    assert (t.risk_category, t.source_component, t.content_type) == (
        RiskCategory.CYBERBULLYING, "component2_hate_speech_detection", "text_message")
    assert t.confidence_score == pytest.approx(0.7)
    t.validate()


def test_detections_of_equal_severity_keep_the_starting_detections_source(gate, clock):
    started = gate.receive(screen(RiskCategory.VIOLENCE, 0.5), CHILD)
    clock.advance(seconds=1)
    gate.receive(screen(RiskCategory.VIOLENCE, 0.5), CHILD)
    assert (started.trigger.context_metadata, started.trigger.content_type) == ({"app_or_window": "browser"},
                                                                                 "video_frame")


def test_the_combined_category_follows_the_owners_severity_order():
    assert config.CATEGORY_SEVERITY == ("self_harm_language", "self_harm_imagery", "grooming_language",
                                        "explicit_visual", "violence", "hate_speech", "cyberbullying",
                                        "unknown_flagged")
    assert set(config.CATEGORY_SEVERITY) == {c.value for c in RiskCategory}


def test_the_thresholds_are_named_constants_in_config():
    assert (config.MERGE_WINDOW_SECONDS, config.SPEECH_DETECTIONS_TO_START, config.SPEECH_COUNT_WINDOW_MINUTES,
            config.IMMEDIATE_SPEECH_CATEGORIES) == (30, 3, 10, {"self_harm_language", "grooming_language"})


def test_a_trigger_that_breaks_its_contract_is_refused_and_not_recorded(gate):
    t = speech()
    t.content_type = "hologram"
    with pytest.raises(jsonschema.ValidationError):
        gate.receive(t, CHILD)
    assert session_history.triggers_since(CHILD, T0 - timedelta(days=1)) == []


def test_a_combined_sessions_record_names_the_detections_it_combined_and_is_stored(gate, clock):
    started = gate.receive(screen(confidence=0.7), CHILD)
    clock.advance(seconds=5)
    gate.receive(speech(confidence=0.6), CHILD)
    record = run_dialogue(started.trigger)
    gate.finish(started.session_id, record)
    assert record.dialogue_summary.endswith(
        "; combined 2 detections: screen violence 0.70, speech hate_speech 0.60 -> confidence 0.88")
    record.validate()
    [stored] = db.comp3.get_sessions_for_child(CHILD)
    assert stored["dialogue_summary"] == record.dialogue_summary


def test_a_single_detections_record_is_stored_unchanged(gate):
    started = gate.receive(screen(), CHILD)
    record = run_dialogue(started.trigger)
    summary = record.dialogue_summary
    gate.finish(started.session_id, record)
    assert record.dialogue_summary == summary and "combined" not in summary
    assert db.comp3.get_sessions_for_child(CHILD)[0]["session_id"] == started.session_id


def test_a_detection_merging_after_the_session_finished_is_recorded_only(gate, clock):
    started = gate.receive(screen(confidence=0.7), CHILD)
    gate.finish(started.session_id, run_dialogue(started.trigger))     # the child refused at once, say
    clock.advance(seconds=5)
    assert gate.receive(speech(confidence=0.6), CHILD).action == "merged"
    assert started.trigger.confidence_score == 0.7


def test_the_rise_in_escalations_from_combined_triggers_is_measurable_from_the_history(gate, clock):
    def session(*detections, gap_minutes=5):
        clock.advance(minutes=gap_minutes)
        decisions = []
        for d in detections:
            decisions.append(gate.receive(d, CHILD))
            clock.advance(seconds=5)
        started = next(x for x in decisions if x.action == "started")
        gate.finish(started.session_id, run_dialogue(started.trigger))

    session(screen(confidence=0.7), speech(confidence=0.6))          # 0.88: high only by combining, escalated
    session(screen(confidence=0.6), speech(confidence=0.2))          # 0.68: combined, still moderate
    session(screen(confidence=0.3), speech(confidence=0.4))          # 0.58: low -> moderate
    session(screen(confidence=0.9))                                  # high on its own
    session(screen(confidence=0.6))                                  # moderate on its own
    assert escalation_rise() == {
        "finished_sessions": 5, "escalated": 2, "combined": 3, "risk_level_raised": 2,
        "escalated_at_high_only_by_combining": 1}
    assert escalation_rise(child_id="another-child")["finished_sessions"] == 0


def test_a_detection_merging_after_the_session_finished_does_not_count_as_combined(gate, clock):
    started = gate.receive(screen(confidence=0.7), CHILD)
    gate.finish(started.session_id, run_dialogue(started.trigger))
    clock.advance(seconds=5)
    gate.receive(speech(confidence=0.6), CHILD)                     # merged, but too late to change anything
    assert escalation_rise() == {"finished_sessions": 1, "escalated": 0, "combined": 0, "risk_level_raised": 0,
                                 "escalated_at_high_only_by_combining": 0}


def test_another_childs_detections_do_not_count(gate, clock):
    gate.receive(speech(), "another-child")
    gate.receive(speech(), "another-child")
    clock.advance(minutes=1)
    assert gate.receive(speech(), CHILD).action == "waited"


# --- Ticket 33: a screen detection's record names Component 1's detector ---------------------------
# Component 1 sends a gun as risk_category "violence" and names its detector in context_metadata.category, which the
# record kept nowhere: the parent could not tell a gun from a fight. The name is a detector's, never the content.

def component1(category, risk_category=RiskCategory.VIOLENCE, confidence=0.7):
    return TriggerPayload.new("component1_screen_monitoring", "image", risk_category, confidence,
                              duration_visible_ms=2400, model_version="rfdetr", category=category)


def test_a_screen_detections_record_names_its_detector(gate):
    started = gate.receive(component1("weapon"), CHILD)
    record = run_dialogue(started.trigger)
    gate.finish(started.session_id, record)
    assert record.dialogue_summary.endswith("; screen: weapon")
    assert "risk_category=violence" in record.dialogue_summary
    record.validate()
    assert db.comp3.get_sessions_for_child(CHILD)[0]["dialogue_summary"] == record.dialogue_summary


def test_a_combined_sessions_record_names_each_screen_detector_once(gate, clock):
    started = gate.receive(component1("weapon"), CHILD)
    clock.advance(seconds=2)
    gate.receive(component1("violence"), CHILD)
    clock.advance(seconds=2)
    gate.receive(component1("weapon"), CHILD)
    record = run_dialogue(started.trigger)
    gate.finish(started.session_id, record)
    assert record.dialogue_summary.endswith("; screen: weapon, violence")
    assert "; combined 3 detections:" in record.dialogue_summary
