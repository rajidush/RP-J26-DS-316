"""
Ticket 36, seam 2: the dashboard's Safety Notifications page words Component 3's `dialogue_summary`, free text with
no schema (ADR 0005). Real summaries from Component 3's controller and trigger gate, stored by the live pipeline, go
through ui/session_alerts.py: every part must come out in parent words, with no stored text left. When Component 3
changes its format, this fails here instead of a parent reading machine text. The model is offline, as in the other
pipeline tests.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import db                                                                            # noqa: E402
from component3_socratic_educator.src.schemas import RiskCategory, TriggerPayload    # noqa: E402
from component3_socratic_educator.src.trigger_gate import TriggerGate                # noqa: E402
from db.comp3 import get_sessions_for_child                                          # noqa: E402
from integration.comp3_to_comp4 import DEVICE_CHILD_ID                               # noqa: E402
from integration.end_to_end_pipeline import handle_triggers, offline_model           # noqa: E402
from ui import session_alerts                                                        # noqa: E402

TALKS = ["I saw a video", "my friend sent it", "I could tell my mum", "ok"]
DONT_KNOW_TWICE = ["hmm", "idk", "not sure", "I was playing a game", "It made me feel bad inside"]
# What machine text looks like; none of it may reach a parent.
MACHINE = ("=", "_", "; ", "turns", "->", "combined", "escalated")


@pytest.fixture
def history_db(tmp_path):
    engine = db.init_db(f"sqlite:///{tmp_path / 'history.db'}")
    yield engine
    engine.dispose()


def screen(detector, category=RiskCategory.VIOLENCE, confidence=0.9):
    """A Component 1 detection, which names its detector in context_metadata.category (ticket 33)."""
    return TriggerPayload.new("component1_screen_monitoring", "image", category, confidence,
                              duration_visible_ms=2400, model_version="rfdetr", category=detector)


def speech(category, confidence=0.6):
    return TriggerPayload.new("component2_hate_speech_detection", "text_message", category, confidence,
                              platform="chat")


def stored_alert(triggers, replies):
    """The triggers through the live pipeline, the child answering `replies` (None: no reply); the one stored
    session as the dashboard lists it."""
    answers = iter(replies)
    handle_triggers(triggers, lambda _line: next(answers, "ok"), TriggerGate(), model_call=offline_model)
    [record] = get_sessions_for_child(DEVICE_CHILD_ID)
    assert record["escalation_flag"] is True, record["dialogue_summary"]
    result = session_alerts.summarize([record])
    [alert] = result.urgent + result.flagged
    return record["dialogue_summary"], alert


CASES = {
    "screen": (
        [screen("weapon")], TALKS,
        ("Why it was flagged: the content was rated high concern.", "Detected: violence. On screen: a weapon.",
         "Concern level: high")),
    "combined": (   # decision 16: a speech detection of self-harm words joined by a weapon on screen
        [speech(RiskCategory.SELF_HARM_LANGUAGE), screen("weapon", confidence=0.7)], TALKS,
        ("Why it was flagged: the content was rated high concern.",
         "Detected: words about self-harm. On screen: a weapon.", "Concern level: high")),
    "refusal": (
        [speech(RiskCategory.GROOMING_LANGUAGE)], ["hmm", "leave me alone"],
        ("Why it was flagged: your child did not want to talk about it.",
         "Detected: possible grooming messages.", "Concern level: moderate")),
    "no reply": (
        [screen("adult_content", RiskCategory.EXPLICIT_VISUAL, 0.6)], ["hmm", None],
        ("Why it was flagged: your child stopped replying.", "Detected: explicit images. On screen: adult content.",
         "Concern level: moderate")),
    "distressed": (
        [screen("violence", confidence=0.6)], ["It was really scary", "I can't stop crying about it"],
        ("Why it was flagged: your child's replies showed distress.", "Detected: violence. On screen: violence.",
         "Concern level: moderate")),
    "dont know twice": (
        [screen("violence", confidence=0.6)], DONT_KNOW_TWICE,
        ('Why it was flagged: your child said "I don\'t know" twice.', "Detected: violence. On screen: violence.",
         "Concern level: moderate")),
}


@pytest.mark.parametrize("triggers, replies, expected", CASES.values(), ids=CASES.keys())
def test_every_part_of_a_real_summary_comes_out_in_parent_words(history_db, triggers, replies, expected):
    summary, alert = stored_alert(triggers, replies)
    assert alert.stored == (), summary
    assert alert.details == expected, summary
    for text in (alert.title, *alert.details):
        assert not [token for token in MACHINE if token in text], (text, summary)
