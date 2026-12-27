"""
Ticket 33: Component 1's live monitor connected to Component 3 (integration/live_pipeline.py).

- The bridge (LiveBridge): only the first payload of each Component 1 incident reaches the gate; nothing while a
  conversation is open; nothing during the cooldown after one. Fake clock, a fake session starter and Component 1's
  real build_payload.
- The reply handoff (CardResponder) between the card (Tk thread) and the session (worker thread), without Tk: a
  typed reply, the refusal button (also before the first line), and no reply within the inactivity limit.
- One conversation on a fake card through the real gate, offline, over a temporary session history.
The card's rules on the overlay are tested in Component 1's tests/test_overlay.py; its look is checked by hand.
"""
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import db                                                                                # noqa: E402
from component1_screen_monitoring.src.component1 import build_payload                    # noqa: E402
from component3_socratic_educator.src import config, emotion_rules                       # noqa: E402
from component3_socratic_educator.src.trigger_gate import TriggerGate                    # noqa: E402
from integration.comp3_to_comp4 import DEVICE_CHILD_ID                                   # noqa: E402
from integration.end_to_end_pipeline import offline_model                                # noqa: E402
from integration.live_pipeline import (DONE_LABEL, REFUSAL_REPLY, WAITING_TEXT, CardResponder,  # noqa: E402
                                       LiveBridge, converse)


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def c1_payload(incident, category="violence", confidence=0.7):
    """A flagged frame's payload, as Component 1's monitor builds it."""
    frame = SimpleNamespace(timestamp=datetime.now(timezone.utc).isoformat())
    detection = SimpleNamespace(flagged=True, category=category, confidence=confidence, model_version="test-model")
    return build_payload(frame, detection, session_id=incident, duration_visible_ms=2000)


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def bridge(clock):
    started = []
    b = LiveBridge(start=started.append, clock=clock)
    b.started = started
    return b


# --- the bridge ------------------------------------------------------------------------------------

def test_the_first_payload_of_an_incident_starts_a_conversation(bridge):
    assert bridge.on_payload(c1_payload("incident-a", "weapon")) == "started"
    [trigger] = bridge.started
    trigger.validate()                               # a valid Component 1 trigger for the gate
    assert (trigger.session_id, trigger.risk_category.value) == ("incident-a", "violence")
    assert trigger.context_metadata["category"] == "weapon"
    assert bridge.in_conversation


def test_later_frames_of_the_same_incident_never_start_another(bridge, clock):
    bridge.on_payload(c1_payload("incident-a"))
    assert bridge.on_payload(c1_payload("incident-a")) == "in_conversation"
    bridge.conversation_ended()
    clock.now += config.LIVE_COOLDOWN_SECONDS + 1
    assert bridge.on_payload(c1_payload("incident-a")) == "same_incident"
    assert len(bridge.started) == 1


def test_nothing_reaches_the_gate_while_a_conversation_is_open(bridge, clock):
    bridge.on_payload(c1_payload("incident-a"))
    assert bridge.on_payload(c1_payload("incident-b", "adult_content", 0.9)) == "in_conversation"
    bridge.conversation_ended()
    clock.now += config.LIVE_COOLDOWN_SECONDS + 1
    # Incident b began during the conversation (most likely the same content): its later frames start nothing.
    assert bridge.on_payload(c1_payload("incident-b", "adult_content", 0.9)) == "same_incident"
    assert [t.session_id for t in bridge.started] == ["incident-a"]


def test_no_new_conversation_starts_during_the_cooldown(bridge, clock):
    bridge.on_payload(c1_payload("incident-a"))
    bridge.conversation_ended()
    clock.now += config.LIVE_COOLDOWN_SECONDS - 1
    assert bridge.on_payload(c1_payload("incident-b")) == "cooling_down"
    clock.now += 1
    assert bridge.on_payload(c1_payload("incident-c")) == "started"
    assert [t.session_id for t in bridge.started] == ["incident-a", "incident-c"]


# --- the reply handoff -----------------------------------------------------------------------------

def test_a_typed_reply_is_returned_for_the_line_shown():
    shown = []
    responder = CardResponder(show_line=lambda line: (shown.append(line), responder.send("it was a fight video")))
    assert responder("What were you doing just before?") == "it was a fight video"
    assert shown == ["What were you doing just before?"]


def test_the_refusal_button_sends_its_own_label_which_the_controller_reads_as_a_refusal():
    responder = CardResponder(show_line=lambda _line: responder.refuse())
    assert responder("How did you feel?") == REFUSAL_REPLY
    assert emotion_rules.is_refusal(REFUSAL_REPLY)


def test_a_blank_send_is_ignored():
    responder = CardResponder(show_line=lambda _line: (responder.send("   "), responder.send("ok")))
    assert responder("line") == "ok"


def test_no_reply_within_the_limit_is_none():
    assert CardResponder(show_line=lambda _line: None, timeout_s=0.05)("line") is None


def test_a_reply_sent_before_the_line_was_shown_is_not_its_answer():
    responder = CardResponder(show_line=lambda _line: None, timeout_s=0.05)
    responder.send("a double click from the last line")
    assert responder("the next line") is None


def test_the_refusal_button_pressed_before_the_first_line_is_its_answer():
    shown = []
    responder = CardResponder(show_line=shown.append, timeout_s=0.05)
    responder.refuse()                               # on the "…" card, while the model writes INTERCEPT
    assert responder("What were you doing just before?") == REFUSAL_REPLY
    assert shown == []                               # they said they don't want to talk: the line is not put to them


def test_done_is_waited_for_and_given_up_on_after_the_limit():
    responder = CardResponder(show_line=lambda _line: None, timeout_s=0.05)
    responder.done()
    assert responder.wait_done() is True
    assert responder.wait_done() is False


# --- one conversation on a fake card, through the real gate ----------------------------------------

class FakeCard:
    """Stands in for Component 1's overlay card. A card with a reply box is answered from `replies` at once
    ("refuse" presses the refusal button, None leaves it unanswered); a card with only Done is closed. With
    refuse_while_waiting, the refusal button is pressed on the "…" card."""

    def __init__(self, replies, refuse_while_waiting=False):
        self.replies, self.cards, self.hidden = iter(replies), [], 0
        self.refuse_while_waiting = refuse_while_waiting

    def show_card(self, text, on_send=None, actions=()):
        self.cards.append((text, on_send is not None, [label for label, _ in actions]))
        buttons = dict(actions)
        if text == WAITING_TEXT and self.refuse_while_waiting:
            buttons[REFUSAL_REPLY]()
        elif on_send is not None:
            reply = next(self.replies, None)
            if reply == "refuse":
                buttons[REFUSAL_REPLY]()
            elif reply is not None:
                on_send(reply)
        elif DONE_LABEL in buttons:
            buttons[DONE_LABEL]()

    def hide_card(self):
        self.hidden += 1


@pytest.fixture
def history_db(tmp_path):
    engine = db.init_db(f"sqlite:///{tmp_path / 'live.db'}")
    yield engine
    engine.dispose()


def run_conversation(replies, category="weapon", confidence=0.7, age_band="11-13", timeout_s=1.0,
                     refuse_while_waiting=False):
    started = []
    bridge = LiveBridge(start=started.append, clock=FakeClock())
    bridge.on_payload(c1_payload("incident-live", category, confidence))
    card = FakeCard(replies, refuse_while_waiting)
    outcome = converse(started[0], card, TriggerGate(), bridge, age_band=age_band, model_call=offline_model,
                       timeout_s=timeout_s)
    return outcome, card, bridge


def test_a_conversation_runs_on_the_card_and_its_record_is_stored(history_db):
    outcome, card, bridge = run_conversation(["I was watching a video", "kinda scary", "I could tell my mum"])
    assert card.cards[0] == (WAITING_TEXT, False, [REFUSAL_REPLY])          # at once, before INTERCEPT; a way out
    asked = [c for c in card.cards if c[1]]
    assert asked and all(c[2] == [REFUSAL_REPLY] for c in asked)            # every question offers the button
    assert card.cards[-1][2] == [DONE_LABEL] and card.hidden == 1
    assert not bridge.in_conversation
    session = outcome["session"]
    assert {t["age_band"] for t in session["turns"] if t["state"] in ("INTERCEPT", "INQUIRE")} == {"11-13"}
    [stored] = db.comp3.get_sessions_for_child(DEVICE_CHILD_ID)
    assert stored["session_id"] == "incident-live"
    assert stored["dialogue_summary"].endswith("; screen: weapon")


def test_the_refusal_button_ends_the_conversation_kindly_and_is_flagged_at_moderate_risk(history_db):
    outcome, card, _ = run_conversation(["refuse"], confidence=0.7)
    record = outcome["session"]["record"]
    assert record["escalation_flag"] is True
    assert "escalated: refusal at risk_level=moderate" in record["dialogue_summary"]
    assert card.cards[-1][0].startswith("That's okay, you don't have to talk right now.")


def test_the_refusal_button_on_the_waiting_card_ends_the_conversation_before_any_question(history_db):
    outcome, card, _ = run_conversation([], refuse_while_waiting=True)
    assert not [c for c in card.cards if c[1]]                              # no question was put to them
    assert "escalated: refusal at risk_level=moderate" in outcome["session"]["record"]["dialogue_summary"]
    assert card.cards[-1][2] == [DONE_LABEL]


def test_a_child_who_stops_answering_ends_the_conversation_as_no_reply_and_frees_the_screen_at_once(history_db):
    outcome, card, bridge = run_conversation([None], confidence=0.7, timeout_s=0.05)
    record = outcome["session"]["record"]
    assert "no reply; escalated: no_reply at risk_level=moderate" in record["dialogue_summary"]
    assert DONE_LABEL not in card.cards[-1][2]                              # no closing card waiting for Done
    assert card.hidden == 1 and not bridge.in_conversation
