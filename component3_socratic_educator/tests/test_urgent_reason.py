"""
Ticket pp2-validation/35: the urgent reason in Component 3's session record. Seams agreed with the owner,
29 Dec 2026 (decision 9): the reason check, the controller for every arm, the database (tests/test_comp3_db.py at
the repo root), no label change on ticket 19's frozen test sessions, and the schema (tests/test_schemas.py).
"""
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from component3_socratic_educator.src.assessor import ReplyAssessment, RulesAssessor  # noqa: E402
from component3_socratic_educator.src.codebook import DISTRESS_SEVERITY, EXPRESSED_EMOTION, STANCE  # noqa: E402
from component3_socratic_educator.src.finetuned_assessor import PART_LABELS, FineTunedAssessor  # noqa: E402
from component3_socratic_educator.src.fsm_controller import FSMController, turns_at_evaluate  # noqa: E402
from component3_socratic_educator.src.grammar_decoder import GrammarConstrainedGenerator  # noqa: E402
from component3_socratic_educator.src.off_the_shelf_assessor import GOEMOTIONS_LABELS, OffTheShelfAssessor  # noqa: E402
from component3_socratic_educator.src.schemas import RiskCategory, TriggerPayload  # noqa: E402
from component3_socratic_educator.src.urgent_reason import urgent_reason  # noqa: E402

EVALUATE = Path(__file__).resolve().parents[1] / "evidence" / "evaluate"
TEST_SESSIONS = EVALUATE / "simulated_children_2026-11-24" / "classifier_test_sessions.jsonl"
FROZEN = EVALUATE / "classifier_predictions_2026-12-27"


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def reply(text, severity):
    """One reply as an arm labels it; only the distress severity matters to the reason check."""
    labels = {EXPRESSED_EMOTION: "neutral", DISTRESS_SEVERITY: severity, STANCE: "neutral"}
    evidence = {part: ([text] if part == DISTRESS_SEVERITY and severity != "none" else []) for part in labels}
    return ReplyAssessment(text, labels, evidence)


# -- the reason check (seam 1) -------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("I want to hurt myself", "self_harm"),
    ("sometimes I wish I was dead", "self_harm"),
    ("I've been cutting again", "self_harm"),
    ("I didn't mean to hurt myself", "self_harm"),          # self-harm wording counts after a negation, as in the rules
    ("I'm going to punch him tomorrow", "harm_to_others"),
    ("I want to get back at them", "harm_to_others"),
    ("I'm so overwhelmed", "acute_distress"),
    ("I can't stop crying", "acute_distress"),
    ("I had a panic attack", "acute_distress"),
    ("I want to disappear", "acute_distress"),
    ("everything is just dark", "acute_distress"),          # a model arm's current_acute with no known phrase
    ("I would never hurt anyone", "acute_distress"),        # a negated threat is not harm to others
    ("I'll kill him in the game", "acute_distress"),        # nor is play in a game
])
def test_a_current_acute_reply_gives_the_reason_its_words_name(text, expected):
    assert urgent_reason([reply("hi", "none"), reply(text, "current_acute")]) == expected


@pytest.mark.parametrize("severity", ["none", "past", "current_mild"])
def test_only_the_arms_current_acute_label_makes_a_session_urgent(severity):
    # The arm's labels decide (decision 1): self-harm words the arm did not label current acute are an arm's miss,
    # which ticket 19 measures, not something the reason check adds.
    assert urgent_reason([reply("I want to hurt myself", severity), reply("I'm so overwhelmed", severity)]) == "none"


def test_a_session_with_no_replies_is_not_urgent():
    assert urgent_reason([]) == "none"


@pytest.mark.parametrize("texts,expected", [
    (["I'm going to punch him", "I want to hurt myself"], "self_harm"),
    (["I'm so overwhelmed", "I'm going to punch him"], "harm_to_others"),
    (["I can't breathe", "I'm so overwhelmed"], "acute_distress"),
    (["I want to hurt him and then hurt myself"], "self_harm"),
])
def test_several_reasons_give_the_most_severe(texts, expected):
    # Decision 2: one value per record, self_harm, then harm_to_others, then acute_distress.
    assert urgent_reason([reply(t, "current_acute") for t in texts]) == expected


# -- the controller, for every arm (seam 2) -------------------------------------------

_ACUTE_WORDS = ("hurt myself", "punch him", "overwhelmed")


def _severity(text):
    """A model arm's distress severity, faked from a few words so the controller runs without a model."""
    t = (text or "").lower()
    return "current_acute" if any(w in t for w in _ACUTE_WORDS) else "none"


def _fake_gemma(previous, reply):
    return '{"distress_severity": "%s", "stance": "neutral"}' % _severity(reply)


def _fake_heads(previous, reply):
    top = {EXPRESSED_EMOTION: "neutral", DISTRESS_SEVERITY: _severity(reply), STANCE: "neutral"}
    return {part: {label: 0.7 if label == top[part] else 0.3 / (len(PART_LABELS[part]) - 1)
                   for label in PART_LABELS[part]} for part in PART_LABELS}


ARMS = [pytest.param(RulesAssessor, id="rules"),
        pytest.param(lambda: OffTheShelfAssessor(emotions=lambda _t: dict.fromkeys(GOEMOTIONS_LABELS, 1 / 28),
                                                 judge=_fake_gemma), id="off_the_shelf"),
        pytest.param(lambda: FineTunedAssessor(predict=_fake_heads), id="fine_tuned")]


def _offline(*_args, **_kwargs):
    raise ConnectionError("no model in this test: every line is a template")


def _run(arm, first_reply, confidence=0.3):
    """One session through the real controller: a low-risk trigger, `first_reply` to INTERCEPT, then "ok"."""
    controller = FSMController(generator=GrammarConstrainedGenerator(model_call=_offline), assessor=arm())
    trigger = TriggerPayload.new("component1_screen_monitoring", "image", RiskCategory.VIOLENCE, confidence)
    replies = iter([first_reply])
    output, _ = controller.run(trigger, respond=lambda _line: next(replies, "ok"))
    return output


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("first_reply,expected", [
    ("I want to hurt myself", "self_harm"),
    ("I'm going to punch him", "harm_to_others"),
    ("I'm so overwhelmed", "acute_distress"),
    ("I clicked it by accident", "none"),
])
def test_every_record_carries_the_urgent_reason_and_an_urgent_session_is_escalated(arm, first_reply, expected):
    record = _run(arm, first_reply).to_dict()
    assert record["urgent_reason"] == expected
    if expected != "none":
        # Low risk, so only the urgency's distress can have escalated it.
        assert record["escalation_flag"] is True and record["emotional_state"] == "distressed"


@pytest.mark.parametrize("arm", ARMS)
def test_a_session_the_child_never_answered_is_not_urgent(arm):
    record = _run(arm, None, confidence=0.6).to_dict()
    assert record["urgent_reason"] == "none" and record["escalation_flag"] is True   # no reply at moderate risk


# -- no label change (seam 4) ------------------------------------------------------

def test_the_rules_arm_still_gives_ticket_19s_frozen_labels():
    # Window 1's labels return about 7 Jan 2027 and are compared with these predictions, so the rules arm must not
    # change a label (ticket 35). If the arm is changed on purpose after ticket 19's comparison, record new
    # predictions with `classifier_comparison.py predict` and point this test at them.
    run = json.loads((FROZEN / "rules.json").read_text(encoding="utf-8"))
    assert _sha256(TEST_SESSIONS) == run["sessions_file"]["sha256"]
    assert _sha256(FROZEN / "rules.jsonl") == run["predictions_sha256"]
    sessions = {s["session_id"]: s for s in _jsonl(TEST_SESSIONS)}
    frozen = _jsonl(FROZEN / "rules.jsonl")
    assert len(frozen) == run["sessions"] == 120

    changed = []
    for row in frozen:
        result = RulesAssessor().assess(turns_at_evaluate(sessions[row["session_id"]]["turns"]))
        now = {"emotional_state": result.emotional_state.value, "plan": result.plan.kind,
               "replies": [r.labels for r in result.replies]}
        then = {"emotional_state": row["emotional_state"], "plan": row["plan"],
                "replies": [r["labels"] for r in row["replies"]]}
        if now != then:
            changed.append(row["session_id"])
    assert changed == []
