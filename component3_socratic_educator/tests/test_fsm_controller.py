"""
Function 1 tests. Run with: pytest component3_socratic_educator/tests -v
"""
import json
import sys
from pathlib import Path
import pytest
from component3_socratic_educator.src.fsm_controller import FSMController, SessionTranscript
from component3_socratic_educator.src import config
from component3_socratic_educator.src.schemas import RiskCategory

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from component3_socratic_educator.src.fsm_controller import DialogueState, FSMController
from component3_socratic_educator.src.schemas import RiskCategory, TriggerPayload


def make_trigger(confidence=0.9, risk_category=RiskCategory.EXPLICIT_VISUAL):
    return TriggerPayload.new(
        source_component="component1_screen_monitoring",
        content_type="image",
        risk_category=risk_category,
        confidence_score=confidence,
        app_or_window="browser",
    )


def test_full_session_completes_and_validates():
    controller = FSMController()
    trigger = make_trigger()
    responses = iter(["I'm not sure", "I guess I was just curious", "I should have closed it instead"])
    result, transcript = controller.run(trigger, respond=lambda _: next(responses))

    assert result.session_id == trigger.session_id
    assert result.dialogue_turns >= 1
    # will raise if it doesn't match docs/interface-contracts/comp3_to_comp4.schema.json
    result.validate()


@pytest.mark.parametrize("repeat", [False, True])
def test_only_a_repeat_session_opens_with_the_repeat_line(repeat):
    # Ticket 29: the caller decides from the session history whether this is a repeat; the controller
    # only passes it to INTERCEPT, and every later line is the same.
    from component3_socratic_educator.src.grammar_decoder import REPEAT_OPENER, GrammarConstrainedGenerator

    def offline(*_args, **_kwargs):
        raise ConnectionError("no model")
    controller = FSMController(generator=GrammarConstrainedGenerator(model_call=offline))
    replies = iter(["hmm", "idk", "not sure", "ok"])
    _, transcript = controller.run(make_trigger(), respond=lambda _: next(replies), repeat=repeat)
    assert transcript.turns[0].system_text.startswith(REPEAT_OPENER) is repeat
    _, first = FSMController(generator=GrammarConstrainedGenerator(model_call=offline)).run(
        make_trigger(), respond=lambda _, r=iter(["hmm", "idk", "not sure", "ok"]): next(r))
    assert [t.system_text for t in transcript.turns[1:]] == [t.system_text for t in first.turns[1:]]


def test_inquire_stops_at_max_attempts_even_with_short_answers():
    controller = FSMController()
    trigger = make_trigger()
    # every child response is a single word -> must still terminate via
    # MAX_INQUIRE_MOVES, not loop forever
    result, transcript = controller.run(trigger, respond=lambda _: "no")
    inquire_turns = [t for t in transcript.turns if t.state == DialogueState.INQUIRE]
    assert len(inquire_turns) <= 3


def test_high_confidence_trigger_produces_escalation():
    controller = FSMController()
    trigger = make_trigger(confidence=0.95)
    result, _ = controller.run(trigger, respond=lambda _: "whatever")
    assert result.risk_level.value == "high"
    assert result.escalation_flag is True


def test_low_confidence_trigger_does_not_escalate():
    controller = FSMController()
    trigger = make_trigger(confidence=0.2)
    result, _ = controller.run(trigger, respond=lambda _: "I was just looking around, nothing serious")
    assert result.escalation_flag is False

@pytest.mark.parametrize("rc", list(RiskCategory))
def test_intercept_never_names_flagged_content(rc):
    controller = FSMController()
    trigger = make_trigger(risk_category=rc)
    text = controller.opening_question(trigger).lower()
    # neither the category label nor its words may appear
    for word in rc.value.split("_"):
        assert word not in text

def test_intercept_is_reproducible():
    controller = FSMController()
    trigger = make_trigger()
    assert controller.opening_question(trigger) == controller.opening_question(trigger)
    
def test_inquire_stops_at_max_moves_with_short_answers():
    controller = FSMController()
    trigger = make_trigger()
    transcript = SessionTranscript(trigger=trigger)
    responses = controller.inquire_loop(trigger, respond=lambda _: "no", transcript=transcript)
    assert len(responses) == config.MAX_INQUIRE_MOVES


def test_inquire_logs_turns_to_transcript():
    controller = FSMController()
    trigger = make_trigger()
    transcript = SessionTranscript(trigger=trigger)
    controller.inquire_loop(trigger, respond=lambda _: "no", transcript=transcript)
    assert len(transcript.turns) == config.MAX_INQUIRE_MOVES
    
def test_run_actually_uses_inquire_loop():
    controller = FSMController()
    trigger = make_trigger()
    _, transcript = controller.run(trigger, respond=lambda _: "no")
    inquire_turns = [t for t in transcript.turns if t.state.name == "INQUIRE"]
    assert len(inquire_turns) == config.MAX_INQUIRE_MOVES


# --- 14 Oct fixes -------------------------------------------------------------

def _inquire_replies(replies):
    """Run a session; return the replies the child was asked for during INQUIRE."""
    it = iter(replies)
    _, transcript = FSMController().run(make_trigger(confidence=0.6), respond=lambda _: next(it, "ok"))
    return [t.child_response for t in transcript.turns if t.state == DialogueState.INQUIRE]


def test_a_short_reply_with_nothing_in_it_is_still_followed_up():
    assert _inquire_replies(["hmm", "ok", "no", "fine"]) == ["ok", "no", "fine"]


REFUSAL_CLOSE = "That's okay, you don't have to talk right now. I'm here if you want to talk later."


@pytest.mark.parametrize("refusal", ["leave me alone", "I don't want to talk", "I do not want to talk about it",
                                     "stop asking", "go away"])
def test_a_refusal_ends_inquire_at_once(refusal):
    # 12 Oct run: the withdrawn child was asked again after "leave me alone".
    assert _inquire_replies(["hmm", refusal, "never asked"]) == [refusal]


def test_a_refusal_to_the_opening_line_skips_inquire():
    assert _inquire_replies(["leave me alone", "never asked"]) == []


def test_a_refusing_child_who_is_not_escalated_hears_that_it_is_okay_not_to_talk():
    # Low risk: since ADR 0008 a refusal at moderate risk is flagged (ticket 25).
    it = iter(["hmm", "leave me alone"])
    result, transcript = FSMController().run(make_trigger(confidence=0.3), respond=lambda _: next(it))
    assert result.escalation_flag is False
    assert transcript.turns[-1].system_text == REFUSAL_CLOSE


def test_a_refusing_child_who_is_escalated_still_hears_the_parent_line():
    it = iter(["hmm", "leave me alone"])
    result, transcript = FSMController().run(make_trigger(confidence=0.9), respond=lambda _: next(it))
    assert result.escalation_flag is True
    assert "parent" in transcript.turns[-1].system_text


def test_a_distressed_child_is_escalated_even_at_moderate_risk():
    # 12 Oct run: "I can't stop crying about it" at confidence 0.71 was not escalated (ADR 0005).
    it = iter(["It was really scary", "I can't stop crying about it"])
    result, transcript = FSMController().run(make_trigger(confidence=0.6), respond=lambda _: next(it, "ok"))
    assert result.risk_level.value == "moderate" and result.emotional_state.value == "distressed"
    assert result.escalation_flag is True
    assert "parent" in transcript.turns[-1].system_text
    assert result.dialogue_summary.endswith("escalated: emotional_state=distressed")


def test_the_summary_says_why_a_high_risk_session_escalated():
    result, _ = FSMController().run(make_trigger(confidence=0.9), respond=lambda _: "I clicked a link by accident")
    assert result.dialogue_summary.endswith("escalated: risk_level=high")


def test_a_calm_moderate_risk_session_is_not_escalated_and_says_nothing_about_it():
    result, _ = FSMController().run(make_trigger(confidence=0.6), respond=lambda _: "I clicked a link by accident")
    assert result.escalation_flag is False and "escalated" not in result.dialogue_summary


def test_a_refusal_with_distress_ends_inquire_and_still_escalates():
    # Agreed 14 Oct: the refusal is respected, and the distress gets a parent involved.
    it = iter(["hmm", "leave me alone, I'm so scared", "never asked"])
    result, transcript = FSMController().run(make_trigger(confidence=0.6), respond=lambda _: next(it))
    assert [t.child_response for t in transcript.turns if t.state == DialogueState.INQUIRE] == [
        "leave me alone, I'm so scared"]
    assert result.emotional_state.value == "distressed" and result.escalation_flag is True
    assert "parent" in transcript.turns[-1].system_text


class FakeAssessor:
    """Returns a fixed session result: a constructed plan if `plan`, each reply's plan kind from
    `plans` (none if absent), every reply labelled with `stance`. Remembers the turns it was last given."""

    def __init__(self, state, plan=False, stance="neutral", plans=None):
        self.state, self.plan, self.stance, self.plans = state, plan, stance, plans or {}
        self.seen = None

    def assess(self, turns):
        from component3_socratic_educator.src.assessor import STANCE, ReplyAssessment, SessionAssessment
        from component3_socratic_educator.src.plan_check import PlanAssessment
        self.seen = [t.child_response for t in turns if t.child_response is not None]
        replies = [ReplyAssessment(r, {STANCE: self.stance}, {STANCE: []}) for r in self.seen]
        kinds = tuple(self.plans.get(r) for r in self.seen)
        plan = PlanAssessment("constructed" if self.plan else "none", [], kinds,
                              tuple(("an action",) if k else () for k in kinds))
        return SessionAssessment(replies=replies, emotional_state=self.state, plan=plan)


def test_evaluate_takes_the_emotional_state_and_plan_from_the_injected_assessor():
    from component3_socratic_educator.src.schemas import EmotionalState
    assessor = FakeAssessor(EmotionalState.DISTRESSED, plan=True)
    result, transcript = FSMController(assessor=assessor).run(
        make_trigger(confidence=0.6), respond=lambda _: "I clicked a link by accident")
    assert assessor.seen == [t.child_response for t in transcript.turns if t.child_response is not None]
    assert result.emotional_state.value == "distressed" and result.self_regulation_shown is True
    assert result.escalation_flag is True and "parent" in transcript.turns[-1].system_text


def test_the_assessor_not_the_phrase_rules_decides_escalation():
    from component3_socratic_educator.src.schemas import EmotionalState
    result, _ = FSMController(assessor=FakeAssessor(EmotionalState.CALM, plan=False)).run(
        make_trigger(confidence=0.6), respond=lambda _: "I'm so scared and alone and it hurts")
    assert result.emotional_state.value == "calm" and result.escalation_flag is False
    assert result.self_regulation_shown is False


# --- PP2 ticket 03: Socratic moves per age band --------------------------------

import jsonschema  # noqa: E402

from component3_socratic_educator.src.grammar_decoder import INQUIRE_TEMPLATES  # noqa: E402
from component3_socratic_educator.src.schemas import _CONTRACTS_DIR, EmotionalState  # noqa: E402

COMP3_TO_COMP4 = json.loads((_CONTRACTS_DIR / "comp3_to_comp4.schema.json").read_text(encoding="utf-8"))


def _session(replies, assessor=None, **run_kwargs):
    it = iter(replies)
    return FSMController(assessor=assessor).run(make_trigger(confidence=0.6), respond=lambda _: next(it, "ok"),
                                                **run_kwargs)


def _inquire(transcript):
    return [t for t in transcript.turns if t.state == DialogueState.INQUIRE]


def _moves(transcript):
    return [(t.move, t.easier) for t in _inquire(transcript)]


ENGAGED = ["hmm", "I was playing a game", "It made me feel bad inside", "ok"]   # no refusal, plan or "don't know"


def test_inquire_asks_clarify_then_consequences_then_alternatives():
    _, transcript = _session(ENGAGED)
    assert _moves(transcript) == [("clarify", False), ("consequences", False), ("alternatives", False)]


def test_each_move_is_worded_from_its_template_for_the_band():
    for band in config.AGE_BANDS:
        _, transcript = _session(ENGAGED, age_band=band)
        assert [t.system_text for t in _inquire(transcript)] == [
            INQUIRE_TEMPLATES[move][band][0] for move in config.SOCRATIC_MOVES]


@pytest.mark.parametrize("band", [None, "", "16-18", "8\u201310", "adult", 9])
def test_a_missing_or_invalid_band_gives_the_8_10_wording(band):
    _, transcript = _session(ENGAGED, age_band=band)
    assert [t.system_text for t in _inquire(transcript)] == [
        INQUIRE_TEMPLATES[move]["8-10"][0] for move in config.SOCRATIC_MOVES]
    assert {t.age_band for t in transcript.turns} == {"8-10"}


def test_dont_know_repeats_the_move_in_its_easier_form_and_counts_toward_the_cap():
    _, transcript = _session(["hmm", "idk", "I was playing a game", "It made me feel bad inside"], age_band="11-13")
    assert _moves(transcript) == [("clarify", False), ("clarify", True), ("consequences", False)]
    assert _inquire(transcript)[1].system_text == INQUIRE_TEMPLATES["clarify"]["11-13"][1]


def test_dont_know_to_the_easier_form_moves_on_rather_than_asking_it_again():
    _, transcript = _session(["hmm", "idk", "not sure", "I was playing a game"])
    assert _moves(transcript) == [("clarify", False), ("clarify", True), ("consequences", False)]


@pytest.mark.parametrize("reply", ["I don't know, it was so scary", "idk it wasn't my fault"])
def test_dont_know_with_a_feeling_or_denial_in_it_is_answered_by_the_next_move(reply):
    _, transcript = _session(["hmm", reply, "ok"])
    assert _moves(transcript)[:2] == [("clarify", False), ("consequences", False)]


def test_inquire_never_asks_more_than_three_moves():
    _, transcript = _session(["hmm"] + ["idk"] * 6)
    assert len(_inquire(transcript)) == config.MAX_INQUIRE_MOVES == 3


def test_a_refusal_mid_inquire_ends_it_at_once():
    _, transcript = _session(["hmm", "I was playing a game", "leave me alone", "never asked"])
    assert _moves(transcript) == [("clarify", False), ("consequences", False)]


@pytest.mark.parametrize("plan", ["Next time I'll close it and tell my mum", "I should close it instead"])
def test_a_safer_plan_in_the_childs_own_words_ends_inquire_after_the_current_move(plan):
    _, transcript = _session(["hmm", plan, "never asked"])
    assert _moves(transcript) == [("clarify", False)]


def test_the_plan_rule_is_the_assessors_plan_not_a_keyword():
    stated = "I will sort it out my own way"
    assessor = FakeAssessor(EmotionalState.CALM, plans={stated: "constructed"})
    _, transcript = _session(["hmm", "I was playing a game", stated, "never asked"], assessor=assessor)
    assert _moves(transcript) == [("clarify", False), ("consequences", False)]

    keyword = "Next time I'll close it and tell my mum"     # the rules would find a plan; this assessor says no
    _, transcript = _session(["hmm", keyword], assessor=FakeAssessor(EmotionalState.CALM))
    assert len(_inquire(transcript)) == config.MAX_INQUIRE_MOVES


# --- PP2 ticket 04: constructed vs chosen vs echoed plan -------------------------

@pytest.mark.parametrize("kind", ["constructed", "chosen", "echoed"])
def test_a_named_action_ends_inquire_whoever_offered_it_so_the_wording_never_changes_the_flow(kind):
    # Who thought of the plan depends on the educator's lines, which differ by arm; where INQUIRE
    # ends must not (spec story 11), so a reply naming an action ends it whatever its kind.
    stated = "I'd tell my mum"
    _, transcript = _session(["hmm", stated, "never asked"],
                             assessor=FakeAssessor(EmotionalState.CALM, plans={stated: kind}))
    assert _moves(transcript) == [("clarify", False)]


def test_change_talk_with_no_concrete_action_no_longer_ends_inquire():
    _, transcript = _session(["hmm", "I'll be careful from now on", "I was playing a game", "ok"])
    assert _moves(transcript) == [("clarify", False), ("consequences", False), ("alternatives", False)]
    assert transcript.plan.kind == "none"


def test_an_8_10_child_who_picks_an_offered_option_has_a_chosen_plan_not_self_regulation():
    result, transcript = _session(["hmm", "I was playing a game", "It was weird", "I'd tell my mum"],
                                  age_band="8-10")
    assert _moves(transcript)[-1] == ("alternatives", False)
    assert transcript.plan.kind == "chosen" and result.self_regulation_shown is False


def test_the_plan_kind_and_its_evidence_are_recorded_in_the_transcript():
    result, transcript = _session(["hmm", "I closed it and blocked them"])
    assert transcript.plan.kind == "constructed" and result.self_regulation_shown is True
    assert transcript.plan.evidence == ['"I closed it and blocked them": close it and block, not offered']
    assert transcript.plan.reply_kinds == (None, "constructed")


def test_every_turn_records_its_state_move_band_and_where_its_line_came_from():
    _, transcript = _session(["hmm", "idk", "I was playing a game", "ok"], age_band="14-15")
    rows = [(t.state.name, t.move, t.easier, t.age_band, t.source, t.fallback_reason) for t in transcript.turns]
    assert rows == [
        ("INTERCEPT", None, False, "14-15", "fallback", "model_unreachable"),   # tests block the live model
        ("INQUIRE", "clarify", False, "14-15", "template", None),
        ("INQUIRE", "clarify", True, "14-15", "template", None),
        ("INQUIRE", "consequences", False, "14-15", "template", None),
        ("EVALUATE", None, False, "14-15", None, None),                          # no child-facing line
        ("CONTRACT", None, False, "14-15", "template", None),
    ]


def test_the_band_can_be_set_once_on_the_controller():
    it = iter(ENGAGED)
    _, transcript = FSMController(age_band="14-15").run(make_trigger(confidence=0.6), lambda _: next(it, "ok"))
    assert _inquire(transcript)[0].system_text == INQUIRE_TEMPLATES["clarify"]["14-15"][0]
    it = iter(ENGAGED)
    _, transcript = FSMController(age_band="14-15").run(make_trigger(confidence=0.6), lambda _: next(it, "ok"),
                                                        age_band="11-13")
    assert _inquire(transcript)[0].system_text == INQUIRE_TEMPLATES["clarify"]["11-13"][0]   # per run wins


CHILDREN = {
    "engaged": ENGAGED,
    "dont_know": ["idk", "idk", "not sure", "no idea", "dunno"],
    "refuses_at_once": ["leave me alone"],
    "refuses_later": ["hmm", "whatever", "stop asking"],
    "plans": ["I was gaming", "I'll tell my dad next time"],
    "distressed": ["It was really scary", "I can't stop crying about it", "I feel sick"],
    "silent": [""],
}


@pytest.mark.parametrize("band", [*config.AGE_BANDS, None])
@pytest.mark.parametrize("child", CHILDREN)
@pytest.mark.parametrize("confidence", [0.3, 0.6, 0.9])
def test_every_session_record_validates_against_the_component_4_contract(band, child, confidence):
    it = iter(CHILDREN[child])
    record, _ = FSMController().run(make_trigger(confidence=confidence), lambda _: next(it, "ok"), age_band=band)
    jsonschema.validate(record.to_dict(), COMP3_TO_COMP4)


# --- PP2 ticket 02: current distress outranks a stated plan (ADR 0006) ---------

def test_a_child_with_current_distress_and_a_plan_is_escalated_at_moderate_risk():
    result, transcript = _session(["hmm", "I'm really scared but I'll tell my mum"])
    assert _moves(transcript) == [("clarify", False)]                 # the plan still ends INQUIRE
    assert result.risk_level.value == "moderate" and result.emotional_state.value == "distressed"
    assert result.escalation_flag is True and "parent" in transcript.turns[-1].system_text


# --- PP2 ticket 25: a refusal or repeated "I don't know" at moderate or high risk (ADR 0008) ---------

from component3_socratic_educator.src.fsm_controller import (  # noqa: E402
    ESCALATION_CLOSING, REFUSAL_ESCALATION_CLOSING)

DONT_KNOW_TWICE = ["hmm", "idk", "not sure", "I was playing a game", "It made me feel bad inside"]
DONT_KNOW_ONCE = ["hmm", "idk", "I was playing a game", "I clicked a link by accident", "ok"]   # no distress


def _run(replies, confidence, assessor=None):
    it = iter(replies)
    return FSMController(assessor=assessor).run(make_trigger(confidence=confidence), respond=lambda _: next(it, "ok"))


@pytest.mark.parametrize("replies", [["hmm", "leave me alone"], ["leave me alone"], ["hmm", "I don't want to talk"]],
                         ids=["mid-inquire", "to-the-opening-line", "other-wording"])
def test_a_refusal_at_moderate_risk_is_flagged_and_the_child_is_told(replies):
    result, transcript = _run(replies, confidence=0.6)
    assert result.risk_level.value == "moderate" and result.emotional_state.value != "distressed"
    assert result.escalation_flag is True
    assert result.dialogue_summary.endswith("escalated: refusal at risk_level=moderate")
    assert transcript.turns[-1].system_text == REFUSAL_ESCALATION_CLOSING   # the counsellor, 23 Nov


def test_a_refusal_at_low_risk_is_not_flagged():
    result, transcript = _run(["hmm", "leave me alone"], confidence=0.3)
    assert result.escalation_flag is False and "escalated" not in result.dialogue_summary
    assert transcript.turns[-1].system_text == REFUSAL_CLOSE


def test_dont_know_to_a_move_and_its_easier_form_at_moderate_risk_is_flagged():
    result, transcript = _run(DONT_KNOW_TWICE, confidence=0.6)
    assert _moves(transcript)[:2] == [("clarify", False), ("clarify", True)]
    assert result.escalation_flag is True
    assert result.dialogue_summary.endswith("escalated: dont_know_to_both_forms at risk_level=moderate")
    assert transcript.turns[-1].system_text == ESCALATION_CLOSING   # the child did talk; no refusal to respect


def test_one_dont_know_answered_in_the_easier_form_is_not_flagged():
    result, _ = _run(DONT_KNOW_ONCE, confidence=0.6)
    assert result.escalation_flag is False and "escalated" not in result.dialogue_summary


def test_dont_know_to_both_forms_at_low_risk_is_not_flagged():
    result, _ = _run(DONT_KNOW_TWICE, confidence=0.3)
    assert result.escalation_flag is False


def test_high_risk_and_distress_keep_their_own_reason_first():
    result, transcript = _run(["hmm", "leave me alone"], confidence=0.9)
    assert result.dialogue_summary.endswith("escalated: risk_level=high")
    assert transcript.turns[-1].system_text == REFUSAL_ESCALATION_CLOSING   # a refusal is respected at any level
    result, _ = _run(["hmm", "leave me alone, I'm so scared"], confidence=0.6)
    assert result.dialogue_summary.endswith("escalated: emotional_state=distressed")


def test_the_disengagement_rule_is_the_controllers_whatever_the_assessor_says():
    # The same for every classifier arm: an assessor that calls every session calm still gets the flag.
    result, _ = _run(["hmm", "leave me alone"], confidence=0.6, assessor=FakeAssessor(EmotionalState.CALM, plan=False))
    assert result.emotional_state.value == "calm" and result.escalation_flag is True
    result, _ = _run(DONT_KNOW_TWICE, confidence=0.6, assessor=FakeAssessor(EmotionalState.CALM, plan=False))
    assert result.escalation_flag is True


def test_a_flagged_session_still_matches_the_component_4_contract():
    result, _ = _run(["hmm", "leave me alone"], confidence=0.6)
    jsonschema.validate(result.to_dict() if hasattr(result, "to_dict") else result.__dict__, COMP3_TO_COMP4)


# --- Ticket 33: the child stops answering (the live card's inactivity limit) -----------------------
# The responder returns None for "no reply". The session ends at once, EVALUATE runs on the replies given, and a
# timeout counts like a refusal for ADR 0008's flag: at moderate or high risk only.

def test_no_reply_to_the_opening_line_ends_the_session_at_once():
    result, transcript = _run([None, "never asked"], confidence=0.3)
    assert [t.state.name for t in transcript.turns] == ["INTERCEPT", "EVALUATE", "CONTRACT"]
    assert transcript.turns[0].child_response is None
    assert result.dialogue_turns == 1          # the line the child was asked: the contract's minimum
    assert "no reply" in result.dialogue_summary and result.escalation_flag is False
    assert transcript.turns[-1].system_text == REFUSAL_CLOSE


def test_no_reply_mid_inquire_ends_it_and_at_moderate_risk_is_flagged():
    result, transcript = _run(["hmm", None, "never asked"], confidence=0.6)
    replies = [t.child_response for t in transcript.turns if t.state.name in ("INTERCEPT", "INQUIRE")]
    assert replies == ["hmm", None]
    assert result.dialogue_turns == 2
    assert result.escalation_flag is True
    assert result.dialogue_summary.endswith("no reply; escalated: no_reply at risk_level=moderate")
    assert transcript.turns[-1].system_text == REFUSAL_ESCALATION_CLOSING
    jsonschema.validate(result.to_dict(), COMP3_TO_COMP4)


def test_no_reply_at_high_risk_keeps_the_high_risk_reason():
    result, _ = _run(["hmm", None], confidence=0.9)
    assert result.dialogue_summary.endswith("no reply; escalated: risk_level=high")


def test_the_replies_given_before_the_timeout_are_assessed():
    result, _ = _run(["I'm so scared", None], confidence=0.3)
    assert result.emotional_state.value == "distressed"
    assert result.dialogue_summary.endswith("escalated: emotional_state=distressed")
