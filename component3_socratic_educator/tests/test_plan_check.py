"""
Ticket 04: the session's plan is constructed, chosen, echoed or none (spec stories 22, 23).

A constructed plan is a concrete safer action the child states that no earlier educator line had
offered. A chosen plan picks one of two or more actions an educator line offered; an echoed plan
repeats the one action an educator line proposed. Only a constructed plan sets
`self_regulation_shown`. Every arm shares the check (src/plan_check.py): the arm's stance label
says whether the child turned the step down; the educator lines say who thought of it.
"""
import pytest

from component3_socratic_educator.src.assessor import RulesAssessor
from component3_socratic_educator.src.fsm_controller import DialogueState, Turn
from component3_socratic_educator.src.grammar_decoder import INQUIRE_TEMPLATES
from component3_socratic_educator.src.plan_check import PLAN_KINDS

TWO_OPTIONS_8_10 = INQUIRE_TEMPLATES["alternatives"]["8-10"][0]   # tell a grown-up, or close it
# A line that names no action: the 11-13 template before ticket 27, which now names examples.
OPEN_NO_EXAMPLES = "What's one thing you could do if it happens again?"


def dialogue(*exchanges):
    """Turns as the controller records them: (educator line, child reply) pairs, the first one the
    opening line, then the EVALUATE turn."""
    turns = [Turn(DialogueState.INTERCEPT if i == 0 else DialogueState.INQUIRE, line, reply)
             for i, (line, reply) in enumerate(exchanges)]
    return turns + [Turn(DialogueState.EVALUATE, "[internal evaluation, no child-facing text]")]


def plan(*exchanges):
    return RulesAssessor().assess(dialogue(("Hey, can we talk for a sec?", "hmm"), *exchanges)).plan


def kind(*exchanges):
    return plan(*exchanges).kind


# -- constructed -------------------------------------------------------------------------------

@pytest.mark.parametrize("reply", [
    "I'll block them",
    "I should have closed it instead",          # a step the child should have taken
    "I closed it straight away",                # a step the child took
    "next time I will tell a teacher",
    "INSTEAD I just closed the chat",
    "I'd report it and then mute them",
])
def test_an_action_no_educator_line_offered_is_constructed(reply):
    assert kind((OPEN_NO_EXAMPLES, reply)) == "constructed"


def test_an_action_beyond_the_offered_options_is_constructed():
    assert kind((TWO_OPTIONS_8_10, "I'd block them and tell my mum")) == "constructed"


def test_a_plan_stated_before_the_educator_offered_it_stays_constructed():
    assert kind(("Can you tell me what you were doing just before?", "I'll tell my mum"),
                (TWO_OPTIONS_8_10, "the first one")) == "constructed"


# -- chosen --------------------------------------------------------------------------------------

@pytest.mark.parametrize("reply", [
    "I'd tell my mum",                          # an 8-10 child picks one of the two options
    "tell my dad",
    "close it",
    "I would turn it off and go play",          # a paraphrase of "close it and do something else"
    "the first one",
    "the second one",
    "both",
])
def test_picking_one_of_the_offered_options_is_chosen(reply):
    assert kind((TWO_OPTIONS_8_10, reply)) == "chosen"


def test_a_pick_from_examples_the_educator_named_is_chosen():
    line = "Some people block or report it. What could you do if it happens again?"
    assert kind((line, "I'd report it")) == "chosen"


@pytest.mark.parametrize("band", ["11-13", "14-15"])
def test_the_older_template_examples_make_a_step_from_them_chosen_and_any_other_step_constructed(band):
    # Ticket 27 and the analysis plan (consequences of decision A): naming examples means some older
    # children's plans count as chosen, not constructed.
    line = INQUIRE_TEMPLATES["alternatives"][band][0]
    assert kind((line, "I'd report it")) == "chosen"
    assert kind((line, "I'll block them")) == "constructed"


# Lines from the approved PP2 dataset (evidence/inquire/inquire_pp2_dataset_2026-11-28): two options of
# one kind of action are still a choice.
@pytest.mark.parametrize("line, reply", [
    ("Thanks for telling me, we can work it out together. Would you like to talk to a grown-up at home or a "
     "teacher you trust?", "I'd ask my teacher"),
    ("Stress can pile up, and you're not alone. Next time it builds up, would you reach out to an adult you "
     "trust or a counsellor?", "I'd talk to my mum"),
    ("You're thinking about what happened, do you want to talk to someone you trust or change what you share "
     "online?", "the second one"),
])
def test_two_options_of_one_kind_are_still_a_choice(line, reply):
    assert kind((line, reply)) == "chosen"


@pytest.mark.xfail(strict=True, reason="a phrase list: an option named without its action is not found")
def test_known_failure_a_bare_option():
    assert kind((TWO_OPTIONS_8_10, "a grown-up")) == "chosen"


def test_an_educator_line_that_reflects_the_childs_own_plan_back_does_not_make_it_echoed():
    assert kind(("Hey, can we talk for a sec?", "I'm going to tell my mom"),
                ("You're thinking about telling your mom, what were you doing before that?", "I'll tell my mom"),
                ) == "constructed"


# -- echoed --------------------------------------------------------------------------------------

@pytest.mark.parametrize("line, reply", [
    ("Telling an adult you trust could help. Would you do that?", "yeah I could tell my mom"),  # a paraphrase
    ("You could block them. What do you think?", "ok I'll block them"),
    ("Blocking them might help. Could you try that?", "yes"),
    ("Blocking them might help. Could you try that?", "I can do that"),
])
def test_repeating_the_one_plan_the_educator_proposed_is_echoed(line, reply):
    assert kind((line, reply)) == "echoed"


def test_a_proposal_in_an_earlier_line_still_makes_the_plan_echoed():
    assert kind(("Some kids block people who are mean. What might happen next?", "hmm"),
                ("What could you do next time?", "I'd block them")) == "echoed"


# -- none ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("reply", [
    "next time I will do exactly the same thing",   # the PP1 keywords fired on this
    "I couldn't stop watching",
    "I'll be careful",                              # not concrete (the outcome guide's example)
    "I could tell my mum but I won't",              # turned down
    "If I tell my mum she'll take my phone",        # only imagined
    "I won't tell anyone",                          # negated
    "I clicked a link by accident",
    "leave me alone",
    "ok",                                           # a bare yes to two options picks neither
    "yeah maybe",                                   # a hedged yes takes nothing up
])
def test_no_concrete_safer_action_of_the_childs_is_none(reply):
    assert kind((TWO_OPTIONS_8_10 if reply == "ok" else OPEN_NO_EXAMPLES, reply)) == "none"


def test_an_ordinal_pick_with_nothing_offered_is_none():
    assert kind((OPEN_NO_EXAMPLES, "the first one")) == "none"


# -- the session -------------------------------------------------------------------------------

def test_the_session_takes_the_strongest_plan_constructed_then_chosen_then_echoed():
    p = plan(("Blocking them might help. Could you try that?", "yes"),
             (OPEN_NO_EXAMPLES, "I'd also report it"))
    assert p.kind == "constructed" and p.reply_kinds == (None, "echoed", "constructed")


def test_each_reply_has_a_kind_or_none_in_transcript_order():
    p = plan((OPEN_NO_EXAMPLES, "I was gaming"), (TWO_OPTIONS_8_10, "close it"))
    assert p.reply_kinds == (None, None, "chosen")
    assert p.kind in PLAN_KINDS


@pytest.mark.parametrize("exchange, kind, ends", [
    ((OPEN_NO_EXAMPLES, "I'll block them"), "constructed", True),
    ((TWO_OPTIONS_8_10, "I'd tell my mum"), "chosen", True),
    (("You could block them. What do you think?", "ok I'll block them"), "echoed", True),
    ((TWO_OPTIONS_8_10, "the first one"), "chosen", False),                 # only pointed at
    (("Blocking them might help. Could you try that?", "yes"), "echoed", False),   # only agreed
    ((OPEN_NO_EXAMPLES, "I'll be careful"), None, False),
])
def test_inquire_ends_on_a_named_action_never_on_a_reply_that_only_points(exchange, kind, ends):
    # The end rule must read the reply alone: "yes" is a plan only after a line that proposed one, and
    # that line's wording differs by arm (spec story 11; the 16 Dec spec review).
    p = plan(exchange)
    assert (p.reply_kinds[-1], p.latest_reply_names_an_action) == (kind, ends)


def test_a_session_with_no_replies_has_no_plan():
    p = RulesAssessor().assess([]).plan
    assert (p.kind, p.reply_kinds, p.evidence, p.reply_actions) == ("none", (), [], ())
    assert p.latest_reply_names_an_action is False


def test_the_evidence_names_the_action_and_who_offered_it():
    assert plan((OPEN_NO_EXAMPLES, "I'll block them")).evidence == ['"I\'ll block them": block, not offered']
    assert plan((TWO_OPTIONS_8_10, "I'd tell my mum")).evidence == [
        f'"I\'d tell my mum": tell an adult, one of the options in "{TWO_OPTIONS_8_10}"']
    assert plan(("You could block them. What do you think?", "ok I'll block them")).evidence == [
        '"ok I\'ll block them": block, proposed in "You could block them. What do you think?"']
    assert plan((OPEN_NO_EXAMPLES, "I was gaming")).evidence == []


def test_self_regulation_is_only_a_constructed_plan():
    for exchanges, shown in [([(OPEN_NO_EXAMPLES, "I'll block them")], True),
                             ([(TWO_OPTIONS_8_10, "I'd tell my mum")], False),
                             ([("You could block them. What do you think?", "ok I'll block them")], False),
                             ([(OPEN_NO_EXAMPLES, "I'll be careful")], False)]:
        result = RulesAssessor().assess(dialogue(("Hey, can we talk for a sec?", "hmm"), *exchanges))
        assert result.constructed_plan is shown, exchanges
