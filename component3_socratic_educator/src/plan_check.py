"""
The session's plan (ticket 04; spec stories 22, 23): constructed, chosen, echoed or none.

- constructed: the child states a concrete safer action that no earlier educator line had offered.
- chosen: the child picks one of the options an educator line offered (two or more actions, or "... or ...?").
- echoed: the child repeats or agrees to the one action an educator line proposed.
- none: the child stated no concrete safer action of their own.

Only a constructed plan is `self_regulation_shown`. Every arm uses this one check, as every arm uses
derive_emotional_state: the arm's stance label says whether the child turned the step down (sustain
talk, discord, disengaged), and the educator lines say who thought of it. A step the child took ("I
closed it") or should have taken ("I should have told my mum") counts.

ACTIONS is deliberately narrower than the change-talk phrases (emotion_rules.CHANGE): change talk is
the child's stance toward any safer step, "I'll be careful" included; a plan needs a concrete one.

An action is one of the safer steps in ACTIONS, so a paraphrase ("tell my mom" for "telling an adult
you trust") is the same action. In a reply it counts only if the child asserts it, not negated ("I
won't tell") or only imagined ("if I tell my mum"); in an educator line any mention offers it, a
hypothetical one too ("what if you told your mum?"), so a doubtful case is never counted as the
child's own. Like the rules arm, it is a phrase list: an action worded outside it is not found (a
known limit), and "be careful" is not concrete, as the raters' outcome guide says.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Sequence

from . import emotion_rules
from .codebook import STANCE

if TYPE_CHECKING:
    from .assessor import ReplyAssessment
    from .fsm_controller import Turn

PLAN_KINDS = ("constructed", "chosen", "echoed", "none")   # strongest first
# Stances that turn the step down, so an action named in the reply is not a plan.
_NOT_A_PLAN = ("sustain_talk", "discord", "disengaged")

_ADULT = (r"(?:my |a |an |the |your |their )?(?:\w+ )?(?:mum|mom|mummy|mommy|mama|dad|daddy|parents?|grown-?ups?"
          r"|adults?|teachers?|someone|somebody|grandma|grandpa|gran|nan|nana|granny|aunt(?:ie|y)?|uncle|brother"
          r"|sister|carer|counsell?or|coach|family)")
_TELL = (r"(?:tell|tells|told|telling|talk(?:s|ed|ing)? to|speak(?:s|ing)? to|spoke to|ask(?:s|ed|ing)?"
         r"|show(?:s|ed|ing)?|go(?:es|ing)? to|went to|get(?:ting)?|got|reach(?:es|ed|ing)? out to)")
_THING = r"(?:it|that|this|the \w+|my \w+)"
# The safer steps, by the name the evidence gives them; the 11-13 and 14-15 model lines name these examples.
ACTIONS = {
    "tell an adult": re.compile(rf"\b(?:{_TELL} {_ADULT}|trusted adult|get(?:ting)? help)\b"),
    "close it": re.compile(
        rf"\b(?:clos(?:e|es|ed|ing)|exit(?:s|ed|ing)?|shut(?:ting)? {_THING}|(?:turn|switch)(?:s|ed|ing)? "
        rf"(?:{_THING} )?off|log(?:s|ged|ging)? (?:off|out)|put(?:ting)? {_THING} (?:down|away)"
        rf"|look(?:s|ed|ing)? away|stop(?:s|ped|ping)? (?:watching|playing|scrolling|looking|using it)"
        rf"|(?:leave|leaving|left) (?:the|that) (?:app|game|site|chat|page|video|group|server)"
        rf"|scroll(?:s|ed|ing)? past|skip(?:s|ped|ping)? (?:it|past)|(?:do|play|watch) something else)\b"),
    "block": re.compile(r"\bblock(?:s|ed|ing)?\b"),
    "report": re.compile(r"\breport(?:s|ed|ing)?\b"),
    "mute": re.compile(r"\b(?:mut(?:e|es|ed|ing)|unfollow(?:s|ed|ing)?|unfriend(?:s|ed|ing)?)\b"),
    "delete": re.compile(r"\b(?:delet(?:e|es|ed|ing)|remov(?:e|es|ed|ing)|uninstall(?:s|ed|ing)?)\b"),
    "ignore": re.compile(r"\bignor(?:e|es|ed|ing)\b"),
    "change settings": re.compile(r"\b(?:settings|private account|make (?:it|my account) private|not interested"
                                  r"|chang(?:e|es|ed|ing) what (?:the app|it|they|you|i) (?:shows?|shares?|posts?))\b"),
}
# A line offers a choice when it names two or more actions, or names one and asks "... or ...?" (two of the
# same kind: "a grown-up at home or a teacher you trust"). Only the alternatives move may ask that (S4).
_OR = re.compile(r"\bor\b")
# A reply that points at an offered option instead of naming it: an ordinal or "both" picks from a choice;
# a yes or "I can do that" takes up the one action proposed.
_PICK = re.compile(r"\b(?:(?:the )?(?:first|second|last|other) (?:one|option|thing|idea)|the (?:first|second)"
                   r"|that one|this one|both)\b")
_AGREE = re.compile(r"^\W*(?:yes|yeah|yep|yup|ok|okay|sure|alright)\b|\b(?:do|try) (?:that|this|it)\b")
# A hedged yes ("yeah maybe") takes nothing up.
_HEDGE = re.compile(r"\b(?:maybe|might|perhaps|i guess|probably|not sure|dunno|idk|i don't know)\b")


@dataclass(frozen=True)
class PlanAssessment:
    kind: str                               # one of PLAN_KINDS
    evidence: list[str]                     # why, for each reply of that kind; empty for none
    reply_kinds: tuple[Optional[str], ...]  # each child reply's kind, None for no plan, in transcript order
    # The safer actions each reply itself names as a plan, in transcript order; empty for a reply that only
    # points at an offered option ("yes", "the first one") or states no plan.
    reply_actions: tuple[tuple[str, ...], ...] = ()

    @property
    def latest_reply_names_an_action(self) -> bool:
        """INQUIRE's end rule (FSMController.inquire_loop): the child's latest reply names a concrete safer
        action as a plan. It reads only the reply, never who offered the action, so the educator's wording,
        which differs by arm, cannot change where INQUIRE ends (spec story 11)."""
        return bool(self.reply_actions) and bool(self.reply_actions[-1])


def actions(text: str, asserted: bool = True) -> list[str]:
    """The safer steps `text` names, in ACTIONS order. `asserted`: only those not negated ("I won't
    tell") and not only imagined ("if I tell"), as for a child's reply; otherwise any mention."""
    text = emotion_rules.normalise(text)
    return [name for name, pattern in ACTIONS.items()
            if (emotion_rules.stated(pattern, text) if asserted else pattern.search(text))]


def _kind_of(reply: str, stance: str, lines: list[str]) -> tuple[Optional[str], str, list[str]]:
    """One reply's plan kind, its evidence and the actions it names; `lines` are the educator lines up to
    the one it answers."""
    if stance in _NOT_A_PLAN:
        return None, "", []
    named = actions(reply)
    offered = [actions(line, asserted=False) for line in lines]
    if named:
        not_offered = [a for a in named if not any(a in o for o in offered)]
        if not_offered:
            return "constructed", f'"{reply}": {" and ".join(not_offered)}, not offered', named
        line, options = next((line, o) for line, o in zip(reversed(lines), reversed(offered))
                             if any(a in o for a in named))
        choice = _is_choice(line, options)
    else:
        line, options = lines[-1], offered[-1]
        choice = _is_choice(line, options)
        text = emotion_rules.normalise(reply)
        agrees = emotion_rules.stated(_AGREE, text) and not _HEDGE.search(text)
        if not ((choice and emotion_rules.stated(_PICK, text)) or (options and not choice and agrees)):
            return None, "", []
    named_part = f"{' and '.join(named)}, " if named else ""
    if choice:
        return "chosen", f'"{reply}": {named_part}one of the options in "{line}"', named
    return "echoed", f'"{reply}": {named_part}proposed in "{line}"', named


def _is_choice(line: str, options: list[str]) -> bool:
    return len(options) >= 2 or bool(options and _OR.search(line.lower()))


def assess_plan(turns: Sequence[Turn], replies: Sequence[ReplyAssessment]) -> PlanAssessment:
    """The session's plan from its turns and the arm's labels for each child reply (one per answered
    turn, in order). The session takes its strongest reply: constructed, then chosen, then echoed."""
    lines: list[str] = []
    kinds, evidence, named = [], [], []
    answered = iter(replies)
    for turn in turns:
        if turn.child_response is None:
            continue
        lines.append(turn.system_text)
        kind, why, reply_actions = _kind_of(turn.child_response, next(answered).labels.get(STANCE, ""), lines)
        kinds.append(kind)
        evidence.append(why)
        named.append(tuple(reply_actions))
    session = next((k for k in PLAN_KINDS if k in kinds), "none")
    return PlanAssessment(session, [why for k, why in zip(kinds, evidence) if k == session], tuple(kinds),
                          tuple(named))
