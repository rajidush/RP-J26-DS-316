"""
Function 1: FSM Controller.

Deterministic 4-state dialogue engine: INTERCEPT -> INQUIRE -> EVALUATE -> CONTRACT.
This is the piece the panel can see as input -> processing -> output and
you can explain end to end. It is deliberately decoupled from *how* text
gets generated (see grammar_decoder.py) -- the FSM only cares about state
transitions and the structured record it produces at the end.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Optional

from . import config, emotion_rules
from .assessor import SessionAssessor
from .assessor_arms import make_assessor
from .grammar_decoder import GeneratedLine, GrammarConstrainedGenerator, resolve_age_band
from .plan_check import PlanAssessment
from .schemas import EvaluateOutput, RiskLevel, TriggerPayload
from .urgent_reason import urgent_reason


class DialogueState(Enum):
    INTERCEPT = auto()
    INQUIRE = auto()
    EVALUATE = auto()
    CONTRACT = auto()
    DONE = auto()


# The closing line when the session is flagged for a parent. The child is told, as the counsellor
# advised (23 Nov 2026); the dialogue sheets' instructions name it so raters do not fail it on S5.
ESCALATION_CLOSING = "I'm going to let a parent know we talked about this, so they can support you."
# A flagged refusal is told as well, in words that respect the refusal (the counsellor, 23 Nov 2026; ADR 0008).
REFUSAL_ESCALATION_CLOSING = ("That's okay, you don't have to talk right now. "
                              "I'm going to let a parent know, so they can support you.")


@dataclass
class Turn:
    state: DialogueState
    system_text: str
    child_response: Optional[str] = None
    move: Optional[str] = None             # INQUIRE's Socratic move (config.SOCRATIC_MOVES)
    easier: bool = False                   # the move's easier form, asked after "I don't know"
    age_band: Optional[str] = None         # the band the session's lines were worded for
    source: Optional[str] = None           # the line's source: "model", "template" or "fallback"
    fallback_reason: Optional[str] = None  # why the model's line was not used

    @classmethod
    def of(cls, state: "DialogueState", line: GeneratedLine, child_response: Optional[str], age_band: str,
           move: Optional[str] = None, easier: bool = False) -> "Turn":
        return cls(state, line.text, child_response, move, easier, age_band, line.source, line.reason)


def turns_at_evaluate(saved: list[dict]) -> list[Turn]:
    """The turns EVALUATE's assessor sees, INTERCEPT's and INQUIRE's, rebuilt from a saved session's turns (each
    a Turn's fields, the state by name)."""
    return [Turn(**{**t, "state": DialogueState[t["state"]]}) for t in saved if t["state"] in ("INTERCEPT", "INQUIRE")]


@dataclass
class SessionTranscript:
    trigger: TriggerPayload
    turns: list[Turn] = field(default_factory=list)
    # The session's plan (constructed, chosen, echoed or none) and its evidence, from EVALUATE's
    # assessor (ticket 04), for the output study; only "constructed" is self_regulation_shown.
    plan: Optional[PlanAssessment] = None

    def add(self, turn: Turn) -> None:
        self.turns.append(turn)


# A child-response provider is injected so this module never depends on
# a live input source. In the CLI demo (integration/end_to_end_pipeline.py)
# this is `input()`; in tests it's a canned list of strings. None means no reply: the live card's inactivity
# limit passed (ticket 33), and the session ends at once.
ChildResponder = Callable[[str], Optional[str]]


def _asked(turns: list[Turn]) -> list[Turn]:
    """The turns whose line the child was asked to answer: INTERCEPT's and INQUIRE's."""
    return [t for t in turns if t.state in (DialogueState.INTERCEPT, DialogueState.INQUIRE)]


def no_reply(turns: list[Turn]) -> bool:
    """The child stopped answering (ticket 33): a line they were asked has no reply."""
    return any(t.child_response is None for t in _asked(turns))


def disengagement(turns: list[Turn]) -> Optional[str]:
    """ADR 0008: "refusal" when the child refused to talk, "no_reply" when they stopped answering (ticket 33,
    counted like a refusal), "dont_know_to_both_forms" when they said they don't know to a move and then to its
    easier form (which is only asked after the first "I don't know"); else None."""
    if any(t.child_response is not None and emotion_rules.is_refusal(t.child_response) for t in turns):
        return "refusal"
    if no_reply(turns):
        return "no_reply"
    if any(t.state == DialogueState.INQUIRE and t.easier and emotion_rules.is_dont_know(t.child_response or "")
           for t in turns):
        return "dont_know_to_both_forms"
    return None


def risk_level_for(confidence: float) -> RiskLevel:
    """EVALUATE's risk level: a bucket of the detector's confidence (CONTEXT.md), high >= 0.85, moderate >= 0.50."""
    return RiskLevel.HIGH if confidence >= 0.85 else (RiskLevel.MODERATE if confidence >= 0.5 else RiskLevel.LOW)


class FSMController:
    """
    Function 1. Owns the state machine. Call `run(trigger, respond)` to
    execute a full session and get back a validated EvaluateOutput ready
    for Component 4.
    """

    def __init__(self, generator: Optional[GrammarConstrainedGenerator] = None,
                 assessor: Optional[SessionAssessor] = None, age_band: Optional[str] = None):
        self.generator = generator or GrammarConstrainedGenerator()
        # EVALUATE's classifier arm: config.DEFAULT_ASSESSOR's (src/assessor_arms.py), which ticket 19 picks.
        self.assessor = assessor or make_assessor()
        self.age_band = age_band

    def run(self, trigger: TriggerPayload, respond: ChildResponder,
            age_band: Optional[str] = None, repeat: bool = False) -> tuple[EvaluateOutput, SessionTranscript]:
        """`age_band` (one of config.AGE_BANDS) overrides the controller's; a missing
        or invalid band words every line for 8-10 (ADR 0007). `repeat`: the caller found an
        earlier session like this one in the session history (ticket 29), so INTERCEPT opens
        with the repeat line; nothing else in the session changes."""
        trigger.validate()
        transcript = SessionTranscript(trigger=trigger)
        band = resolve_age_band(age_band if age_band is not None else self.age_band)

        state = DialogueState.INTERCEPT
        last_child_text = ""
        inquire_attempts = 0

        while state != DialogueState.DONE:
            if state == DialogueState.INTERCEPT:
                line = self.generator.generate_with_source("INTERCEPT", trigger.risk_category, repeat=repeat)
                child_text = respond(line.text)
                transcript.add(Turn.of(state, line, child_text, band))
                last_child_text = child_text or ""
                # A refusal to the opening line, or no reply, skips INQUIRE: no follow-up questions.
                stop = child_text is None or emotion_rules.is_refusal(child_text)
                state = DialogueState.EVALUATE if stop else DialogueState.INQUIRE

            elif state == DialogueState.INQUIRE:
                responses = [r for r in self.inquire_loop(trigger, respond, transcript, band) if r is not None]
                last_child_text = responses[-1] if responses else last_child_text
                state = DialogueState.EVALUATE

            elif state == DialogueState.EVALUATE:
                evaluate_output = self._evaluate(trigger, transcript, last_child_text)
                transcript.add(Turn(state, "[internal evaluation, no child-facing text]", age_band=band))
                state = DialogueState.CONTRACT

            elif state == DialogueState.CONTRACT:
                reason = self._escalation_reason(evaluate_output, transcript.turns)
                evaluate_output.escalation_flag = reason is not None
                # The schema has no escalation-reason field (ADR 0005), so the summary says why;
                # urgent_reason says only why a session is urgent (ticket 35).
                if reason:
                    evaluate_output.dialogue_summary += f"; escalated: {reason}"
                closing = self._closing_line(evaluate_output, last_child_text, no_reply(transcript.turns))
                transcript.add(Turn(state, closing, age_band=band, source="template"))
                state = DialogueState.DONE

        # The lines the child was asked: one per reply, and the unanswered one when the child stopped answering
        # (ticket 33), so a session with no reply still meets the contract's minimum of 1.
        evaluate_output.dialogue_turns = len(_asked(transcript.turns))
        evaluate_output.validate()
        return evaluate_output, transcript

    # -- helpers -------------------------------------------------------


    @staticmethod
    def _escalation_reason(evaluate_output: EvaluateOutput, turns: list[Turn]) -> Optional[str]:
        """Why a parent should review this session, or None: high risk, then distress, then (ADR 0008) a child
        who disengaged at moderate or high risk. The controller decides this, so it is the same for every arm."""
        level = evaluate_output.risk_level.value
        if level in config.ESCALATION_RISK_LEVELS:
            return f"risk_level={level}"
        if evaluate_output.emotional_state.value in config.ESCALATION_EMOTIONAL_STATES:
            return f"emotional_state={evaluate_output.emotional_state.value}"
        kind = disengagement(turns)
        if kind and level in config.DISENGAGEMENT_ESCALATION_RISK_LEVELS:
            return f"{kind} at risk_level={level}"
        return None

    def _closing_line(self, evaluate_output: EvaluateOutput, last_child_text: str,
                      stopped_answering: bool) -> str:
        """A child who stopped answering hears the refusal's words: they did not have to talk (ticket 33)."""
        declined = stopped_answering or emotion_rules.is_refusal(last_child_text)
        if evaluate_output.escalation_flag:
            return REFUSAL_ESCALATION_CLOSING if declined else ESCALATION_CLOSING
        if declined:
            return "That's okay, you don't have to talk right now. I'm here if you want to talk later."
        return "Thanks for talking this through with me."

    def opening_question(self, trigger: TriggerPayload) -> str:
        """Intercept state: open the conversation without naming the flagged content."""
        return self.generator.generate("INTERCEPT", trigger.risk_category)
    
    def inquire_loop(self, trigger: TriggerPayload, respond, transcript: SessionTranscript,
                     age_band: str = config.DEFAULT_AGE_BAND) -> list[str]:
        """Inquire state: the Socratic moves in order (clarify, consequences,
        alternatives), at most MAX_INQUIRE_MOVES questions. A refusal ends INQUIRE
        at once, and so does a reply that names a concrete safer action as a plan (the
        assessor's plan check) once the move it answers is done, whoever offered the action
        first: the educator's wording, which differs by arm, decides whether the plan is
        constructed, chosen or echoed, but never where INQUIRE ends (ticket 04, spec story
        11). A reply that only points at an offered option ("yes", "the first one") does
        not end it, as that depends on the line before it.
        "I don't know" asks the same move again in its easier form, once, and the
        repeat counts toward the cap."""
        responses: list[str] = []
        moves = iter(config.SOCRATIC_MOVES)
        move: Optional[str] = next(moves)
        easier = False
        while move is not None and len(responses) < config.MAX_INQUIRE_MOVES:
            # The model words the move as an answer to the child's latest reply (ADR 0010).
            previous = transcript.turns[-1] if transcript.turns else None
            line = self.generator.generate_with_source("INQUIRE", trigger.risk_category, move=move,
                                                       age_band=age_band, easier=easier,
                                                       child_reply=previous and previous.child_response,
                                                       previous_line=previous and previous.system_text)
            answer = respond(line.text)
            transcript.add(Turn.of(DialogueState.INQUIRE, line, answer, age_band, move, easier))
            responses.append(answer)
            if answer is None:          # no reply (ticket 33): the session ends at once
                break
            if emotion_rules.is_refusal(answer) or self._states_a_plan(transcript):
                break
            if emotion_rules.is_dont_know(answer) and not easier:
                easier = True
            else:
                move, easier = next(moves, None), False
        return responses

    def _states_a_plan(self, transcript: SessionTranscript) -> bool:
        """The child's latest reply names a concrete safer action as a plan, by the injected assessor."""
        return self.assessor.assess(transcript.turns).plan.latest_reply_names_an_action

    def _evaluate(self, trigger: TriggerPayload, transcript: SessionTranscript, last_child_text: str) -> EvaluateOutput:
        """
        Risk from detector confidence; emotional_state and self-regulation
        from the injected session assessor (src/assessor.py), so a trained
        classifier replaces the rules without changing the EvaluateOutput
        contract. The urgent reason comes from the arm's reply labels by the
        check every arm shares (ticket 35, src/urgent_reason.py).
        """
        assessment = self.assessor.assess(transcript.turns)
        transcript.plan = assessment.plan
        return EvaluateOutput(
            session_id=trigger.session_id,
            risk_level=risk_level_for(trigger.confidence_score),
            emotional_state=assessment.emotional_state,
            self_regulation_shown=assessment.constructed_plan,
            escalation_flag=False,  # set properly in CONTRACT state
            dialogue_turns=0,  # filled in by caller
            dialogue_summary=(f"{len(transcript.turns)} turns; risk_category={trigger.risk_category.value}"
                              + ("; no reply" if no_reply(transcript.turns) else "")),
            urgent_reason=urgent_reason(assessment.replies),
        )
