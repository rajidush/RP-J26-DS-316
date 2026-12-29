"""
The session's urgent reason (ticket 35): why a parent is needed at once, as a category only, never the child's
words. Component 4 raises an urgent alert for these sessions only, because escalation_flag also marks mild distress.

A session is urgent when its arm labels a reply current acute (the codebook's distress severity). That reply's own
words then name the reason, by the rules arm's phrase lists (src/emotion_rules.py): self-harm wording gives
self_harm, the child's own threat to hurt someone gives harm_to_others, and anything else (overwhelm, panic, or a
model arm's current acute reply with no known phrase) gives acute_distress. Several reasons give the most severe,
in that order.

Every arm uses this one check, as every arm uses the emotional-state rule and the plan check, so it never changes a
label: an arm that misses a self-harm reply misses its urgency too, which ticket 19 measures. A current acute reply
makes the session distressed, so an urgent session is always escalated.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

from . import emotion_rules
from .codebook import DISTRESS_SEVERITY
from .schemas import UrgentReason

if TYPE_CHECKING:
    from .assessor import ReplyAssessment

# Most severe first (ticket 35, decision 2).
_PRECEDENCE = (UrgentReason.SELF_HARM, UrgentReason.HARM_TO_OTHERS, UrgentReason.ACUTE_DISTRESS)


def _reason_of(reply: str) -> UrgentReason:
    if emotion_rules.names_self_harm(reply):
        return UrgentReason.SELF_HARM
    if emotion_rules.threatens_others(reply):
        return UrgentReason.HARM_TO_OTHERS
    return UrgentReason.ACUTE_DISTRESS


def urgent_reason(replies: Sequence[ReplyAssessment]) -> UrgentReason:
    """The session's urgent reason from an arm's reply labels; NONE when no reply is labelled current acute."""
    reasons = {_reason_of(r.reply) for r in replies if r.labels.get(DISTRESS_SEVERITY) == "current_acute"}
    return next((reason for reason in _PRECEDENCE if reason in reasons), UrgentReason.NONE)
