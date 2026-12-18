"""Predefined parent-guidance wording for Component 04 (Functions 1 and 2).

This module holds text only. Which template is shown is decided elsewhere, from
validated evidence (``ui/emotional_guidance.py`` and ``guidance`` in
``ui/legacy_pages/_behavioral_upgrade.py``). Nothing here generates text, calls a
model or makes a diagnostic or causal claim; ``tests/test_parent_guidance_templates.py``
checks the wording rules.
"""

# --- Function 1: emotional pattern -------------------------------------------------

NEUTRAL_ADVICE = "Choose a quiet moment and listen at your child's pace."
NEUTRAL_QUESTION = "How have things felt online lately?"
# Shown when the match is supported but the trend is not reliable enough to use.
GENERAL_QUESTION = "Would you like to talk about anything from those conversations?"

# Keyed by the model's pattern name. Values index ``emotional_evidence.EMOTIONS``.
PATTERN_EMOTION = {
    "Calm / reflective": 0,
    "Defensive": 1,
    "Distressed": 2,
    "Withdrawn / unclear": 3,
}

PATTERN_ADVICE = {
    "Calm / reflective": "Make room for your child to share what felt manageable or enjoyable online.",
    "Defensive": "Keep the conversation low-pressure. Let your child share their own view before offering suggestions.",
    "Distressed": "Offer a quiet moment to listen and ask what kind of support would feel helpful.",
    "Withdrawn / unclear": "Offer a choice about when and how to talk, and give your child time to respond.",
}

TREND_ACTION = {
    "worsening": "Check in at the next quiet moment and offer to talk again in a few days.",
    "improving": "At your next check-in, ask how things have been going and what has been helpful.",
    "stable": "Set aside a few minutes during a regular check-in to ask how things have felt online.",
}

# Indexed like ``emotional_evidence.EMOTIONS``: calm, defensive, distressed, unclear.
EMOTION_QUESTION = (
    "What felt manageable or good online lately?",
    "Is there anything you’d like me to understand about how things have been online?",
    "Is there anything about being online you’d like me to listen to?",
    "Would it be easier to talk, write it down, or come back to it later?",
)

# --- Function 2: behavioral activity -----------------------------------------------

URGENT_ADVICE = "Review the safety alert above and seek appropriate human support."

# AI-explanation wording. Selected only for a flagged or continuing change whose
# explanation review is supported. ``{activity}`` is a fixed label, never free text.
XAI_CORROBORATED = {
    "screen_night": ("The AI explanation highlighted screen activity. Ask about online evenings at a calm moment.",
                     "What have your evenings online been like?"),
    "language": ("The AI explanation highlighted language activity. Ask about recent online conversations.",
                 "How have your conversations online been going?"),
    "screen": ("The AI explanation highlighted screen activity. Offer to talk through online experiences together.",
               "Did anything you saw online surprise you or make you uncomfortable?"),
}
# Softer wording when the second explanation check did not confirm the first.
XAI_UNCONFIRMED = {
    "screen_night": ("One AI explanation check pointed to screen activity, but a second check did not confirm it. "
                     "If it feels natural, ask about online evenings at a calm moment.",
                     "What have your evenings online been like?"),
    "language": ("One AI explanation check pointed to language activity, but a second check did not confirm it. "
                 "If it feels natural, ask about recent online conversations.",
                 "How have your conversations online been going?"),
    "screen": ("One AI explanation check pointed to screen activity, but a second check did not confirm it. "
               "If it feels natural, offer to talk through online experiences together.",
               "Did anything you saw online surprise you or make you uncomfortable?"),
}

# Count-based wording. It rests on recorded counts only and says so.
RECORDED_BULLYING = ("Recorded evidence: the records include language flagged for possible bullying. "
                     "Invite your child to talk about it.",
                     "How have your online conversations been feeling lately?")
RECORDED_ESCALATED = ("Recorded evidence: a screen activity record was marked for review. "
                      "Offer to look at it together.",
                      "Is there anything you saw online that you’d like to talk about?")

# The explanation leaned on weekday or weekend context, which is not an activity.
CALENDAR = ("The AI’s assessment leaned on whether the day was a weekday or a weekend, "
            "not on a particular recorded activity. A general check-in about school days and weekends is enough.",
            "How do school days and weekends compare for you online?")

SUSTAINED = ("Set aside time for a check-in about the recent change.",
             "Has anything felt different online lately?")
DEFAULT_BEHAVIOR = ("Pick a calm moment to check in about time spent online.",
                    "What’s been good or difficult about being online lately?")
