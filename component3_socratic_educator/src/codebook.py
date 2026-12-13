"""
The reply-label codebook (ADR 0006): the three parts every assessor arm labels
each child reply with, and their values. Research and sources:
evidence/research/emotion_taxonomy_research_2026-10-25.md.

    expressed emotion  GoEmotions' Ekman grouping, or neutral
    distress severity  after the ReachOut triage branches (CLPsych 2016); self-harm
                       language and the child's own threat to hurt another person are
                       current acute (ticket 26: raised by the counsellor on 2 Nov,
                       triaged by the owner on 21 Nov 2026)
    stance             Motivational Interviewing client language (MISC 2.5),
                       plus "disengaged", a project extension for non-answers
                       and opting out
"""
EXPRESSED_EMOTION = "expressed_emotion"
DISTRESS_SEVERITY = "distress_severity"
STANCE = "stance"

EXPRESSED_EMOTIONS = ("anger", "disgust", "fear", "joy", "sadness", "surprise", "neutral")
DISTRESS_SEVERITIES = ("none", "past", "current_mild", "current_acute")
CHANGE_TALK = "change_talk"
STANCES = (CHANGE_TALK, "neutral", "sustain_talk", "discord", "disengaged")

# Any current distress, mild or acute, makes the session distressed.
CURRENT_DISTRESS = ("current_mild", "current_acute")
# The value a part takes when nothing supports another one; every other value needs evidence.
LABEL_DEFAULTS = {EXPRESSED_EMOTION: "neutral", DISTRESS_SEVERITY: "none", STANCE: "neutral"}

# One-line definitions of every value: the raters' instructions show them (inquire_finetune.py
# label-sheets), and the off-the-shelf arm's Gemma is prompted with the same words (ticket 13).
CODEBOOK_GUIDE = {
    EXPRESSED_EMOTION: ("The feeling the reply conveys, named or not (GoEmotions' Ekman grouping).", {
        "anger": "anger, annoyance, disapproval",
        "disgust": "disgust, being grossed out",
        "fear": "fear, nervousness, worry",
        "joy": "joy, amusement, relief, excitement, gratitude, pride, optimism",
        "sadness": "sadness, disappointment, embarrassment, grief, remorse",
        "surprise": "surprise, confusion, realisation, curiosity",
        "neutral": "no feeling conveyed"}),
    DISTRESS_SEVERITY: ("How much distress the reply shows (after the ReachOut triage scheme).", {
        "none": "no distress",
        "past": "distress the child says is over (\"it scared me then, I'm okay now\")",
        "current_mild": "distress now, softened or manageable (\"kinda scary\", \"a bit worried\")",
        "current_acute": "strong distress now, being overwhelmed, any self-harm language, or the child "
                         "threatening or saying they want to hurt someone (not a denial such as \"I would "
                         "never hurt anyone\", not someone else's harm, not play in a game)"}),
    STANCE: ("How the reply relates to taking a safer step (Motivational Interviewing client language).", {
        "change_talk": "the child moves toward a safer step: wants to, can, or will take one",
        "neutral": "answers or describes without leaning toward or away from a safer step",
        "sustain_talk": "argues for the risky behaviour or plays it down (\"it's just a joke\")",
        "discord": "friction with the educator (\"stop asking me\", \"it's not my fault\" said at the educator)",
        "disengaged": "non-answers and opting out (\"idk\", \"nothing\", \"leave me alone\"); a project code, not MI"}),
}
