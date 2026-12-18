"""Wording-safety checks for the predefined parent-guidance templates."""
import re

import pytest

from ui import parent_guidance_templates as templates

BANNED = re.compile(
    r"\b(because|cause[sd]?|due to|diagnos\w*|disorder\w*|depress\w*|anxi\w*|abus\w*|danger\w*|"
    r"alarm\w*|emergenc\w*|panic\w*|must|immediately|serious\w*|severe\w*|sick\w*|illness\w*|"
    r"clinical\w*|therap\w*|treatment|risk\w*|blame\w*|fault\w*|trouble\w*|wrong\w*|"
    r"prove[sd]?|definite\w*|certain\w*|obvious\w*)\b", re.IGNORECASE)


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from strings(item)


def all_templates():
    for name in dir(templates):
        if name.isupper() and name != "PATTERN_EMOTION":
            yield name, list(strings(getattr(templates, name)))


def questions():
    yield templates.NEUTRAL_QUESTION
    yield templates.GENERAL_QUESTION
    yield from templates.EMOTION_QUESTION
    for group in (templates.XAI_CORROBORATED, templates.XAI_UNCONFIRMED):
        yield from (pair[1] for pair in group.values())
    for pair in (templates.RECORDED_BULLYING, templates.RECORDED_ESCALATED, templates.CALENDAR,
                 templates.SUSTAINED, templates.DEFAULT_BEHAVIOR):
        yield pair[1]


@pytest.mark.parametrize("name,texts", list(all_templates()))
def test_templates_avoid_diagnostic_causal_or_alarming_wording(name, texts):
    assert texts
    for text in texts:
        assert not BANNED.search(text), (name, text)
        assert text == text.strip() and "  " not in text


@pytest.mark.parametrize("question", list(questions()))
def test_questions_are_single_parent_to_child_questions(question):
    assert question.endswith("?") and question.count("?") == 1


def test_every_pattern_and_trend_has_wording():
    assert set(templates.PATTERN_ADVICE) == set(templates.PATTERN_EMOTION)
    assert set(templates.TREND_ACTION) == {"worsening", "improving", "stable"}
    assert len(templates.EMOTION_QUESTION) == 4
    assert sorted(templates.PATTERN_EMOTION.values()) == [0, 1, 2, 3]


def test_unconfirmed_wording_is_softer_and_covers_the_same_cases():
    assert templates.XAI_UNCONFIRMED.keys() == templates.XAI_CORROBORATED.keys()
    for key, (advice, question) in templates.XAI_UNCONFIRMED.items():
        assert "did not confirm" in advice
        assert question == templates.XAI_CORROBORATED[key][1]


def test_recorded_evidence_wording_is_labelled_and_makes_no_ai_claim():
    for advice, _ in (templates.RECORDED_BULLYING, templates.RECORDED_ESCALATED):
        assert advice.startswith("Recorded evidence:")
        assert not re.search(r"\bAI\b", advice)
