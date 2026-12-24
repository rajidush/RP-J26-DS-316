"""Regression coverage for the original Function 02 guidance selection order."""
import numpy as np
import pandas as pd
import pytest

from component4_profiling_xai.src.behavioral_explanation_reliability import Review
from component4_profiling_xai.src.behavioral_profile import ANCHORS
from test_ui_pages import run_page, visible_main_text
from ui.legacy_pages import _behavioral_upgrade as page
from ui.legacy_pages._behavioral_upgrade import guidance


def row(**counts):
    return pd.Series({**dict.fromkeys(ANCHORS, 0.0), **counts})


def supported(group):
    return Review("supported", group)


def test_urgent_guidance_precedes_all_other_conditions():
    advice, question = guidance(row(screen_night_incidents=1), supported("Screen activity"),
                                True, urgent=True)
    assert advice == "Review the safety alert above and seek appropriate human support."
    assert question is None


@pytest.mark.parametrize("group,field,phrase", [
    ("Screen activity", "screen_night_incidents", "online evenings"),
    ("Language activity", "language_flags", "online conversations"),
    ("Screen activity", "screen_incidents", "talk through online experiences"),
])
def test_supported_focus_and_recorded_count_select_original_guidance(group, field, phrase):
    advice, question = guidance(row(**{field: 1}), supported(group), False)
    assert phrase in advice
    assert question


def test_supported_focus_branch_order_is_preserved():
    advice, _ = guidance(
        row(screen_night_incidents=1, language_flags=1, screen_incidents=1,
            language_bullying_flags=1, screen_escalated_incidents=1),
        supported("Screen activity"), False,
    )
    assert "online evenings" in advice


@pytest.mark.parametrize("review", [None, Review("limited"), Review("conflicting"), Review("invalid")])
def test_non_supported_review_falls_through_to_recorded_count_guidance(review):
    advice, _ = guidance(row(language_bullying_flags=1), review, False)
    assert advice == "The records include language flagged for possible bullying. Invite your child to talk about it."


def test_recorded_count_order_precedes_sustained_guidance():
    advice, question = guidance(row(language_bullying_flags=1, screen_escalated_incidents=1),
                                Review("invalid"), True)
    assert "language flagged for possible bullying" in advice
    assert question == "How have your online conversations been feeling lately?"


def test_sustained_and_default_messages_remain_the_original_fallbacks():
    assert guidance(row(), None, True) == (
        "Set aside time for a check-in about the recent change.",
        "Has anything felt different online lately?",
    )
    assert guidance(row(), None, False) == (
        "Pick a calm moment to check in about time spent online.",
        "What’s been good or difficult about being online lately?",
    )


def test_calendar_review_does_not_add_a_guidance_branch():
    assert guidance(row(), supported("Calendar context"), False) == guidance(row(), None, False)
    assert guidance(row(), supported("Calendar context"), True) == guidance(row(), None, True)


def test_nonpositive_or_missing_counts_do_not_select_recorded_guidance():
    advice, question = guidance(
        row(language_bullying_flags=0, screen_escalated_incidents=np.nan), None, False,
    )
    assert advice.startswith("Pick a calm moment")
    assert question == "What’s been good or difficult about being online lately?"


def test_behavioral_page_wires_original_guidance_signature_and_renders_result(temp_db, monkeypatch):
    calls = []
    original = page.guidance

    def tracked(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append((args, kwargs, result))
        return result

    monkeypatch.setattr(page, "guidance", tracked)
    at = run_page("behavioral_anomaly")
    assert not at.exception and calls
    args, kwargs, (advice, question) = calls[-1]
    assert len(args) == 4 and not kwargs
    text = visible_main_text(at)
    assert advice in text and (question is None or question in text)
