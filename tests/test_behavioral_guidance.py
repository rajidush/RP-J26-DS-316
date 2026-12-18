"""Function 2 guidance selection: reviewed explanation, recorded counts and safety."""
import numpy as np
import pandas as pd
import pytest

from component4_profiling_xai.src.behavioral_explanation_reliability import Review
from component4_profiling_xai.src.behavioral_profile import ANCHORS
from db.child_profiles import PROFILE_DB_ENV
from test_ui_pages import run_page, visible_main_text
from ui import parent_guidance_templates as templates
from ui.legacy_pages import _behavioral_upgrade as page

XAI_TEXTS = {pair[0] for group in (templates.XAI_CORROBORATED, templates.XAI_UNCONFIRMED)
             for pair in group.values()}
NOT_SUPPORTED = [None, Review("limited", reasons=("rank_or_direction_ambiguous",)),
                 Review("conflicting"), Review("invalid"), Review("insufficient_data")]


@pytest.fixture(autouse=True)
def isolated_profiles(tmp_path, monkeypatch):
    """Keep page-rendering tests away from the real ~/.parent-dashboard profile database."""
    monkeypatch.setenv(PROFILE_DB_ENV, str(tmp_path / "profiles.db"))


def row(**counts):
    return pd.Series({**dict.fromkeys(ANCHORS, 0.0), **counts})


def supported(group, corroborated=True):
    return Review("supported", group, corroborated)


# --- flagged status ----------------------------------------------------------------------

def test_xai_wording_needs_a_supported_review_of_a_flagged_day():
    data, review = row(screen_night_incidents=1), supported("Screen activity")
    assert page.guidance(data, review, False, flagged=True) == templates.XAI_CORROBORATED["screen_night"]
    assert page.guidance(data, review, True, flagged=True) == templates.XAI_CORROBORATED["screen_night"]


@pytest.mark.parametrize("corroborated", [True, False])
@pytest.mark.parametrize("group,counts", [
    ("Screen activity", {"screen_night_incidents": 1, "screen_incidents": 1}),
    ("Language activity", {"language_flags": 2}),
    ("Calendar context", {}),
])
def test_sustained_alone_never_selects_explanation_or_calendar_wording(group, counts, corroborated):
    review = supported(group, corroborated)
    assert page.guidance(row(**counts), review, True, flagged=False) == templates.SUSTAINED
    assert page.guidance(row(**counts), review, False, flagged=False) == templates.DEFAULT_BEHAVIOR


def test_callers_that_omit_the_flag_are_treated_as_unflagged():
    data = row(language_flags=2)
    assert page.guidance(data, supported("Language activity"), False) == templates.DEFAULT_BEHAVIOR
    assert page.guidance(data, supported("Language activity"), True) == templates.SUSTAINED


def test_recorded_counts_still_win_on_unflagged_sustained_days():
    review = supported("Language activity")
    assert page.guidance(row(language_bullying_flags=1), review, True, flagged=False) == templates.RECORDED_BULLYING
    assert page.guidance(row(screen_escalated_incidents=1), review, True,
                         flagged=False) == templates.RECORDED_ESCALATED


@pytest.mark.parametrize("group,field,key", [
    ("Screen activity", "screen_night_incidents", "screen_night"),
    ("Language activity", "language_flags", "language"),
    ("Screen activity", "screen_incidents", "screen"),
])
def test_each_supported_focus_selects_its_own_wording(group, field, key):
    data = row(**{field: 1})
    assert page.guidance(data, supported(group), False, flagged=True) == templates.XAI_CORROBORATED[key]
    assert page.guidance(data, supported(group, False), False, flagged=True) == templates.XAI_UNCONFIRMED[key]


def test_uncorroborated_explanations_use_softer_wording():
    advice, _ = page.guidance(row(screen_night_incidents=1), supported("Screen activity", False), False,
                              flagged=True)
    assert "did not confirm" in advice and "online evenings" in advice


def test_focus_without_a_matching_recorded_count_is_not_specific():
    assert page.guidance(row(), supported("Screen activity"), False, flagged=True) == templates.DEFAULT_BEHAVIOR
    assert page.guidance(row(language_flags=np.nan), supported("Language activity"), False,
                         flagged=True) == templates.DEFAULT_BEHAVIOR


# --- reliability -------------------------------------------------------------------------

@pytest.mark.parametrize("review", NOT_SUPPORTED)
@pytest.mark.parametrize("flagged,sustained", [(True, False), (True, True), (False, True)])
def test_unreliable_or_conflicting_explanations_never_produce_ai_specific_wording(review, flagged, sustained):
    data = row(screen_night_incidents=2, language_flags=2, screen_incidents=2)
    advice, _ = page.guidance(data, review, sustained, flagged=flagged)
    assert advice not in XAI_TEXTS and advice != templates.CALENDAR[0]
    assert advice == (templates.SUSTAINED[0] if sustained else templates.DEFAULT_BEHAVIOR[0])


# --- calendar context --------------------------------------------------------------------

def test_calendar_led_flagged_day_gets_the_calendar_wording():
    assert page.guidance(row(), supported("Calendar context"), False, flagged=True) == templates.CALENDAR
    assert page.guidance(row(), supported("Calendar context", False), True, flagged=True) == templates.CALENDAR


def test_calendar_wording_is_not_used_when_unflagged_or_unsupported():
    assert page.guidance(row(), supported("Calendar context"), False, flagged=False) == templates.DEFAULT_BEHAVIOR
    for review in NOT_SUPPORTED:
        assert page.guidance(row(), review, False, flagged=True) == templates.DEFAULT_BEHAVIOR


def test_recorded_evidence_outranks_the_calendar_wording():
    assert page.guidance(row(language_bullying_flags=1), supported("Calendar context"), False,
                         flagged=True) == templates.RECORDED_BULLYING


# --- count-based wording stays independent of the explanation ----------------------------

@pytest.mark.parametrize("review", NOT_SUPPORTED + [supported("Screen activity")])
@pytest.mark.parametrize("flagged", [True, False])
def test_recorded_counts_select_their_wording_whatever_the_explanation(review, flagged):
    assert page.guidance(row(language_bullying_flags=1), review, False, flagged=flagged) == templates.RECORDED_BULLYING
    assert page.guidance(row(screen_escalated_incidents=1), review, False,
                         flagged=flagged) == templates.RECORDED_ESCALATED


def test_recorded_wording_is_labelled_and_needs_a_positive_count():
    assert page.guidance(row(language_bullying_flags=1), None, False)[0].startswith("Recorded evidence:")
    assert page.guidance(row(language_bullying_flags=0, screen_escalated_incidents=np.nan), None,
                         False) == templates.DEFAULT_BEHAVIOR


# --- urgent safety guidance --------------------------------------------------------------

@pytest.mark.parametrize("review", NOT_SUPPORTED + [supported("Screen activity"), supported("Calendar context")])
@pytest.mark.parametrize("flagged", [None, True, False])
def test_urgent_guidance_wins_and_does_not_depend_on_the_model(review, flagged):
    data = row(screen_night_incidents=1, language_bullying_flags=1)
    assert page.guidance(data, review, True, urgent=True, flagged=flagged) == (templates.URGENT_ADVICE, None)


# --- defaults ----------------------------------------------------------------------------

def test_defaults_without_evidence():
    assert page.guidance(row(), None, False, flagged=False) == templates.DEFAULT_BEHAVIOR
    assert page.guidance(row(), None, True, flagged=False) == templates.SUSTAINED


# --- integration: the real page passes the day's flag --------------------------------------

def test_behavioral_page_passes_the_selected_days_flag_and_shows_the_result(temp_db, monkeypatch):
    calls = []
    original = page.guidance

    def spy(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append((args, kwargs, result))
        return result

    monkeypatch.setattr(page, "guidance", spy)
    at = run_page("behavioral_anomaly")
    assert not at.exception and calls
    args, kwargs, (advice, question) = calls[-1]
    flag = args[4] if len(args) > 4 else kwargs["flagged"]
    assert isinstance(flag, bool)
    text = visible_main_text(at)
    assert advice in text and (question is None or question in text)


# --- flagged but not sustained, Calendar-led ----------------------------------------------

@pytest.mark.parametrize("corroborated", [True, False])
def test_flagged_but_not_sustained_calendar_case(corroborated):
    review = supported("Calendar context", corroborated)
    assert page.guidance(row(), review, False, flagged=True) == templates.CALENDAR
    # Recorded counts remain independent of the Calendar wording.
    assert page.guidance(row(screen_escalated_incidents=1), review, False,
                         flagged=True) == templates.RECORDED_ESCALATED


def test_c002_unflagged_sustained_day_shows_general_guidance_not_explanation_wording(temp_db, monkeypatch):
    from ui import child_selection
    calls = []
    real = page.guidance
    monkeypatch.setattr(page, "guidance", lambda *a, **k: calls.append((a, real(*a, **k))) or real(*a, **k))
    at = run_page("behavioral_anomaly")
    at.selectbox(key=child_selection.F2_DEMO_CHILD).select("C002").run()
    assert not at.exception
    (_, _, sustained, urgent, flagged), (advice, question) = calls[-1]
    assert (sustained, urgent, flagged) == (True, False, False)
    assert (advice, question) == templates.SUSTAINED
    text = visible_main_text(at)
    assert str(at.selectbox(key="f2_activity_C002").value) == "2026-09-28"
    assert "look less unusual" in text                                # the explanation card is unchanged
    assert templates.SUSTAINED[0] in text and templates.SUSTAINED[1] in text
    assert "One AI explanation check" not in text and "AI explanation highlighted" not in text


def test_page_shows_calendar_guidance_on_a_flagged_day_without_a_sustained_change(temp_db, monkeypatch):
    from ui import child_selection, services
    from component4_profiling_xai.src.behavioral_xai_runtime import ExplanationRequest

    daily = services.behavioral_daily_source()["daily"]
    flagged_children = [c for c in services.child_ids(daily)
                        if services.behavioral_report(daily, c)["latest"]["unusual"]]
    monkeypatch.setattr(ExplanationRequest, "review_daily",
                        lambda *_: Review("supported", "Calendar context", False))
    original = page.recent_behavior
    monkeypatch.setattr(page, "recent_behavior", lambda *args: (original(*args)[0], False, None))
    calls = []
    real = page.guidance
    # Flagged demo days nearly always carry recorded counts, so clear them to reach the Calendar case.
    def without_counts(row, *rest):
        args = (row.mul(0.0), *rest)
        calls.append((args, real(*args)))
        return calls[-1][1]

    monkeypatch.setattr(page, "guidance", without_counts)
    at = run_page("behavioral_anomaly")
    for child in flagged_children:
        at.selectbox(key=child_selection.F2_DEMO_CHILD).select(child).run()
        assert not at.exception
        (_, _, sustained, urgent, flagged), (advice, question) = calls[-1]
        assert sustained is False and flagged is True
        if urgent:
            assert advice == templates.URGENT_ADVICE      # urgent safety wording still wins
            continue
        if advice == templates.CALENDAR[0]:
            assert templates.CALENDAR[1] in visible_main_text(at)
            return
        pytest.fail(f"expected the Calendar wording, got {advice!r}")
    pytest.fail("no flagged, non-urgent, count-free day was found among the demo children")
