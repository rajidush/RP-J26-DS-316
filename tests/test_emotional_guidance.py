"""Function 1 guidance selection: evidence gates in, predefined wording out."""
import html

import pandas as pd
import pytest

from db.child_profiles import PROFILE_DB_ENV
from test_ui_pages import run_page, visible_main_text
from ui import emotional_evidence, emotional_guidance, overview_summary, services
from ui import parent_guidance_templates as templates

PATTERNS = {"Calm / reflective": 0, "Defensive": 1, "Distressed": 2, "Withdrawn / unclear": 3}


@pytest.fixture(autouse=True)
def isolated_profiles(tmp_path, monkeypatch):
    """Keep page-rendering tests away from the real ~/.parent-dashboard profile database."""
    monkeypatch.setenv(PROFILE_DB_ENV, str(tmp_path / "profiles.db"))


def view(reason="supported", target=0):
    return {"reason": reason, "model_feature": target}


def report(pattern="Calm / reflective", trend="stable", change=0.0, *, explained=None, enough=True):
    return {"enough_data": enough, "current_pattern": pattern, "trend": trend, "severity_change": change,
            "xai": {"pattern": {"pattern": pattern}, "trend": {"status": explained or trend}}}


@pytest.mark.parametrize("pattern,target", PATTERNS.items())
@pytest.mark.parametrize("trend", ["worsening", "improving", "stable"])
def test_supported_pattern_and_reliable_trend_select_specific_wording(pattern, target, trend):
    advice, question, tier = emotional_guidance.select(view("supported", target), report(pattern, trend, 1.0))
    assert tier == emotional_guidance.SPECIFIC
    assert advice == f"{templates.PATTERN_ADVICE[pattern]} {templates.TREND_ACTION[trend]}"
    assert question == templates.EMOTION_QUESTION[target]


@pytest.mark.parametrize("pattern,target", PATTERNS.items())
@pytest.mark.parametrize("trend", ["worsening", "improving", "stable", "not enough data"])
def test_narrow_match_uses_general_guidance_whatever_the_trend(pattern, target, trend):
    change = None if trend == "not enough data" else 1.0
    assert emotional_guidance.select(view("narrow_specific_attribution", target),
                                     report(pattern, trend, change)) == (
        templates.PATTERN_ADVICE[pattern], templates.GENERAL_QUESTION, emotional_guidance.GENERAL)


def test_different_patterns_and_trends_give_different_guidance():
    seen = {emotional_guidance.select(view(target=t), report(p, tr, 1.0))[:2]
            for p, t in PATTERNS.items() for tr in ("worsening", "improving", "stable")}
    assert len(seen) == 12


@pytest.mark.parametrize("trend,change", [("not enough data", None), ("stable", None), ("other", 1.0)])
def test_unreliable_trend_gives_pattern_only_general_wording(trend, change):
    advice, question, tier = emotional_guidance.select(view(), report(trend=trend, change=change))
    assert tier == emotional_guidance.GENERAL
    assert advice == templates.PATTERN_ADVICE["Calm / reflective"]
    assert question == templates.GENERAL_QUESTION


def test_trend_that_disagrees_with_its_explanation_is_not_used():
    assert emotional_guidance.select(view(), report(trend="worsening", change=1.0,
                                                    explained="stable"))[2] == emotional_guidance.GENERAL


@pytest.mark.parametrize("reason", [
    "insufficient_observations", "invalid_numerics", "tied_match", "limited_recent_evidence",
    "limited_sample", "interaction_driven", "interaction_specific_attribution",
    "mixed_or_opposing", "observation_only", None,
])
def test_insufficient_mixed_invalid_or_unreliable_evidence_stays_neutral(reason):
    assert emotional_guidance.select(view(reason), report(trend="worsening", change=1.0)) == (
        templates.NEUTRAL_ADVICE, templates.NEUTRAL_QUESTION, emotional_guidance.NEUTRAL)


@pytest.mark.parametrize("bad_report,bad_view", [
    (report(enough=False), view()),
    (report("Defensive"), view(target=0)),                      # label does not belong to the pattern
    (report("Unknown pattern"), view()),
    ({**report(), "xai": {"pattern": {"pattern": "Defensive"}, "trend": {"status": "stable"}}}, view()),
    ({**report(), "xai": None}, view()),
    (report(), view(target=None)),
])
def test_mismatched_or_missing_evidence_stays_neutral(bad_report, bad_view):
    assert emotional_guidance.select(bad_view, bad_report)[2] == emotional_guidance.NEUTRAL


# --- end to end with the saved model --------------------------------------------------

ORIGIN = pd.Timestamp("2026-01-01T23:59:59Z")


def sessions(emotions, child="audit", count=5):
    return pd.DataFrame([
        {"child_id": child, "session_id": f"{w}-{i}", "timestamp": ORIGIN + pd.Timedelta(days=14 * w, seconds=i),
         "risk_level": "low", "escalation_flag": False, "emotional_state": emotion,
         "self_regulation_shown": False, "dialogue_turns": 2}
        for w, emotion in enumerate(emotions) for i in range(count)])


@pytest.mark.parametrize("emotions,pattern,trend", [
    (("calm",) * 4, "Calm / reflective", "stable"),
    (("distressed",) * 4, "Distressed", "stable"),
    (("calm", "calm", "distressed", "distressed"), "Distressed", "worsening"),
    (("distressed", "distressed", "calm", "calm"), "Calm / reflective", "improving"),
])
def test_saved_model_drives_specific_guidance_and_overview_stays_in_step(emotions, pattern, trend):
    data = sessions(emotions)
    rep, shown, _, _ = emotional_evidence.parent_report(data, "audit")
    assert (rep["current_pattern"], rep["trend"]) == (pattern, trend)
    assert shown["guidance_tier"] == "specific" and shown["specific_guidance"]
    assert shown["guidance"] == f"{templates.PATTERN_ADVICE[pattern]} {templates.TREND_ACTION[trend]}"
    assert overview_summary.emotional_summary(data, "audit").related == shown["guidance"]


def test_guidance_changes_when_the_detected_pattern_changes():
    calm = emotional_evidence.parent_report(sessions(("calm",) * 4), "audit")[1]
    distressed = emotional_evidence.parent_report(sessions(("distressed",) * 4), "audit")[1]
    assert calm["guidance"] != distressed["guidance"] and calm["question"] != distressed["question"]


def test_evidence_fields_are_unchanged_by_guidance_selection():
    data = sessions(("calm",) * 4)
    rep, shown, scope, _ = emotional_evidence.parent_report(data, "audit")
    snapshot_view = emotional_evidence._original_validation({
        "report": rep, "counts": [5, 0, 0, 0], "scope": scope, "stale": False,
        "earlier": ([5, 0, 0, 0], "2026-01-01", "2026-01-14")})
    assert shown["reason"] == "supported" == snapshot_view["reason"]
    assert shown["label"] == snapshot_view["label"] and shown["facts"] == snapshot_view["facts"]


@pytest.mark.parametrize("emotions", [("calm",), ("calm", "defensive", "distressed")])
def test_sparse_history_keeps_neutral_text(emotions):
    shown = emotional_evidence.parent_report(sessions(emotions, count=2), "audit")[1]
    assert (shown["guidance"], shown["question"]) == (templates.NEUTRAL_ADVICE, templates.NEUTRAL_QUESTION)
    assert shown["guidance_tier"] == "neutral" and not shown["specific_guidance"]


def test_dashboard_page_shows_pattern_and_trend_guidance(temp_db, monkeypatch):
    data = sessions(("distressed", "distressed", "calm", "calm"))
    monkeypatch.setattr(services, "demo_sessions", lambda: data)
    text = visible_main_text(run_page())
    assert templates.PATTERN_ADVICE["Calm / reflective"] in text
    assert templates.TREND_ACTION["improving"] in text
    assert f"“{templates.EMOTION_QUESTION[0]}”" in text
    assert templates.NEUTRAL_ADVICE not in text


@pytest.mark.parametrize("emotion,headline", [
    ("calm", "Model match supported by recorded calm responses"),
    ("defensive", "Model match supported by recorded guarded responses"),
    ("distressed", "Model match supported by recorded responses showing distress"),
    ("unclear", "Model match supported by recorded unclear responses"),
])
def test_supported_headline_reads_as_a_phrase_for_every_pattern(emotion, headline):
    rep, shown, _, _ = emotional_evidence.parent_report(sessions((emotion,) * 4), "audit")
    assert shown["reason"] == "supported" and shown["label"] == headline
    assert overview_summary.emotional_summary(sessions((emotion,) * 4), "audit").message == headline


def test_headline_is_unchanged_when_the_match_is_not_supported():
    shown = emotional_evidence.parent_report(sessions(("calm",), count=2), "audit")[1]
    assert shown["label"] in {"Recorded emotional observations", "Not enough information yet"}


# --- Overview page: before and after the assessment is run ---------------------------------

NOT_RUN = ("Select a fictional child under Emotional Wellbeing and choose "
           "'Show emotional wellbeing summary' to see guidance.")
UNSUPPORTED = "There is no supported guidance for the current fictional emotional example."


def page_text(at):
    return html.unescape(visible_main_text(at))


def test_overview_asks_to_run_the_assessment_then_matches_the_emotional_page(temp_db, monkeypatch):
    data = sessions(("distressed", "distressed", "calm", "calm"))
    monkeypatch.setattr(services, "demo_sessions", lambda: data)

    detail = run_page("emotional_pattern")
    advice = f"{templates.PATTERN_ADVICE['Calm / reflective']} {templates.TREND_ACTION['improving']}"
    assert advice in page_text(detail)

    overview = run_page(page=None)
    assert NOT_RUN in page_text(overview) and UNSUPPORTED not in page_text(overview)
    overview.selectbox(key="overview-demo-emotional").select("audit").run()
    assert NOT_RUN in page_text(overview)                 # choosing a child alone does not assess

    overview.button(key="overview-run-emotional").click().run()
    assert not overview.exception
    text = page_text(overview)
    assert advice in text
    assert NOT_RUN not in text and UNSUPPORTED not in text


def test_overview_keeps_the_unsupported_message_after_a_failed_assessment(temp_db, monkeypatch):
    def fail(*_):
        raise ValueError("unusable records")

    monkeypatch.setattr(overview_summary, "emotional_summary", fail)
    overview = run_page(page=None)
    selector = overview.selectbox(key="overview-demo-emotional")
    selector.select(selector.options[0]).run()
    overview.button(key="overview-run-emotional").click().run()
    assert not overview.exception
    text = page_text(overview)
    assert UNSUPPORTED in text and NOT_RUN not in text
