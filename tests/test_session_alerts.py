"""Ticket 36, seam 1: a linked device's escalated Component 3 sessions, in parent words (ui/session_alerts.py)."""
from datetime import timedelta, timezone

import pytest

from test_parent_guidance_templates import BANNED
from ui import session_alerts as alerts

COLOMBO = timezone(timedelta(hours=5, minutes=30))     # the parent's clock in these tests: 17:20 UTC is 22:50


def record(when="2026-12-28T17:20:00+00:00", *, escalated=True, urgent_reason="none", summary=None,
           risk_level="high", session_id=None):
    """A session as db.comp3.get_sessions_for_child() returns it."""
    out = {"id": 1, "session_id": session_id or f"s-{when}", "timestamp": when, "risk_level": risk_level,
           "emotional_state": "calm", "self_regulation_shown": False, "escalation_flag": escalated,
           "dialogue_turns": 3, "urgent_reason": urgent_reason, "child_id": "device-child-01"}
    if summary is not None:
        out["dialogue_summary"] = summary
    return out


@pytest.mark.parametrize("reason, words", [
    ("self_harm", "Words about hurting themselves"),
    ("harm_to_others", "Words about hurting someone else"),
    ("acute_distress", "Signs of strong distress"),
])
def test_an_urgent_session_is_listed_only_under_urgent_sessions_with_its_reason_in_parent_words(reason, words):
    result = alerts.summarize([record(urgent_reason=reason)], tz=COLOMBO)
    [alert] = result.urgent
    assert alert.title == f"28 Dec 2026, 22:50 · {words}"
    assert alert.urgent and result.flagged == ()


def test_an_escalated_session_that_is_not_urgent_is_flagged_for_review():
    result = alerts.summarize([record(urgent_reason="none")], tz=COLOMBO)
    [alert] = result.flagged
    assert alert.title == "28 Dec 2026, 22:50 · Flagged for review"
    assert not alert.urgent and alert.note is None and result.urgent == ()


def without_urgent_reason():
    old = record()
    del old["urgent_reason"]
    return old


@pytest.mark.parametrize("old", [record(urgent_reason=None), without_urgent_reason()], ids=["None", "no key"])
def test_a_session_without_an_urgent_reason_is_flagged_for_review_and_says_urgency_is_unknown(old):
    # Component 4's rule (ticket 35): missing means unknown, never urgent and never "none".
    result = alerts.summarize([old], tz=COLOMBO)
    [alert] = result.flagged
    assert alert.title == "28 Dec 2026, 22:50 · Flagged for review"
    assert alert.note == "Urgency was not recorded for this session."
    assert result.urgent == ()


def test_a_session_that_was_not_escalated_is_only_counted():
    result = alerts.summarize([record(escalated=False, urgent_reason="none"), record("2026-12-28T18:00:00+00:00")],
                              tz=COLOMBO)
    assert [alert.title for alert in result.flagged] == ["28 Dec 2026, 23:30 · Flagged for review"]
    assert result.caption == ("Recorded sessions from this device · 2 sessions · 1 flagged · "
                              "latest flagged 28 Dec 2026, 23:30")


def test_both_groups_list_the_newest_first_in_the_order_stored_sessions_are_read():
    stored = [  # oldest first, as db.comp3.get_sessions_for_child() returns them
        record("2026-12-26T10:00:00+00:00", urgent_reason="self_harm"),
        record("2026-12-27T10:00:00+00:00"),
        record("2026-12-27T12:00:00+00:00", urgent_reason="acute_distress"),
        record("2026-12-28T17:20:00+00:00", urgent_reason=None),
        record("2026-12-28T18:00:00+00:00", escalated=False),
    ]
    result = alerts.summarize(stored, tz=COLOMBO)
    assert [alert.title for alert in result.urgent] == [
        "27 Dec 2026, 17:30 · Signs of strong distress", "26 Dec 2026, 15:30 · Words about hurting themselves"]
    assert [alert.title for alert in result.flagged] == [
        "28 Dec 2026, 22:50 · Flagged for review", "27 Dec 2026, 15:30 · Flagged for review"]
    assert (result.total, result.flagged_count, result.latest_time) == (5, 4, "28 Dec 2026, 22:50")
    assert result.caption == ("Recorded sessions from this device · 5 sessions · 4 flagged · "
                              "latest flagged 28 Dec 2026, 22:50")


def test_with_nothing_flagged_the_caption_gives_only_the_number_of_sessions():
    result = alerts.summarize([record(escalated=False)], tz=COLOMBO)
    assert (result.urgent, result.flagged, result.latest_time) == ((), (), None)
    assert result.caption == "Recorded sessions from this device · 1 session"
    assert alerts.summarize([]).caption == "Recorded sessions from this device · 0 sessions"


def test_the_time_is_the_parents_local_date_and_time():
    # 20:00 UTC on 28 Dec is already 29 Dec in Colombo; another computer reads its own clock.
    late = record("2026-12-28T20:00:00+00:00")
    assert alerts.summarize([late], tz=COLOMBO).latest_time == "29 Dec 2026, 01:30"
    assert alerts.summarize([late], tz=timezone.utc).latest_time == "28 Dec 2026, 20:00"
    assert alerts.summarize([record("2026-12-28T17:20:00Z")], tz=COLOMBO).latest_time == "28 Dec 2026, 22:50"


def details(summary, **fields):
    [alert] = alerts.summarize([record(summary=summary, **fields)], tz=COLOMBO).flagged
    return alert


@pytest.mark.parametrize("reason, words", [
    ("risk_level=high", "Why it was flagged: the content was rated high concern."),
    ("emotional_state=distressed", "Why it was flagged: your child's replies showed distress."),
    ("refusal at risk_level=moderate", "Why it was flagged: your child did not want to talk about it."),
    ("refusal at risk_level=high", "Why it was flagged: your child did not want to talk about it."),
    ("no_reply at risk_level=moderate", "Why it was flagged: your child stopped replying."),
    ("dont_know_to_both_forms at risk_level=moderate", 'Why it was flagged: your child said "I don\'t know" twice.'),
])
def test_the_escalation_reason_is_in_parent_words(reason, words):
    alert = details(f"3 turns; risk_category=violence; escalated: {reason}", risk_level="moderate")
    assert alert.details == (words, "Detected: violence.", "Concern level: moderate")
    assert alert.stored == ()


@pytest.mark.parametrize("category, words", [
    ("explicit_visual", "explicit images"), ("violence", "violence"),
    ("self_harm_imagery", "images of self-harm"), ("hate_speech", "hateful language"),
    ("cyberbullying", "bullying"), ("grooming_language", "possible grooming messages"),
    ("self_harm_language", "words about self-harm"), ("unknown_flagged", "content the monitor flagged"),
])
def test_every_risk_category_is_detected_in_parent_words(category, words):
    assert details(f"2 turns; risk_category={category}").details == (f"Detected: {words}.", "Concern level: high")


def test_a_screen_session_says_what_was_detected_and_what_was_on_screen():
    alert = details("4 turns; risk_category=violence; escalated: risk_level=high; screen: weapon, adult_content, "
                    "violence")
    assert alert.details == ("Why it was flagged: the content was rated high concern.",
                             "Detected: violence. On screen: a weapon, adult content, violence.",
                             "Concern level: high")


def test_a_combined_session_keeps_its_most_severe_detection_next_to_the_screen_one():
    # Decision 16: a speech detection of self-harm words joined by a weapon on screen.
    alert = details("4 turns; risk_category=self_harm_language; escalated: risk_level=high; combined 2 detections: "
                    "speech self_harm_language 0.50, screen violence 0.70 -> confidence 0.85; screen: weapon")
    assert alert.details == ("Why it was flagged: the content was rated high concern.",
                             "Detected: words about self-harm. On screen: a weapon.", "Concern level: high")
    assert alert.stored == ()


def test_the_number_of_turns_no_reply_and_the_combined_confidence_are_not_shown():
    alert = details("1 turn; risk_category=hate_speech; no reply; escalated: no_reply at risk_level=moderate; "
                    "combined 3 detections: speech hate_speech 0.40, speech hate_speech 0.30, "
                    "speech hate_speech 0.20 -> confidence 0.66", risk_level="moderate")
    assert alert.details == ("Why it was flagged: your child stopped replying.", "Detected: hateful language.",
                             "Concern level: moderate")
    assert alert.stored == ()


@pytest.mark.parametrize("part", [
    "mood=odd", "risk_category=deepfake", "escalated: emotional_state=defensive", "screen: weapon, drone",
])
def test_a_part_the_dashboard_does_not_know_is_shown_as_stored(part):
    alert = details(f"3 turns; {part}; escalated: risk_level=high")
    assert alert.stored == (part,)
    assert alert.details[0] == "Why it was flagged: the content was rated high concern."


def test_a_session_without_a_summary_shows_its_concern_level():
    alert = details(None, risk_level="low")
    assert (alert.details, alert.stored) == (("Concern level: low",), ())


def six_flagged(urgent=1):
    """Like project.db on 29 Dec: 7 sessions, 6 escalated; the latest flagged one at 22:50 in Colombo."""
    stored = [record(f"2026-12-2{day}T10:00:00+00:00") for day in range(2, 7)]
    stored += [record("2026-12-28T17:20:00+00:00"), record("2026-12-28T18:00:00+00:00", escalated=False)]
    for index in range(urgent):
        stored[index]["urgent_reason"] = "self_harm"
    return alerts.summarize(stored, tz=COLOMBO)


def test_the_overview_line_counts_flagged_and_urgent_sessions():
    assert six_flagged(urgent=1).overview == (
        "6 sessions flagged for your attention, 1 of them urgent. Latest: 28 Dec 2026, 22:50.")
    assert six_flagged(urgent=2).overview == (
        "6 sessions flagged for your attention, 2 of them urgent. Latest: 28 Dec 2026, 22:50.")
    assert six_flagged(urgent=0).overview == "6 sessions flagged for your attention. Latest: 28 Dec 2026, 22:50."
    assert alerts.summarize([record(urgent_reason="acute_distress")], tz=COLOMBO).overview == (
        "1 session flagged for your attention, and it is urgent. Latest: 28 Dec 2026, 22:50.")
    assert alerts.summarize([record(escalated=False)]).overview == "No sessions were flagged for your attention."


def test_with_no_sessions_recorded_the_message_says_so_instead_of_none_flagged():
    # Component 4's review of #101 (30 Dec 2026): "No sessions were flagged" over no sessions at all reads as a
    # reassurance the records cannot give.
    assert alerts.summarize([]).overview == "No monitoring sessions have been recorded yet."
    assert alerts.summarize([]).none_flagged == "No monitoring sessions have been recorded yet."
    assert alerts.summarize([record(escalated=False)]).none_flagged == "No sessions were flagged for your attention."
    assert six_flagged().none_flagged is None


def test_the_urgent_banner_counts_the_urgent_sessions():
    assert six_flagged(urgent=1).urgent_banner == (
        "1 recorded session was marked urgent. Review it below and seek appropriate human support.")
    assert six_flagged(urgent=2).urgent_banner == (
        "2 recorded sessions were marked urgent. Review them below and seek appropriate human support.")


HELPLINE_LINE = ("**Talk to someone:** You can call 1926 (National Mental Health Helpline) or 1333 "
                 "(CCCLine crisis support line). Both are free and open 24 hours.")


def test_with_an_urgent_session_the_guidance_offers_support_and_both_helplines():
    result = alerts.summarize([record("2026-12-27T10:00:00+00:00", urgent_reason="harm_to_others"),
                               record("2026-12-28T17:20:00+00:00")], tz=COLOMBO)
    assert result.guidance == (
        "**Review:** Review the recorded urgent safety information from 27 Dec 2026, 15:30.",
        "**Check in:** Choose a calm moment for a supportive, open-ended conversation and invite your child to "
        "share their perspective.",
        "**Seek support:** Seek appropriate human support if the recorded information raises concern.",
        HELPLINE_LINE,
    )


def test_with_flagged_sessions_only_the_guidance_suggests_a_review_and_a_check_in_without_helplines():
    assert six_flagged(urgent=0).guidance == (
        "**Review:** Review the sessions flagged for review.",
        "**Check in:** At a calm moment, ask an open-ended question about how things have felt online.",
    )
    assert alerts.summarize([record(escalated=False)]).guidance == ()


def test_the_helpline_numbers_are_in_one_constant_with_the_date_each_was_checked():
    assert [(line.number, line.name) for line in alerts.HELPLINES] == [
        ("1926", "National Mental Health Helpline"), ("1333", "CCCLine crisis support line")]
    assert all(line.checked.year == 2026 for line in alerts.HELPLINES)
    assert alerts.HELPLINE_LINE == HELPLINE_LINE


def every_text():
    """Every text the module gives a parent, over sessions that use every part it knows."""
    summaries = [f"2 turns; risk_category={category}; escalated: {reason}; screen: weapon, adult_content, violence"
                 for category in alerts.CATEGORIES
                 for reason in [*alerts.ESCALATION_REASONS, *(f"{kind} at risk_level=moderate"
                                                              for kind in alerts.DISENGAGEMENT)]]
    stored = [record(f"2026-12-28T{index % 24:02d}:00:00+00:00", summary=summary, session_id=str(index),
                     urgent_reason=[None, "none", *alerts.URGENT_REASONS][index % 5])
              for index, summary in enumerate(summaries)]
    texts = [alerts.NONE_FLAGGED, alerts.NONE_RECORDED, alerts.LOAD_FAILED]
    for result in (alerts.summarize(stored), six_flagged(urgent=0), alerts.summarize([])):
        texts += [result.caption, result.overview, result.urgent_banner, *result.guidance]
        for alert in (*result.urgent, *result.flagged):
            texts += [alert.title, *alert.details, alert.note or ""]
    return [text for text in texts if text]


def test_every_text_follows_component_4s_wording_rule():
    # A part shown as stored is Component 3's text, not the module's (decision 4); the format check guards it.
    texts = every_text()
    assert len(texts) > 100
    for text in texts:
        assert not BANNED.search(text), text
        assert text == text.strip() and "  " not in text
