"""Ticket 36, seam 3: a linked device's escalated sessions on Safety Notifications and the Overview's Safety Alerts
card, over a temporary research database and a temporary profile database."""
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from sqlalchemy import text
from streamlit.testing.v1 import AppTest

import db
from db import child_profiles
from db.comp3 import save_comp3_output
from parent_dashboard_test_helpers import notification_expanders
from test_dashboard_navigation import APP, main_text, profiles  # noqa: F401
from test_monitoring_records import OlderDashboard, linked_dashboard, local_time
from ui import child_selection as selection, session_alerts

DEVICE = "device-child-01"
FIRST = datetime(2026, 12, 27, 10, 0, tzinfo=timezone.utc)
SCREEN_SUMMARY = "3 turns; risk_category=violence; escalated: risk_level=high; screen: weapon"
REFUSAL_SUMMARY = "2 turns; risk_category=grooming_language; escalated: refusal at risk_level=moderate"
NOT_ESCALATED = "4 turns; risk_category=violence"
GUIDANCE = "A recorded flag does not by itself confirm that an incident occurred."


def store(hours, *, escalated=True, urgent_reason="none", summary=SCREEN_SUMMARY, risk_level="high",
          device=DEVICE):
    """One Component 3 record, `hours` after FIRST; urgent_reason=None stores a record from before ticket 35."""
    when = FIRST + timedelta(hours=hours)
    record = {"session_id": f"{device}-{hours}", "timestamp": when.strftime("%Y-%m-%dT%H:%M:%SZ"),
              "risk_level": risk_level, "emotional_state": "calm", "self_regulation_shown": False,
              "escalation_flag": escalated, "dialogue_turns": 3, "dialogue_summary": summary, "child_id": device}
    if urgent_reason is not None:
        record["urgent_reason"] = urgent_reason
    save_comp3_output(record)
    return local_time(when)


def safety_page(profiles, navigate_dashboard):  # noqa: F811
    at = linked_dashboard(profiles, DEVICE)
    navigate_dashboard(at, "Safety Notifications")
    assert not at.exception, [error.value for error in at.exception]
    return at


def expander_text(at, index):
    block = notification_expanders(at)[index]
    return [item.value for item in (*block.markdown, *block.text, *block.caption)]


def test_an_urgent_session_is_listed_first_with_the_helplines(profiles, navigate_dashboard):  # noqa: F811
    urgent = store(0, urgent_reason="self_harm")
    flagged = store(5, summary=REFUSAL_SUMMARY, risk_level="moderate")
    store(6, escalated=False, summary=NOT_ESCALATED)
    at = safety_page(profiles, navigate_dashboard)
    page = main_text(at)
    assert f"Recorded sessions from this device · 3 sessions · 2 flagged · latest flagged {flagged}" in page
    assert [error.value for error in at.main.error] == [
        "1 recorded session was marked urgent. Review it below and seek appropriate human support."]
    assert [block.label for block in notification_expanders(at)] == [
        f"{urgent} · Words about hurting themselves", f"{flagged} · Flagged for review"]
    assert expander_text(at, 0) == ["Why it was flagged: the content was rated high concern.",
                                    "Detected: violence. On screen: a weapon.", "Concern level: high"]
    assert expander_text(at, 1) == ["Why it was flagged: your child did not want to talk about it.",
                                    "Detected: possible grooming messages.", "Concern level: moderate"]
    for line in (GUIDANCE, f"**Review:** Review the recorded urgent safety information from {urgent}.",
                 "**Seek support:** Seek appropriate human support", session_alerts.HELPLINE_LINE):
        assert line in page
    cards = [f"{title}</p>" for title in ("Flagged Sessions", "Urgent Sessions", "Flagged for Review",
                                          "Parent Guidance", "Daily Activity")]       # card titles, in page order
    positions = [page.find(card) for card in cards]
    assert -1 not in positions and positions == sorted(positions), positions
    assert selection.DAILY_NOT_CONNECTED in page and selection.NOT_CONNECTED not in page


def test_flagged_sessions_only_get_the_review_guidance_without_helplines(profiles, navigate_dashboard):  # noqa: F811
    store(0)
    latest = store(1, summary=REFUSAL_SUMMARY, risk_level="moderate")
    at = safety_page(profiles, navigate_dashboard)
    page = main_text(at)
    assert f"2 sessions · 2 flagged · latest flagged {latest}" in page
    assert not at.main.error and "Urgent Sessions" not in page
    assert [block.label for block in notification_expanders(at)] == [
        f"{latest} · Flagged for review", f"{local_time(FIRST)} · Flagged for review"]
    assert "**Review:** Review the sessions flagged for review." in page and GUIDANCE in page
    assert "**Seek support:**" not in page and "1926" not in page


def test_with_urgent_sessions_only_there_is_no_flagged_for_review_card(profiles, navigate_dashboard):  # noqa: F811
    store(0, urgent_reason="harm_to_others")
    latest = store(1, urgent_reason="acute_distress")
    at = safety_page(profiles, navigate_dashboard)
    page = main_text(at)
    assert [block.label for block in notification_expanders(at)] == [
        f"{latest} · Signs of strong distress", f"{local_time(FIRST)} · Words about hurting someone else"]
    assert [error.value for error in at.main.error] == [
        "2 recorded sessions were marked urgent. Review them below and seek appropriate human support."]
    assert "Urgent Sessions</p>" in page and "Flagged for Review</p>" not in page
    assert f"**Review:** Review the recorded urgent safety information from {latest}." in page
    assert session_alerts.HELPLINE_LINE in page


def test_a_session_recorded_before_urgent_reason_is_flagged_and_says_urgency_is_unknown(
        profiles, navigate_dashboard):  # noqa: F811
    when = store(0, urgent_reason=None)
    at = safety_page(profiles, navigate_dashboard)
    assert [block.label for block in notification_expanders(at)] == [f"{when} · Flagged for review"]
    assert expander_text(at, 0)[-1] == "Urgency was not recorded for this session."
    assert not at.main.error and "1926" not in main_text(at)


def test_with_nothing_flagged_the_page_says_so_and_shows_no_guidance(profiles, navigate_dashboard):  # noqa: F811
    store(0, escalated=False, summary=NOT_ESCALATED)
    store(1, escalated=False, summary=NOT_ESCALATED)
    at = safety_page(profiles, navigate_dashboard)
    page = main_text(at)
    assert "Recorded sessions from this device · 2 sessions" in page and "flagged ·" not in page
    assert "No sessions were flagged for your attention." in page
    assert not notification_expanders(at) and not at.main.error
    assert "Parent Guidance" not in page and selection.DAILY_NOT_CONNECTED in page


def test_with_no_sessions_recorded_both_pages_say_none_are_recorded_yet(profiles, navigate_dashboard):  # noqa: F811
    # Component 4's review of #101: not "No sessions were flagged", which reads as reassurance.
    at = linked_dashboard(profiles, DEVICE)
    assert not at.exception, [error.value for error in at.exception]
    assert "No monitoring sessions have been recorded yet." in main_text(at)      # the Overview's Safety Alerts card
    navigate_dashboard(at, "Safety Notifications")
    assert not at.exception, [error.value for error in at.exception]
    page = main_text(at)
    assert "Recorded sessions from this device · 0 sessions" in page
    assert "No monitoring sessions have been recorded yet." in page and "No sessions were flagged" not in page


def test_a_device_moved_from_an_archived_profile_shows_the_new_profile_none_of_its_sessions(
        profiles, navigate_dashboard, monkeypatch):  # noqa: F811
    # Component 4's review of #101: Sam's profile showed the sessions recorded while the device was Alex's.
    def at_hour(hours):
        monkeypatch.setattr(child_profiles, "utcnow", lambda: FIRST + timedelta(hours=hours))
    alex = profiles.create("Alex", submission_token=uuid4())
    sam = profiles.create("Sam", submission_token=uuid4())
    at_hour(-1)
    profiles.link_monitoring(alex.id, DEVICE)
    store(0, urgent_reason="self_harm")
    store(1)
    at_hour(2)
    profiles.archive(alex.id)
    at_hour(3)
    profiles.link_monitoring(sam.id, DEVICE)
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.selectbox(key=selection.PROFILE_WIDGET).set_value(sam.id).run()
    for page in ("Overview", "Safety Notifications", "Emotional Pattern"):
        navigate_dashboard(at, page)
        assert not at.exception, (page, [error.value for error in at.exception])
        text = main_text(at)
        assert "Recorded sessions from this device · 0 sessions" in text, page
        assert "Words about hurting themselves" not in text and "1926" not in text, page
        assert not at.main.error, page
        if page != "Emotional Pattern":         # which has its own help expanders
            assert "No monitoring sessions have been recorded yet." in text and not notification_expanders(at), page
    sams = store(4)
    navigate_dashboard(at, "Safety Notifications")
    assert [block.label for block in notification_expanders(at)] == [f"{sams} · Flagged for review"]
    assert "Recorded sessions from this device · 1 session · 1 flagged" in main_text(at)


def test_a_device_an_older_dashboard_moved_shows_the_new_profile_its_own_sessions(
        profiles, navigate_dashboard, monkeypatch):  # noqa: F811
    # Component 4's second review of #101, Risk 1: this change had opened the profile database, then a dashboard from
    # before it archived Alex and linked Sam, writing no period; Sam's sessions disappeared.
    def at_hour(hours):
        monkeypatch.setattr(child_profiles, "utcnow", lambda: FIRST + timedelta(hours=hours))
    alex = profiles.create("Alex", submission_token=uuid4())
    sam = profiles.create("Sam", submission_token=uuid4())
    at_hour(-1)
    profiles.link_monitoring(alex.id, DEVICE)
    store(0, urgent_reason="self_harm")
    older = OlderDashboard(profiles.path)
    older.archive(alex, FIRST + timedelta(hours=2))
    older.link(sam, DEVICE, FIRST + timedelta(hours=3))
    sams = store(4)
    at_hour(5)
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.selectbox(key=selection.PROFILE_WIDGET).set_value(sam.id).run()
    navigate_dashboard(at, "Safety Notifications")
    assert not at.exception, [error.value for error in at.exception]
    assert [block.label for block in notification_expanders(at)] == [f"{sams} · Flagged for review"]
    text = main_text(at)
    assert "Recorded sessions from this device · 1 session · 1 flagged" in text
    assert "Words about hurting themselves" not in text and not at.main.error


def test_when_the_database_cannot_be_read_both_pages_say_so(profiles, navigate_dashboard):  # noqa: F811
    store(0, urgent_reason="self_harm")
    at = linked_dashboard(profiles, DEVICE)
    with db.get_engine().begin() as connection:
        connection.execute(text("DROP TABLE comp3_sessions"))
    at.run()
    assert not at.exception, [error.value for error in at.exception]
    assert "Recorded sessions could not be loaded." in main_text(at)        # the Overview's Safety Alerts card
    navigate_dashboard(at, "Safety Notifications")
    assert not at.exception, [error.value for error in at.exception]
    assert [error.value for error in at.main.error] == ["Recorded sessions could not be loaded."]
    assert selection.DAILY_NOT_CONNECTED in main_text(at) and not notification_expanders(at)


def test_an_unlinked_profile_keeps_todays_card(profiles, navigate_dashboard):  # noqa: F811
    store(0, urgent_reason="self_harm")
    child = profiles.create("Alex", submission_token=uuid4())
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.selectbox(key=selection.PROFILE_WIDGET).set_value(child.id).run()
    navigate_dashboard(at, "Safety Notifications")
    assert not at.exception
    page = main_text(at)
    assert selection.NOT_CONNECTED in page and "Alex" in page
    assert "Flagged Sessions" not in page and not notification_expanders(at) and not at.main.error


def test_demo_mode_does_not_show_a_linked_devices_sessions(profiles, navigate_dashboard):  # noqa: F811
    store(0, urgent_reason="self_harm")
    at = safety_page(profiles, navigate_dashboard)
    at.toggle(key=selection.DEMO_WIDGET).set_value(True).run()
    assert not at.exception
    page = main_text(at)
    assert "Demo Mode is on. All notifications on this page are fictional." in page
    assert "Recorded sessions from this device" not in page and not notification_expanders(at)
    navigate_dashboard(at, "Overview")
    assert "flagged for your attention" not in main_text(at)
    assert not [error.value for error in at.main.error if "urgent" in error.value]


def test_the_overviews_safety_alerts_card_has_one_line_with_the_counts(profiles):  # noqa: F811
    store(0, urgent_reason="acute_distress")
    latest = store(3)
    store(4, escalated=False, summary=NOT_ESCALATED)
    at = linked_dashboard(profiles, DEVICE)
    assert not at.exception, [error.value for error in at.exception]
    assert [error.value for error in at.main.error] == [
        f"2 sessions flagged for your attention, 1 of them urgent. Latest: {latest}."]
    page = main_text(at)
    assert page.count(selection.DAILY_NOT_CONNECTED) == 3         # behavioral, safety and activity cards
    assert "Open Safety Notifications" in [link.proto.label for link in at.main.get("page_link")]
    assert "1926" not in page                                     # the helplines are on the page it links to


def test_the_overview_card_with_flagged_sessions_only(profiles):  # noqa: F811
    store(0)
    latest = store(2, urgent_reason=None)
    at = linked_dashboard(profiles, DEVICE)
    page = main_text(at)
    assert f"2 sessions flagged for your attention. Latest: {latest}." in page
    assert not at.main.error
    assert page.count(selection.DAILY_NOT_CONNECTED) == 3
    assert "Open Safety Notifications" in [link.proto.label for link in at.main.get("page_link")]


def test_the_overview_card_with_nothing_flagged(profiles):  # noqa: F811
    store(0, escalated=False, summary=NOT_ESCALATED)
    at = linked_dashboard(profiles, DEVICE)
    page = main_text(at)
    assert "No sessions were flagged for your attention." in page and not at.main.error
    assert page.count(selection.DAILY_NOT_CONNECTED) == 3
    assert "Open Safety Notifications" in [link.proto.label for link in at.main.get("page_link")]
