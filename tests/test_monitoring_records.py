"""A child profile linked to a device's monitoring records (ticket 34)."""
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from streamlit.testing.v1 import AppTest

from db import child_profiles
from db.child_profiles import PROFILE_DB_ENV, ChildProfileRepository, ProfileError, owned_sessions
from db.comp3 import save_comp3_output
from parent_dashboard_test_helpers import follow_page_link
from test_dashboard_navigation import APP, main_text, profiles  # noqa: F401
from ui import child_selection as selection, services

PROFILE_PAGE = str(services.ROOT / "ui" / "dashboard_pages" / "child_profile.py")


def store_sessions(child_id, count, *, emotional_state="unclear", start=datetime(2026, 12, 1, tzinfo=timezone.utc)):
    """Component 3 records for one device, one a day, in the test's research database."""
    for day in range(count):
        save_comp3_output({
            "session_id": f"{child_id}-{day:03d}",
            "timestamp": (start + timedelta(days=day)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "risk_level": "high", "emotional_state": emotional_state, "self_regulation_shown": False,
            "escalation_flag": True, "dialogue_turns": 3, "child_id": child_id,
        })


@pytest.fixture
def repository(tmp_path):
    with closing(ChildProfileRepository(tmp_path / "profiles.db")) as repo:
        yield repo


def test_a_profile_links_to_a_device_and_keeps_it_after_reopening(tmp_path):
    path = tmp_path / "profiles.db"
    with closing(ChildProfileRepository(path)) as repository:
        child = repository.create("Alex", submission_token=uuid4())
        repository.create("Sam", submission_token=uuid4())
        repository.link_monitoring(child.id, "device-child-01")
    with closing(ChildProfileRepository(path)) as reopened:
        assert reopened.monitoring_links() == {child.id: "device-child-01"}


def test_a_device_links_to_one_profile_and_relinking_a_profile_replaces_its_device(repository):
    child = repository.create("Alex", submission_token=uuid4())
    other = repository.create("Sam", submission_token=uuid4())
    repository.link_monitoring(child.id, "device-child-01")
    with pytest.raises(ProfileError, match="already linked to another profile"):
        repository.link_monitoring(other.id, "device-child-01")
    repository.link_monitoring(child.id, "device-child-02")
    repository.link_monitoring(other.id, "device-child-01")
    assert repository.monitoring_links() == {child.id: "device-child-02", other.id: "device-child-01"}


def test_archiving_releases_the_link_so_another_profile_can_take_the_device(repository):
    # Component 4's review of #97 (29 Dec 2026): a link kept by an archived profile hid the device from every
    # other profile, with no way to unlink it. The owner chose to release it on archive.
    child = repository.create("Alex", submission_token=uuid4())
    other = repository.create("Sam", submission_token=uuid4())
    repository.link_monitoring(child.id, "device-child-01")
    repository.archive(child.id)
    assert repository.monitoring_links() == {}
    with pytest.raises(ProfileError, match="Restore this profile"):
        repository.link_monitoring(child.id, "device-child-02")
    repository.link_monitoring(other.id, "device-child-01")
    repository.restore(child.id)          # a restored profile is linked again by the parent
    assert repository.monitoring_links() == {other.id: "device-child-01"}


def test_unlinking_removes_only_the_link(repository):
    child = repository.create("Alex", submission_token=uuid4())
    repository.link_monitoring(child.id, "device-child-01")
    repository.unlink_monitoring(child.id)
    assert repository.monitoring_links() == {}
    assert repository.list_profiles() == [repository.get(child.id)]


def test_a_profile_database_from_before_the_link_table_gains_it_without_a_migration(tmp_path):
    path = tmp_path / "profiles.db"
    with closing(ChildProfileRepository(path)) as repository:
        child = repository.create("Alex", submission_token=uuid4())
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("DROP TABLE profile_monitoring_links")
        connection.commit()
    with closing(ChildProfileRepository(path)) as reopened:
        assert reopened.get(child.id) == child
        reopened.link_monitoring(child.id, "device-child-01")
        assert reopened.monitoring_links() == {child.id: "device-child-01"}


# Component 4's review of #101 (30 Dec 2026): a device unlinked from an archived profile and linked to another showed
# the new profile the first child's sessions. The owner's rule (2 Jan 2027): a session belongs to the profile the
# device was linked to when it was recorded. After Component 4's second review (2 Jan 2027), one recorded while the
# device was linked to no profile belongs to a profile only if the links before and after it are both that profile's;
# before the device's first link, to the first profile linked (a device is offered only once it has a session).

T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)


def day(number):
    return T0 + timedelta(days=number)


class Clock:
    """The profile store's clock, set by the test: each link, unlink and archive happens at a chosen day."""
    def __init__(self):
        self.now = T0

    def __call__(self):
        return self.now

    def on(self, number):
        self.now = day(number)


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(child_profiles, "utcnow", clock)
    return clock


def sessions_on(*days):
    """Component 3 records (db.comp3.get_sessions_for_child()) recorded on those days."""
    return [{"session_id": f"day {number}", "timestamp": day(number).isoformat()} for number in days]


def owned(repository, profile, device, records):
    periods = repository.monitoring_periods().get(device, ())
    return [record["session_id"] for record in owned_sessions(records, profile.id, periods)]


def test_a_device_moved_to_another_profile_shows_it_none_of_the_first_childs_sessions(repository, clock):
    alex = repository.create("Alex", submission_token=uuid4())
    sam = repository.create("Sam", submission_token=uuid4())
    clock.on(2)
    repository.link_monitoring(alex.id, "device-child-01")
    clock.on(5)
    repository.archive(alex.id)
    clock.on(7)
    repository.link_monitoring(sam.id, "device-child-01")
    records = sessions_on(0.5, 1, 3, 4.5, 6, 8)
    # Before the first link: the sessions that made the parent link the device (it is offered only once it has one).
    assert owned(repository, alex, "device-child-01", records) == ["day 0.5", "day 1", "day 3", "day 4.5"]
    # Day 6, recorded while unlinked between Alex's link and Sam's, is neither child's.
    assert owned(repository, sam, "device-child-01", records) == ["day 8"]


def test_a_restored_profile_linked_again_sees_its_own_sessions_but_not_the_other_childs(repository, clock):
    alex = repository.create("Alex", submission_token=uuid4())
    sam = repository.create("Sam", submission_token=uuid4())
    clock.on(1)
    repository.link_monitoring(alex.id, "device-child-01")
    clock.on(3)
    repository.archive(alex.id)
    clock.on(4)
    repository.link_monitoring(sam.id, "device-child-01")
    clock.on(6)
    repository.unlink_monitoring(sam.id)
    clock.on(7)
    repository.restore(alex.id)
    clock.on(8)
    repository.link_monitoring(alex.id, "device-child-01")
    records = sessions_on(2, 3.5, 5, 6.5, 9)
    assert owned(repository, alex, "device-child-01", records) == ["day 2", "day 9"]
    assert owned(repository, sam, "device-child-01", records) == ["day 5"]     # 3.5 and 6.5: between two children


def test_a_session_recorded_while_unlinked_is_shown_once_the_same_profile_is_linked_again(repository, clock):
    alex = repository.create("Alex", submission_token=uuid4())
    clock.on(1)
    repository.link_monitoring(alex.id, "device-child-01")
    clock.on(2)
    repository.unlink_monitoring(alex.id)
    records = sessions_on(1.5, 2.5, 4.5, 5.5)
    assert owned(repository, alex, "device-child-01", records) == ["day 1.5"]       # day 2.5: no one's yet
    clock.on(3)
    repository.link_monitoring(alex.id, "device-child-01")
    clock.on(4)
    repository.archive(alex.id)
    clock.on(5)
    repository.restore(alex.id)
    repository.link_monitoring(alex.id, "device-child-01")
    assert owned(repository, alex, "device-child-01", records) == ["day 1.5", "day 2.5", "day 4.5", "day 5.5"]


def test_a_profile_moved_to_another_device_keeps_its_sessions_on_the_first_up_to_the_move(repository, clock):
    alex = repository.create("Alex", submission_token=uuid4())
    sam = repository.create("Sam", submission_token=uuid4())
    clock.on(1)
    repository.link_monitoring(alex.id, "device-child-01")
    clock.on(2)
    repository.link_monitoring(alex.id, "device-child-01")   # the same device: no change
    clock.on(3)
    repository.link_monitoring(alex.id, "device-child-02")
    clock.on(5)
    repository.link_monitoring(sam.id, "device-child-01")
    first = sessions_on(0, 2.5, 4, 6)
    assert owned(repository, alex, "device-child-01", first) == ["day 0", "day 2.5"]
    assert owned(repository, sam, "device-child-01", first) == ["day 6"]      # day 4: between Alex's link and Sam's
    assert owned(repository, alex, "device-child-02", sessions_on(0, 4)) == ["day 0", "day 4"]
    assert [(period.profile_id, period.linked_at, period.ended_at)
            for period in repository.monitoring_periods()["device-child-01"]] == [
        (alex.id, day(1), day(3)), (sam.id, day(5), None)]


def test_a_device_no_profile_was_ever_linked_to_shows_no_session():
    assert owned_sessions(sessions_on(1, 2), str(uuid4()), ()) == []


def test_without_a_profile_no_session_is_shown_not_even_one_no_profile_owns(repository, clock):
    alex = repository.create("Alex", submission_token=uuid4())
    clock.on(1)
    repository.link_monitoring(alex.id, "device-child-01")
    clock.on(2)
    repository.unlink_monitoring(alex.id)
    periods = repository.monitoring_periods()["device-child-01"]
    assert owned_sessions(sessions_on(3), None, periods) == []       # recorded after the link ended: no owner


def test_a_link_from_before_the_link_history_keeps_every_session_of_its_device(tmp_path, clock):
    # A profile database from #97: its links have no history. Each becomes a period from its link time, so the
    # sessions before it are the profile's, as on the page before this change; a handover from before it is unknown.
    path = tmp_path / "profiles.db"
    with closing(ChildProfileRepository(path)) as repository:
        alex = repository.create("Alex", submission_token=uuid4())
        clock.on(3)
        repository.link_monitoring(alex.id, "device-child-01")
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("DROP TABLE profile_monitoring_periods")
        connection.commit()
    for _ in range(2):      # reopening again adds no second period
        with closing(ChildProfileRepository(path)) as reopened:
            assert [(period.profile_id, period.linked_at, period.ended_at)
                    for period in reopened.monitoring_periods()["device-child-01"]] == [(alex.id, day(3), None)]
            assert owned(reopened, alex, "device-child-01", sessions_on(1, 5)) == ["day 1", "day 5"]


# Component 4's second review of #101 (2 Jan 2027), Risk 1: after this change had opened a profile database, a dashboard
# from before it moved the device. The first child's period stayed open, so the new child's sessions disappeared. Each
# opening of the database now reconciles the periods with the links.

class OlderDashboard:
    """The link changes of a dashboard from before the link history (main before #101), which write no period."""
    def __init__(self, path):
        self.path = path

    def _run(self, *statements):
        with closing(sqlite3.connect(self.path)) as connection:
            for statement, parameters in statements:
                connection.execute(statement, parameters)
            connection.commit()

    def link(self, profile, device, moment):
        self._run(("INSERT OR REPLACE INTO profile_monitoring_links (profile_id, child_id, linked_at) VALUES (?, ?, ?)",
                   (profile.id, device, stamp(moment))))

    def unlink(self, profile):
        self._run(("DELETE FROM profile_monitoring_links WHERE profile_id = ?", (profile.id,)))

    def archive(self, profile, moment):
        self._run(("UPDATE child_profiles SET archived_at = ?, updated_at = ? WHERE id = ?",
                   (stamp(moment), stamp(moment), profile.id)),
                  ("DELETE FROM profile_monitoring_links WHERE profile_id = ?", (profile.id,)))


def stamp(moment):
    """A moment as the profile database stores it (UTC, no offset)."""
    return moment.strftime("%Y-%m-%d %H:%M:%S.%f")


def periods_of(repository, device):
    return [(period.profile_id, period.linked_at, period.ended_at)
            for period in repository.monitoring_periods()[device]]


def test_a_device_moved_by_an_older_dashboard_is_reconciled_when_the_database_is_next_opened(tmp_path, clock):
    path = tmp_path / "profiles.db"
    with closing(ChildProfileRepository(path)) as repository:
        alex = repository.create("Alex", submission_token=uuid4())
        sam = repository.create("Sam", submission_token=uuid4())
        clock.on(1)
        repository.link_monitoring(alex.id, "device-child-01")
    older = OlderDashboard(path)
    older.archive(alex, day(3))
    older.link(sam, "device-child-01", day(5))
    clock.on(9)
    for _ in range(2):      # reopening again changes nothing
        with closing(ChildProfileRepository(path)) as reopened:
            assert periods_of(reopened, "device-child-01") == [(alex.id, day(1), day(3)), (sam.id, day(5), None)]
            records = sessions_on(2, 4, 6)
            assert owned(reopened, sam, "device-child-01", records) == ["day 6"]
            assert owned(reopened, alex, "device-child-01", records) == ["day 2"]


def test_a_link_an_older_dashboard_replaced_ends_at_the_first_link_made_after_it(tmp_path, clock):
    # That dashboard did not record when a link ended; it ended by the time the profile or the device was linked again.
    path = tmp_path / "profiles.db"
    with closing(ChildProfileRepository(path)) as repository:
        alex = repository.create("Alex", submission_token=uuid4())
        sam = repository.create("Sam", submission_token=uuid4())
        clock.on(1)
        repository.link_monitoring(alex.id, "device-child-01")
    older = OlderDashboard(path)
    older.link(alex, "device-child-02", day(3))          # Alex moves to another device,
    older.link(sam, "device-child-01", day(4))           # then Sam takes Alex's first one
    clock.on(9)
    with closing(ChildProfileRepository(path)) as reopened:
        assert periods_of(reopened, "device-child-01") == [(alex.id, day(1), day(3)), (sam.id, day(4), None)]
        assert periods_of(reopened, "device-child-02") == [(alex.id, day(3), None)]
        assert owned(reopened, sam, "device-child-01", sessions_on(2, 3.5, 5)) == ["day 5"]


def test_a_link_an_older_dashboard_removed_with_nothing_linked_since_ends_when_the_database_is_opened(tmp_path, clock):
    path = tmp_path / "profiles.db"
    with closing(ChildProfileRepository(path)) as repository:
        alex = repository.create("Alex", submission_token=uuid4())
        clock.on(1)
        repository.link_monitoring(alex.id, "device-child-01")
    OlderDashboard(path).unlink(alex)
    clock.on(6)
    with closing(ChildProfileRepository(path)) as reopened:
        assert periods_of(reopened, "device-child-01") == [(alex.id, day(1), day(6))]
        clock.on(8)
        reopened.link_monitoring(alex.id, "device-child-01")
        assert owned(reopened, alex, "device-child-01", sessions_on(5, 7, 9)) == ["day 5", "day 7", "day 9"]


@pytest.mark.parametrize("child_id", ["", "x" * 65, None, 7])
def test_a_monitoring_id_must_fit_component3s_child_id(repository, child_id):
    child = repository.create("Alex", submission_token=uuid4())
    with pytest.raises(ProfileError, match="Choose monitoring records from the list"):
        repository.link_monitoring(child.id, child_id)
    assert repository.monitoring_links() == {}


def monitoring_choice(at, index=0):
    return [box for box in at.selectbox if box.label == "Monitoring records"][index]


def save_monitoring(at, index=0):
    [button for button in at.button if button.label == "Save monitoring records"][index].click().run()


def test_the_profile_page_links_and_unlinks_a_device(temp_db, tmp_path, monkeypatch):
    path = tmp_path / "profiles.db"
    monkeypatch.setenv(PROFILE_DB_ENV, str(path))
    store_sessions("device-child-01", 1)
    store_sessions("device-child-02", 1)
    with closing(ChildProfileRepository(path)) as repository:
        alex = repository.create("Alex", submission_token=uuid4())
        sam = repository.create("Sam", submission_token=uuid4())
    at = AppTest.from_file(PROFILE_PAGE, default_timeout=30).run()
    assert not at.exception
    assert monitoring_choice(at).options == ["Not connected", "device-child-01", "device-child-02"]

    monitoring_choice(at).set_value("device-child-01")
    save_monitoring(at)
    assert at.success[0].value == "Monitoring records updated."
    assert any(item.value == "Monitoring records: device-child-01" for item in at.caption)
    assert monitoring_choice(at, 1).options == ["Not connected", "device-child-02"]

    monitoring_choice(at).select_index(0)  # "Not connected"
    save_monitoring(at)
    with closing(ChildProfileRepository(path)) as repository:
        assert repository.monitoring_links() == {}
        assert [profile.id for profile in repository.list_profiles()] == [alex.id, sam.id]
    assert sum("Monitoring data has not been connected" in item.value for item in at.caption) == 2


def profile_page(tmp_path, monkeypatch, devices, names):
    """The Child Profiles page over a temporary profile database: `devices` with one stored session each, and the
    profiles `names`, created in order. Returns the page, the database path and the profiles."""
    path = tmp_path / "profiles.db"
    monkeypatch.setenv(PROFILE_DB_ENV, str(path))
    for device in devices:
        store_sessions(device, 1)
    with closing(ChildProfileRepository(path)) as repository:
        created = [repository.create(name, submission_token=uuid4()) for name in names]
    return AppTest.from_file(PROFILE_PAGE, default_timeout=30), path, created


def links_in(path):
    with closing(ChildProfileRepository(path)) as repository:
        return repository.monitoring_links()


def test_archiving_a_linked_profile_on_the_page_frees_its_device(temp_db, tmp_path, monkeypatch):
    at, path, (alex, sam) = profile_page(tmp_path, monkeypatch, ["device-child-01"], ["Alex", "Sam"])
    with closing(ChildProfileRepository(path)) as repository:
        repository.link_monitoring(alex.id, "device-child-01")
    at.run()
    assert monitoring_choice(at, 1).options == ["Not connected"]              # Sam: the device is Alex's
    assert any(item.value == "Archiving also disconnects the monitoring records (device-child-01). "
               "Every recorded session stays." for item in at.caption)
    [box for box in at.checkbox if box.label == "I confirm that I want to archive this profile."][0].check()
    [button for button in at.button if button.label == "Archive profile"][0].click().run()
    assert at.success[0].value == "Child profile archived."
    assert links_in(path) == {}
    assert monitoring_choice(at).options == ["Not connected", "device-child-01"]  # Sam, now the only active card


# Component 4's review of #97 (29 Dec 2026): when the device list changed between choosing and saving, the
# choice went back to the saved one, and the page still said "Monitoring records updated."

def test_a_device_that_appears_before_saving_keeps_the_parents_choice(temp_db, tmp_path, monkeypatch):
    at, path, (alex,) = profile_page(tmp_path, monkeypatch, ["device-child-01"], ["Alex"])
    at.run()
    monitoring_choice(at).set_value("device-child-01")
    store_sessions("device-child-02", 1)        # a live session stores a new device before the parent saves
    save_monitoring(at)
    assert links_in(path) == {alex.id: "device-child-01"}
    assert at.success[0].value == "Monitoring records updated."


def test_a_device_taken_by_another_profile_before_saving_is_not_reported_as_saved(temp_db, tmp_path, monkeypatch):
    at, path, (alex, sam) = profile_page(tmp_path, monkeypatch, ["device-child-01"], ["Alex", "Sam"])
    at.run()
    monitoring_choice(at).set_value("device-child-01")                 # on Alex's card
    with closing(ChildProfileRepository(path)) as repository:          # meanwhile, in another tab
        repository.link_monitoring(sam.id, "device-child-01")
    save_monitoring(at)
    assert links_in(path) == {sam.id: "device-child-01"}
    assert not at.success
    assert any(item.value == "Monitoring records not changed." for item in at.info)


def linked_dashboard(profiles, device):
    """The dashboard with a profile linked to `device` selected in the sidebar."""
    child = profiles.create("Alex", submission_token=uuid4())
    profiles.link_monitoring(child.id, device)
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.selectbox(key=selection.PROFILE_WIDGET).set_value(child.id).run()
    return at


def test_a_linked_profile_shows_its_devices_emotional_pattern(profiles, navigate_dashboard):
    store_sessions("device-child-01", 3)
    store_sessions("device-child-02", 5, emotional_state="calm")
    at = linked_dashboard(profiles, "device-child-01")
    navigate_dashboard(at, "Emotional Pattern")
    assert not at.exception, [error.value for error in at.exception]
    text = main_text(at)
    assert "Recorded sessions from this device · 3 sessions" in text
    assert "#### Current Emotional Pattern" in text
    assert at.main.get("plotly_chart") and "Each point shows the share of a recorded label" in text
    assert "SYNTHETIC DEMO DATA" not in text and "not been connected" not in text
    assert not [box for box in at.main.selectbox if box.label == "Select Child"]


def test_a_device_with_too_few_sessions_shows_the_minimum_message(profiles, navigate_dashboard):
    store_sessions("device-child-01", 2)
    at = linked_dashboard(profiles, "device-child-01")
    navigate_dashboard(at, "Emotional Pattern")
    assert not at.exception, [error.value for error in at.exception]
    text = main_text(at)
    assert "Recorded sessions from this device · 2 sessions" in text
    assert "The chart will appear when a two-week period has at least 3 sessions." in text
    assert not at.main.get("plotly_chart")


def test_an_unlinked_profile_keeps_todays_message_and_links_to_child_profiles(profiles, navigate_dashboard):
    store_sessions("device-child-01", 3)
    child = profiles.create("Alex", submission_token=uuid4())
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.selectbox(key=selection.PROFILE_WIDGET).set_value(child.id).run()
    navigate_dashboard(at, "Emotional Pattern")
    assert not at.exception
    assert selection.NOT_CONNECTED in main_text(at)
    assert "Recorded sessions" not in main_text(at)
    follow_page_link(at, at.main, "Connect monitoring records")
    assert not at.exception
    assert "Child Profiles" in main_text(at)


def test_the_overview_shows_the_linked_devices_summary_at_once(profiles):
    store_sessions("device-child-01", 3)
    at = linked_dashboard(profiles, "device-child-01")
    assert not at.exception, [error.value for error in at.exception]
    text = main_text(at)
    assert "Monitoring records are connected." in text
    assert "Recorded sessions from this device · 3 sessions" in text
    assert "Recorded emotional observations" in text
    assert "Choose a quiet moment and listen at your child" in text  # Parent Guidance, from the summary
    assert text.count(selection.DAILY_NOT_CONNECTED) == 3  # behavioral, safety and activity cards
    assert not [button for button in at.main.button if button.label.startswith("Show")]
    assert [link.proto.label for link in at.main.get("page_link")] == [
        "Open Emotional Pattern", "Open Behavioral Anomaly", "Open Safety Notifications", "Open Activity Summary",
    ]


def local_time(moment):
    """A UTC moment as this computer's local date and time, the way a parent reads a clock."""
    local = time.localtime(moment.timestamp())
    return f"{local.tm_mday} {time.strftime('%b %Y, %H:%M', local)}"


def test_the_linked_pages_say_when_the_latest_session_was_recorded(profiles, navigate_dashboard):
    first = datetime(2026, 12, 1, 12, 30, tzinfo=timezone.utc)
    store_sessions("device-child-01", 3, start=first)
    latest = local_time(first + timedelta(days=2))
    caption = f"Recorded sessions from this device · 3 sessions · latest session {latest}"
    at = linked_dashboard(profiles, "device-child-01")
    assert caption in main_text(at)
    navigate_dashboard(at, "Emotional Pattern")
    assert not at.exception, [error.value for error in at.exception]
    assert caption in main_text(at)


def test_a_linked_device_with_no_sessions_in_this_database_has_no_latest_time(profiles, navigate_dashboard):
    # For example, the dashboard was started with another DATABASE_URL than the monitor.
    at = linked_dashboard(profiles, "device-child-01")
    for page in ("Overview", "Emotional Pattern"):
        navigate_dashboard(at, page)
        assert not at.exception, (page, [error.value for error in at.exception])
        text = main_text(at)
        assert "Recorded sessions from this device · 0 sessions" in text, page
        assert "latest session" not in text, page


def test_a_new_browser_session_selects_the_only_active_profile(profiles):
    store_sessions("device-child-01", 3)
    child = profiles.create("Alex", submission_token=uuid4())
    profiles.link_monitoring(child.id, "device-child-01")
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception, [error.value for error in at.exception]
    assert at.selectbox(key=selection.PROFILE_WIDGET).value == child.id
    assert "Recorded sessions from this device · 3 sessions" in main_text(at)


def test_a_profile_the_parent_cleared_stays_cleared(profiles):
    profiles.create("Alex", submission_token=uuid4())
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.selectbox(key=selection.PROFILE_WIDGET).set_value(None).run()
    at.run()
    assert at.selectbox(key=selection.PROFILE_WIDGET).value is None
    assert "Select a child profile in the sidebar" in main_text(at)


def test_the_daily_activity_pages_say_daily_activity_is_not_connected_for_a_linked_profile(
        profiles, navigate_dashboard):
    store_sessions("device-child-01", 3)
    at = linked_dashboard(profiles, "device-child-01")
    # Safety Notifications lists the device's flagged sessions instead (ticket 36, test_safety_session_list.py).
    for title in ("Behavioral Anomaly", "Activity Summary"):
        navigate_dashboard(at, title)
        assert not at.exception, (title, [error.value for error in at.exception])
        text = main_text(at)
        assert selection.DAILY_NOT_CONNECTED in text and "Emotional Pattern page shows" in text, title
        assert selection.NOT_CONNECTED not in text, title
        assert not at.main.metric and not at.main.dataframe and not at.main.get("plotly_chart")
