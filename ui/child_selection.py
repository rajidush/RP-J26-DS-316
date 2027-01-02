"""Session-scoped assessment context for the parent dashboard."""

import os
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import date
from hashlib import sha256
from uuid import uuid4

import pandas as pd
import streamlit as st
from sqlalchemy.exc import SQLAlchemyError

from db import comp3
from db.child_profiles import AVATARS, ChildProfileRepository, ProfileStorageError
from ui import activity_summary, safety_summary, services, session_alerts, theme


SELECTED_PROFILE = "dashboard_selected_profile_id"
PROFILE_WIDGET = "dashboard_profile_widget"
DEMO_WIDGET = "dashboard_demo_mode"
_PROFILE_SNAPSHOT = "dashboard_profile_snapshot"
_HAS_ACTIVE_PROFILES = "dashboard_has_active_profiles"
_PROFILE_UI_KEYS = "dashboard_profile_ui_keys"
F1_DEMO_CHILD = "f1_demo_child"
F2_DEMO_CHILD = "f2_child"
OVERVIEW_DEMO_RESULTS = "overview_demo_results"
_F2_DEMO_CONTEXT = "dashboard_f2_demo_context"
F2_SAFETY_DATE = "dashboard_f2_safety_date"
_ENHANCED_RESULT = "dashboard_enhanced_result"
ACTIVITY_PERIOD = "dashboard_activity_period"
_ACTIVITY_RESULT = "dashboard_activity_result"
CSV_ASSESSMENT_WIDGET = "dashboard_csv_assessment"
CSV_WIDGET_PREFIX = "f2_csv_"
SQLITE_TEST_ENV = "C4_SQLITE_TEST_DB"
SQLITE_TEST_CHILD = "dashboard_sqlite_test_child"
_SQLITE_TEST_CONTEXT = "dashboard_sqlite_test_context"
_MONITORING_LINKS = "dashboard_monitoring_links"
_MONITORING_PERIODS = "dashboard_monitoring_periods"
NOT_CONNECTED = "Monitoring data has not been connected for this child."
DAILY_NOT_CONNECTED = "Daily activity is not connected yet."
LINKED_NOT_CONNECTED = f"{DAILY_NOT_CONNECTED} The Emotional Pattern page shows this child's recorded sessions."


def sqlite_test_enabled():
    return SQLITE_TEST_ENV in os.environ


def render_sqlite_test_selector(configure_sessions):
    st.session_state.pop(_SQLITE_TEST_CONTEXT, None)
    with st.sidebar:
        st.caption("SQLite testing mode · Synthetic test data")
        filename = os.environ[SQLITE_TEST_ENV].strip()
        try:
            if not filename:
                raise ValueError("A test database path is required")
            configure_sessions(filename)
            children = services.sqlite_test_children(filename)
            if not children:
                raise ValueError("There are no shared test child IDs")
            child = st.selectbox("Synthetic test child", children, key=SQLITE_TEST_CHILD,
                                 on_change=_change_mode)
            sessions = services.sessions_for_child({"source": "database"}, child)
            daily = services.load_daily_sqlite(filename, child)
            if sessions.empty or daily.empty:
                raise ValueError("Both assessments need records for the selected test child")
        except (OSError, ValueError, sqlite3.DatabaseError, SQLAlchemyError) as error:
            services.log_assessment_failure("SQLite test", "record loading", error)
            st.warning("SQLite test data unavailable. Check the configured test database.")
            return
    st.session_state[_SQLITE_TEST_CONTEXT] = (
        child,
        {"source": "sqlite-test", "child_ids": [child], "sessions": sessions},
        {"source": "sqlite-test", "child_ids": [child], "daily": daily},
    )


def sqlite_test_context():
    context = st.session_state.get(_SQLITE_TEST_CONTEXT)
    if context is None:
        st.info("SQLite test data unavailable. Check the configured test database.")
        st.stop()
    st.caption(f"SQLite testing mode · Synthetic test data · Child {context[0]}")
    return context


def monitoring_device_ids():
    """The child_ids Component 3 has stored sessions under, or None if they cannot be read."""
    try:
        return comp3.list_child_ids()
    except (OSError, SQLAlchemyError) as error:
        services.log_assessment_failure("monitoring records", "device list", error)
        return None


def _profile_labels(profiles):
    names = Counter(profile.display_name for profile in profiles)
    occurrences = Counter()
    labels = {}
    for profile in profiles:
        name = profile.display_name
        occurrences[name] += 1
        avatar = AVATARS.get(profile.avatar, "").split(" ", 1)[0]
        label = f"{avatar} {name}" if avatar else name
        if names[name] > 1:
            label += f" · Profile {occurrences[name]}"
        labels[profile.id] = label
    # A display name can itself contain a suffix used for disambiguation.
    if len(set(labels.values())) != len(labels):
        labels = {key: f"{index}. {label}" for index, (key, label) in enumerate(labels.items(), 1)}
    return labels


def _select_profile():
    st.session_state[SELECTED_PROFILE] = st.session_state[PROFILE_WIDGET]


def _change_mode():
    for key in (F1_DEMO_CHILD, F2_DEMO_CHILD, OVERVIEW_DEMO_RESULTS, _F2_DEMO_CONTEXT,
                F2_SAFETY_DATE, _ENHANCED_RESULT, ACTIVITY_PERIOD, _ACTIVITY_RESULT,
                CSV_ASSESSMENT_WIDGET):
        st.session_state.pop(key, None)
    clear_csv_assessment()


def clear_csv_assessment():
    st.session_state.pop(_ENHANCED_RESULT, None)
    for key in list(st.session_state.keys()):
        if key.startswith(CSV_WIDGET_PREFIX):
            del st.session_state[key]


def demo_mode_active():
    return st.session_state.get(DEMO_WIDGET, False)


def behavioral_demo_picker(label, ids, key, *, index=None, **kwargs):
    """Retain the Function 02 identity across page-specific widgets."""
    def select(child):
        if child == st.session_state.get(_F2_DEMO_CONTEXT):
            return
        st.session_state[_F2_DEMO_CONTEXT] = child
        st.session_state.pop(F2_SAFETY_DATE, None)
        st.session_state.pop(_ENHANCED_RESULT, None)
        st.session_state.pop(_ACTIVITY_RESULT, None)
        st.session_state.get(OVERVIEW_DEMO_RESULTS, {}).pop("behavioral", None)

    child = st.session_state.get(_F2_DEMO_CONTEXT)
    if child not in ids:
        default = None if index is None or not ids else ids[index]
        if child != default:
            select(default)
        child = default
    if st.session_state.get(key) != child:
        st.session_state[key] = child

    return st.selectbox(label, ids, index=None, key=key,
                        on_change=lambda: select(st.session_state[key]), **kwargs)


def behavioral_date_picker(label, dates, key):
    """Display the shared date and update it only on a user selection."""
    child_key = SQLITE_TEST_CHILD if sqlite_test_enabled() else _F2_DEMO_CONTEXT
    child = st.session_state.get(child_key)

    def select_date():
        selected = st.session_state[key]
        # A rerun can deliver a date event from the outgoing child's widget.
        if child == st.session_state.get(child_key) and type(selected) is date and selected in dates:
            st.session_state[F2_SAFETY_DATE] = selected

    through = _assessment_date(dates)
    widget_date = st.session_state.get(key)
    if type(widget_date) is not date or widget_date != through:
        st.session_state[key] = through
    return st.selectbox(label, dates, index=None, key=key, format_func=str, on_change=select_date)


def _assessment_date(dates):
    through = st.session_state.get(F2_SAFETY_DATE)
    if type(through) is not date or through not in dates:
        through = max(dates, default=None)
        st.session_state[F2_SAFETY_DATE] = through
    return through


def activity_demo_summary(source, child):
    rows = safety_summary.records_for(source, child)
    if rows.empty:
        return None
    period = st.session_state.get(ACTIVITY_PERIOD, activity_summary.DEFAULT_PERIOD)
    days = activity_summary.PERIODS[period]
    through = _assessment_date(rows["date"].unique())
    cached = st.session_state.get(_ACTIVITY_RESULT)
    if cached and cached[:2] == (through, days) and cached[2].equals(rows):
        return cached[3]
    result = activity_summary.summarize(rows, through, days)
    st.session_state[_ACTIVITY_RESULT] = (through, days, rows.copy(), result)
    return result


def artifact_revisions(directory, names):
    versions = []
    for name in names:
        path = (directory / name).absolute()
        try:
            versions.append((path, sha256(path.read_bytes()).digest()))
        except OSError:
            versions.append((path, None))
    return tuple(versions)


def safety_demo_summary(source, child, through=None):
    rows = safety_summary.records_for(source, child)
    if rows.empty:
        return safety_summary.SafetySummary()
    through = through or _assessment_date(rows["date"].unique())
    return safety_summary.summarize(enhanced_assessment(source, child, through))


def enhanced_assessment(source, child, through):
    if source["source"] == "upload" and not demo_mode_active() and child in source["child_ids"]:
        daily = source["daily"]
        rows = daily.loc[daily["child_id"].eq(child)]
    else:
        rows = safety_summary.records_for(source, child)
    rows = rows.loc[rows["date"].le(through)].sort_values("date").reset_index(drop=True)
    bundle_bytes = services.enhanced_bundle_bytes()
    context = (source["source"], source.get("identity"), source.get("revision"),
               child, through, demo_mode_active(), bundle_bytes)
    cached = st.session_state.get(_ENHANCED_RESULT)
    if cached and cached[0] == context and cached[1].equals(rows):
        return cached[2]
    result = services.enhanced_behavioral_assessment(rows, child, through, bundle_bytes)
    if result.status == "available" and result.urgent_review is not None:
        st.session_state[_ENHANCED_RESULT] = (context, rows.copy(), result)
    else:
        st.session_state.pop(_ENHANCED_RESULT, None)
    return result


def has_active_profiles():
    """Return None if profile storage could not be read."""
    return st.session_state.get(_HAS_ACTIVE_PROFILES)


def selected_profile():
    """Return the revalidated local profile only in local mode."""
    if demo_mode_active():
        return None
    return st.session_state.get(_PROFILE_SNAPSHOT)


def selected_monitoring_child():
    """The child_id of the monitoring records linked to the selected profile, only in local mode."""
    profile = selected_profile()
    if profile is None:
        return None
    return st.session_state.get(_MONITORING_LINKS, {}).get(profile.id)


def monitoring_source(child):
    """A session source over what Component 3 stored for one linked device: only the sessions that belong to the
    selected profile (db.child_profiles.owned_sessions()), by the link periods read with the links. Every linked
    page reads through it. Without periods for the device, no session is shown."""
    profile = selected_profile()
    return {"source": "database", "child_ids": [child], "sessions": None,
            "profile_id": profile.id if profile else None,
            "periods": st.session_state.get(_MONITORING_PERIODS, {}).get(child, ())}


def monitoring_records(child):
    """The selected profile's records from one linked device, oldest first, or None if they cannot be read.
    Whole records: services.sessions_for_child() keeps Function 1's columns only, without dialogue_summary and
    urgent_reason, which the Safety Notifications list needs (ticket 36)."""
    try:
        return services.session_records(monitoring_source(child), child)
    except (OSError, SQLAlchemyError) as error:
        services.log_assessment_failure("monitoring records", "session list", error)
        return None


def recorded_sessions_caption(sessions):
    """The caption over a linked device's sessions: how many, and when the latest was recorded,
    in this computer's local time (Component 3 stores UTC)."""
    caption = f"{session_alerts.RECORDED_SESSIONS} · {theme.plural(len(sessions), 'session')}"
    if sessions.empty:
        return caption
    latest = pd.to_datetime(sessions["timestamp"], utc=True).max().to_pydatetime().astimezone()
    return f"{caption} · latest session {session_alerts.local_time(latest)}"


def connection_message():
    """What a local page that cannot show records says about the selected profile."""
    return LINKED_NOT_CONNECTED if selected_monitoring_child() else NOT_CONNECTED


def selected_profile_label(*, include_avatar=False):
    profile = selected_profile()
    if profile is None:
        return None
    avatar = AVATARS.get(profile.avatar, "").split(" ", 1)[0] if include_avatar else ""
    return f"{avatar} {profile.display_name}" if avatar else profile.display_name


def profile_ui_key(profile_id):
    keys = st.session_state.setdefault(_PROFILE_UI_KEYS, {})
    if profile_id not in keys:
        keys[profile_id] = uuid4().hex
    return keys[profile_id]


def render_profile_selector():
    with st.sidebar:
        links, periods = {}, {}
        try:
            with closing(ChildProfileRepository()) as repository:
                profiles = repository.list_profiles()
                links = repository.monitoring_links()
                periods = repository.monitoring_periods()
        except (OSError, ProfileStorageError, SQLAlchemyError):
            profiles = []
            st.session_state[_HAS_ACTIVE_PROFILES] = None
            st.warning("Local child profiles are temporarily unavailable.")
        else:
            st.session_state[_HAS_ACTIVE_PROFILES] = bool(profiles)
            if not profiles:
                st.caption("Add a child profile on the Child Profiles page.")

        labels = _profile_labels(profiles)
        if SELECTED_PROFILE not in st.session_state and len(labels) == 1:
            # A new browser session with one active profile: there is nothing to choose between.
            # A stored, cleared or invalid choice is never replaced.
            st.session_state[SELECTED_PROFILE] = next(iter(labels))
        selected = st.session_state.get(SELECTED_PROFILE)
        if not isinstance(selected, str) or selected not in labels:
            selected = None
        st.session_state[SELECTED_PROFILE] = selected

        if st.session_state.get(PROFILE_WIDGET) != selected:
            st.session_state[PROFILE_WIDGET] = selected
        st.selectbox(
            "Child profile", list(labels), index=None, placeholder="Select a child profile",
            key=PROFILE_WIDGET, format_func=labels.__getitem__,
            on_change=_select_profile, disabled=demo_mode_active() or not profiles,
        )
        st.session_state[_PROFILE_SNAPSHOT] = next(
            (profile for profile in profiles if profile.id == selected), None,
        )
        st.session_state[_MONITORING_LINKS] = links
        st.session_state[_MONITORING_PERIODS] = periods


def render_demo_control():
    with st.sidebar:
        if st.toggle("Demo Mode", key=DEMO_WIDGET, on_change=_change_mode):
            st.caption("Demo Mode uses fictional data. Each assessment has its own demo child selector.")


def monitoring_context(title):
    """For a page that shows a linked device's sessions. Demo Mode: None. A selected profile with
    linked monitoring records: the page title, then (child_id, source). Otherwise stop the page."""
    if demo_mode_active():
        return None
    child = selected_monitoring_child()
    if child is None:
        show_assessment_context(title, link_profiles=True)
    theme.page_header(title)
    return child, monitoring_source(child)


def show_assessment_context(title, *, show_title=True, link_profiles=False):
    """Stop before scoring unless the parent explicitly enabled Demo Mode."""
    if demo_mode_active():
        return

    if show_title:
        theme.page_header(title)
    label = selected_profile_label()
    if label is None:
        st.info("Select a child profile in the sidebar, or turn on Demo Mode to explore fictional data.")
    else:
        with theme.card("selected-profile", label):
            st.info(connection_message())
            if link_profiles:
                st.page_link("dashboard_pages/child_profile.py", label="Connect monitoring records",
                             icon=":material/person:")
    st.stop()
