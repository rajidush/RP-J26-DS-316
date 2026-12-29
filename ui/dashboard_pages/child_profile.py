from contextlib import closing
from uuid import uuid4

import streamlit as st
from sqlalchemy.exc import SQLAlchemyError

from db.child_profiles import (
    AGE_GROUPS, AVATARS, ChildProfileRepository, ProfileError, ProfileStorageError,
)
from ui import child_selection, theme


def profile_fields(profile=None):
    name = st.text_input("Display name", value=profile.display_name if profile else "")
    age_group = st.selectbox(
        "Age group (optional)", [None, *AGE_GROUPS],
        index=([None, *AGE_GROUPS].index(profile.age_group) if profile else 0),
        format_func=lambda value: value or "Prefer not to say",
    )
    avatar = st.selectbox(
        "Avatar (optional)", [None, *AVATARS],
        index=([None, *AVATARS].index(profile.avatar) if profile else 0),
        format_func=lambda value: AVATARS.get(value, "No avatar"),
    )
    return name, age_group, avatar


def save(action, success, *, new_profile=False):
    try:
        action()
    except ProfileError as exc:
        st.error(str(exc))
    except (OSError, SQLAlchemyError):
        st.error("The profile could not be saved. Please try again.")
    else:
        if new_profile:
            st.session_state["profiles_submission"] = str(uuid4())
        st.session_state["profiles_feedback"] = success
        st.rerun()


def add_profile(repository):
    if "profiles_submission" not in st.session_state:
        st.session_state["profiles_submission"] = str(uuid4())
    token = st.session_state["profiles_submission"]
    with st.expander("Add Child Profile"):
        with st.form(f"add-profile-{token}"):
            name, age_group, avatar = profile_fields()
            if st.form_submit_button("Save new profile", type="primary"):
                save(
                    lambda: repository.create(
                        name, submission_token=token, age_group=age_group, avatar=avatar,
                    ),
                    "Child profile added.",
                    new_profile=True,
                )


def monitoring_records(repository, profile, key, links, devices):
    linked = links.get(profile.id)
    st.caption(f"Monitoring records: {linked}" if linked else "Monitoring data has not been connected.")
    with st.expander("Monitoring Records"):
        if devices is None:
            st.caption("Monitoring records are unavailable. Please try again later.")
            return
        taken = {child for owner, child in links.items() if owner != profile.id}
        options = [None, *sorted({*devices, *filter(None, [linked])} - taken)]
        with st.form(f"monitoring-profile-{key}"):
            # A fixed key keeps the parent's choice when the device list changes before they save (a new
            # session's device, or a device another profile took). Without it Streamlit made a new widget,
            # back at the saved choice (Component 4's review of #97).
            choice = st.selectbox(
                "Monitoring records", options, index=options.index(linked),
                format_func=lambda value: value or "Not connected", key=f"monitoring-choice-{key}",
            )
            st.caption("Choose the device whose recorded sessions belong to this child." if devices else
                       "No monitoring records are stored yet. They appear after the first session.")
            if st.form_submit_button("Save monitoring records"):
                if choice == linked:
                    # Nothing to save, also when the chosen device is no longer offered: never say "updated".
                    st.info("Monitoring records not changed.")
                else:
                    save(
                        lambda: repository.unlink_monitoring(profile.id) if choice is None else
                        repository.link_monitoring(profile.id, choice),
                        "Monitoring records updated.",
                    )


def profile_card(repository, profile, links, devices):
    key = child_selection.profile_ui_key(profile.id)
    title = " ".join(filter(None, (AVATARS.get(profile.avatar), profile.display_name)))
    details = "Archived" if profile.archived else "Active"
    if profile.age_group:
        details = f"{details} · Age group {profile.age_group}"
    with theme.card(f"profile-{key}", title, details):
        if profile.archived:
            if st.button("Restore Profile", key=f"restore-{key}"):
                save(lambda: repository.restore(profile.id), "Child profile restored.")
            return
        with st.expander("Edit Profile"):
            with st.form(f"edit-profile-{key}"):
                name, age_group, avatar = profile_fields(profile)
                if st.form_submit_button("Save changes"):
                    save(
                        lambda: repository.edit(profile.id, name, age_group=age_group, avatar=avatar),
                        "Child profile updated.",
                    )
        monitoring_records(repository, profile, key, links, devices)
        with st.expander("Archive Profile"):
            if links.get(profile.id):
                st.caption(f"Archiving also disconnects the monitoring records ({links[profile.id]}). "
                           "Every recorded session stays.")
            with st.form(f"archive-profile-{key}", clear_on_submit=True):
                confirmed = st.checkbox("I confirm that I want to archive this profile.")
                if st.form_submit_button("Archive profile"):
                    if confirmed:
                        save(lambda: repository.archive(profile.id), "Child profile archived.")
                    else:
                        st.error("Confirm that you want to archive this profile.")


def render_profiles(repository):
    profiles = repository.list_all()
    links = repository.monitoring_links()
    devices = child_selection.monitoring_device_ids()
    feedback = st.session_state.pop("profiles_feedback", None)
    if feedback:
        st.success(feedback)
    add_profile(repository)
    st.subheader("Active profiles")
    active = [profile for profile in profiles if not profile.archived]
    if not active:
        st.info("No active child profiles. Add a profile to get started.")
    for profile in active:
        profile_card(repository, profile, links, devices)

    with st.expander("Archived profiles"):
        archived = [profile for profile in profiles if profile.archived]
        if not archived:
            st.caption("No archived profiles.")
        for profile in archived:
            profile_card(repository, profile, links, devices)


theme.page_header("Child Profiles", "Manage the child profiles saved on this device.")
if child_selection.sqlite_test_enabled():
    st.info("SQLite testing mode uses synthetic children. Select a synthetic test child in the sidebar.")
    st.stop()
try:
    with closing(ChildProfileRepository()) as repository:
        render_profiles(repository)
except (OSError, ProfileStorageError, SQLAlchemyError):
    st.error(
        "Child profiles are unavailable. Check that local profile storage is accessible and try again."
    )
