import sqlite3
from contextlib import closing
from datetime import date
from io import StringIO

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from db import comp3
from test_dashboard_navigation import APP, main_text
from ui import child_selection as selection, services


CHILDREN = ["C010", "C011", "C015", "C016"]


@pytest.fixture
def sqlite_test_db(temp_db, monkeypatch):
    path = temp_db.url.database
    data = services.C4_DIR / "data"
    sessions = pd.read_csv(data / "educator_sessions.csv")
    for record in sessions.loc[sessions.child_id.isin(CHILDREN)].to_dict("records"):
        comp3.save_comp3_output(record)
    daily = services.load_daily_csv(data / "behavioral_daily.csv")
    incomplete = pd.read_csv(services.C4_DIR / "outputs" /
                             "temporal_detection_optimization_step05" / "controlled_inputs.csv")
    incomplete = incomplete.loc[incomplete.child_id.eq("controlled-0-incomplete")].assign(child_id="C011")
    daily = pd.concat([daily.loc[daily.child_id.isin(["C010", "C015", "C016"])],
                       services.load_daily_csv(StringIO(incomplete.to_csv(index=False)))])
    with closing(sqlite3.connect(path)) as db:
        daily.to_sql("test_c4_daily_features", db, index=False)
    monkeypatch.setenv(selection.SQLITE_TEST_ENV, path)
    return path


@pytest.fixture
def forbid_other_sources(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("SQLite testing mode opened another dashboard data source")

    for name in ("startup", "behavioral_daily_source", "behavioral_external_source", "demo_sessions"):
        monkeypatch.setattr(services, name, forbidden)
    monkeypatch.setattr(selection, "ChildProfileRepository", forbidden)


def test_sqlite_dashboard_shared_child_and_dates(sqlite_test_db, forbid_other_sources,
                                                 navigate_dashboard, monkeypatch):
    emotional, behavioral = {}, {}
    original_emotional = services.emotional_pattern_report
    original_behavioral = services.enhanced_behavioral_assessment

    def emotion(rows, child, *args, **kwargs):
        assert set(rows.child_id) == {child}
        result = original_emotional(rows, child, *args, **kwargs)
        emotional[child] = (result["overall_pattern"], result["trend"])
        return result

    def behavior(rows, child, through, bundle):
        assert set(rows.child_id) == {child}
        assert rows.date.max() == through
        result = original_behavioral(rows, child, through, bundle)
        behavioral[child] = result
        return result

    monkeypatch.setattr(services, "emotional_pattern_report", emotion)
    monkeypatch.setattr(services, "enhanced_behavioral_assessment", behavior)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert at.selectbox(key=selection.SQLITE_TEST_CHILD).options == CHILDREN
    assert not at.toggle

    for child, day, assertion in [
        ("C010", date(2026, 9, 26), "detected an unusual pattern"),
        ("C011", date(2026, 9, 6), "Safety monitoring was incomplete"),
        ("C015", date(2026, 9, 7), "Recent Behavioral Pattern"),
        ("C016", date(2026, 9, 28), "detected no unusual pattern"),
    ]:
        at.selectbox(key=selection.SQLITE_TEST_CHILD).set_value(child).run()
        navigate_dashboard(at, "Emotional Pattern")
        assert not at.exception
        assert f"Synthetic test data · Child {child}" in main_text(at)
        navigate_dashboard(at, "Behavioral Anomaly")
        date_widget = at.selectbox(key=f"f2_activity_{child}")
        assert date_widget.value == date(2026, 9, 28)
        date_widget.set_value(day).run()
        assert not at.exception
        text = main_text(at) + " " + " ".join(message.value for message in at.main.warning)
        assert assertion in text
        if child == "C010":
            assert "Urgent safety review · Selected day" in text
        if child == "C015":
            assert behavioral[child].history.iloc[-1]["ewma_active"]
        if child == "C011":
            assert pd.isna(behavioral[child].history.iloc[-1]["flag"])
        for title, prefix in [("Safety Notifications", "safety"), ("Activity Summary", "activity")]:
            navigate_dashboard(at, title)
            assert not at.exception
            assert f"Synthetic test data · Child {child}" in main_text(at)
            assert at.selectbox(key=f"{prefix}-assessment-date-{child}").value == day

    assert emotional["C010"][1] == "improving"
    assert emotional["C011"][1] == "not enough data"
    assert emotional["C016"] == ("Calm / reflective", "stable")
    navigate_dashboard(at, "Overview")
    for key in ("emotional", "behavioral"):
        at.button(key=f"overview-run-{key}").click().run()
    assert not at.exception
    assert "Assessment date: 2026-09-28" in main_text(at)
    assert "Function 02 SQLite test · Fictional child C016" in main_text(at)
    navigate_dashboard(at, "Child Profiles")
    assert not at.exception
    assert "SQLite testing mode uses synthetic children" in main_text(at)


@pytest.mark.parametrize("invalid", ["unset_path", "missing_file", "missing_table"])
def test_sqlite_mode_reports_unavailable_without_fallback(tmp_path, monkeypatch, invalid,
                                                          forbid_other_sources, navigate_dashboard):
    path = tmp_path / "invalid.db"
    if invalid == "missing_table":
        with closing(sqlite3.connect(path)) as db:
            db.execute("CREATE TABLE unrelated (id INTEGER)")
    monkeypatch.setenv(selection.SQLITE_TEST_ENV, "" if invalid == "unset_path" else str(path))
    at = AppTest.from_file(APP, default_timeout=30).run()
    for page in ("Overview", "Emotional Pattern", "Behavioral Anomaly", "Safety Notifications", "Activity Summary"):
        navigate_dashboard(at, page)
        assert not at.exception
        assert "SQLite test data unavailable" in main_text(at)
    assert path.exists() == (invalid == "missing_table")
