import sqlite3
from contextlib import closing
from datetime import date, datetime
from io import StringIO

import pandas as pd
import pytest

from ui import services


@pytest.fixture
def daily_database(tmp_path):
    path = tmp_path / "daily #.db"
    rows = services.behavioral_daily_source()["daily"]
    rows = rows.loc[rows["child_id"].isin(["C001", "C002"])].groupby("child_id").head(3).copy()
    first = rows.index[0]
    rows.loc[first, "screen_monitor_observed"] = None
    rows.loc[first, "language_monitor_observed"] = 0
    rows.loc[first, "screen_max_confidence"] = None
    rows.loc[first, "screen_self_harm_imagery_incidents"] = 2
    with closing(sqlite3.connect(path)) as db:
        rows.iloc[::-1].to_sql("test_c4_daily_features", db, index=False)
    return path, services.load_daily_csv(StringIO(rows.to_csv(index=False)))


def test_child_history_matches_csv_and_is_read_only(daily_database):
    path, csv = daily_database
    before = path.read_bytes()
    expected = csv.loc[csv["child_id"].eq("C001")].reset_index(drop=True)
    through = expected.at[1, "date"]
    daily = services.load_daily_sqlite(path, " C001 ", through=through)
    pd.testing.assert_frame_equal(daily, expected.iloc[:2])
    pd.testing.assert_frame_equal(
        services.load_daily_sqlite(path, "C001", start_date=through, through=through),
        expected.iloc[[1]].reset_index(drop=True),
    )
    assert pd.isna(daily.at[0, "screen_monitor_observed"])
    assert pd.isna(daily.at[0, "screen_max_confidence"])
    assert daily.at[0, "language_monitor_observed"] == 0
    assert services.behavioral_urgent_review(daily)[0].at[0, "is_urgent"]
    assert not services.behavioral_observed_days(daily).at[0]
    assert path.read_bytes() == before
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize("child_id", [None, 7, "", "  "])
def test_invalid_child_id(daily_database, child_id):
    path, _ = daily_database
    with pytest.raises(ValueError, match="child_id"):
        services.load_daily_sqlite(path, child_id)


def test_unknown_child_and_empty_range(daily_database):
    path, _ = daily_database
    assert services.load_daily_sqlite(path, "C001' OR 1=1 --").empty
    assert services.load_daily_sqlite(path, "C001", through=date(2000, 1, 1)).empty


@pytest.mark.parametrize("bounds", [
    {"through": "2026-07-03"},
    {"through": datetime(2026, 7, 3)},
    {"start_date": date(2026, 7, 3), "through": date(2026, 7, 2)},
])
def test_invalid_date_bounds(daily_database, bounds):
    path, _ = daily_database
    with pytest.raises(ValueError, match="date"):
        services.load_daily_sqlite(path, "C001", **bounds)


def test_missing_database_is_not_created(tmp_path):
    path = tmp_path / "missing.db"
    with pytest.raises(FileNotFoundError):
        services.load_daily_sqlite(path, "C001")
    assert not path.exists()


@pytest.mark.parametrize(("statement", "error"), [
    ("DROP TABLE test_c4_daily_features", "Could not read test_c4_daily_features"),
    ("ALTER TABLE test_c4_daily_features DROP COLUMN date", "missing required columns: date"),
    ("ALTER TABLE test_c4_daily_features DROP COLUMN screen_incidents", "missing required columns"),
    ("ALTER TABLE test_c4_daily_features DROP COLUMN screen_monitor_observed", "missing coverage columns"),
    ("UPDATE test_c4_daily_features SET language_monitor_observed = 7", "must be True/False or 1/0"),
    ("INSERT INTO test_c4_daily_features SELECT * FROM test_c4_daily_features", "more than one row"),
])
def test_invalid_tables(daily_database, statement, error):
    path, _ = daily_database
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(statement)
    with pytest.raises(ValueError, match=error):
        services.load_daily_sqlite(path, "C001")
