"""
Everything the Component 4 UI does with data: DB queries (via db/),
Function 1 (Emotional Pattern Clustering), Function 2 (Behavioral Anomaly
Detection) and the demo datasets.
The Streamlit pages only call functions
from this module; colours and styling live in ui/theme.py.

Only contract fields are ever read or shown -- never raw conversation content.
"""
import importlib
import importlib.util
import json
import logging
import os
import random
import sqlite3
import sys
import warnings
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from math import isfinite
from pathlib import Path

import pandas as pd
from sqlalchemy import URL

from db import DuplicateRecordError, InvalidRecordError, configure, get_database_url, init_db
from db import comp3
from db.child_profiles import owned_sessions
from db.comp3 import EMOTIONAL_STATES, RISK_LEVELS

ROOT = Path(__file__).resolve().parent.parent
C4_DIR = ROOT / "component4_profiling_xai"
F1_MODULE_PATH = C4_DIR / "src" / "emotional_pattern.py"
F1_ARTIFACT_FILES = ("emotional_pattern_kmeans.pkl", "emotional_pattern_scaler.pkl",
                     "emotional_pattern_metadata.json")
_LOGGER = logging.getLogger(__name__)


def log_assessment_failure(assessment, stage, error=None):
    """Record the failure stage without logging records or exception text."""
    _LOGGER.warning("%s: %s (%s)", assessment, stage,
                    type(error).__name__ if error is not None else "unavailable")

# Contract columns shown in tables, in this order. dialogue_summary is the
# contract's parent-safe summary, shown only in the detail view.
TABLE_COLUMNS = ["session_id", "timestamp", "risk_level", "emotional_state",
                 "self_regulation_shown", "escalation_flag", "dialogue_turns"]

# Function 1's pattern (cluster) names, least to most severe -- the model
# metadata's severity_order. ui/theme.py maps each to a colour and face.
PATTERN_ORDER = ["Calm / reflective", "Withdrawn / unclear", "Defensive", "Distressed"]

# Fewest sessions a pattern is computed from -- for a child overall and for
# each 2-week trend window (the trained model's trend_settings.min_sessions).
MIN_SESSIONS_FOR_PATTERN = 3


# --- Startup ----------------------------------------------------------------------

def startup():
    """Create tables if needed. The URL comes from DATABASE_URL, exactly as in db/base.py."""
    init_db()
    return get_database_url()


# --- Reading sessions ---------------------------------------------------------------

def dashboard_kpis():
    stats = comp3.session_stats()
    total = stats["total"]
    return {
        "total_sessions": total,
        "escalated": stats["escalated"],
        "high_risk": stats["high_risk"],
        "self_regulation_pct": round(100 * stats["self_regulation"] / total, 1) if total else 0.0,
    }


def risk_level_counts():
    return comp3.risk_summary()


def emotional_state_counts():
    return comp3.emotional_state_summary()


def date_range_to_bounds(start_date=None, end_date=None):
    """Inclusive calendar dates (UTC) -> (start, end) datetimes, end exclusive."""
    start = datetime.combine(start_date, time.min, timezone.utc) if start_date else None
    end = (datetime.combine(end_date + timedelta(days=1), time.min, timezone.utc)
           if end_date else None)
    return start, end


def list_sessions(risk_levels=None, emotional_states=None, escalation_flag=None,
                  start_date=None, end_date=None):
    """Filtered sessions, newest first. Dates are inclusive calendar days in UTC."""
    start, end = date_range_to_bounds(start_date, end_date)
    return comp3.list_sessions(risk_levels=risk_levels, emotional_states=emotional_states,
                               escalation_flag=escalation_flag, start=start, end=end)


def sessions_table(sessions):
    """Sessions as a DataFrame with only the table columns."""
    return pd.DataFrame(sessions, columns=TABLE_COLUMNS)


def get_session(session_id):
    return comp3.get_session(session_id)


def escalated_sessions():
    return comp3.get_escalated_sessions()


# --- Adding records -----------------------------------------------------------------

def _format_errors(exc):
    """Human-readable list of problems from a db error."""
    cause = exc.__cause__
    if hasattr(cause, "errors"):  # pydantic ValidationError
        out = []
        for err in cause.errors():
            field = ".".join(str(p) for p in err["loc"]) or "(record)"
            out.append(f"{field}: {err['msg']}")
        return out
    return [str(exc)]


def save_record(data):
    """Save one record. Returns {"ok": True, "id": row_id} or {"ok": False, "errors": [...]}."""
    if not isinstance(data, dict):
        return {"ok": False, "errors": [f"Expected a JSON object, got {type(data).__name__}"]}
    try:
        return {"ok": True, "id": comp3.save_comp3_output(data)}
    except (InvalidRecordError, DuplicateRecordError) as exc:
        return {"ok": False, "errors": _format_errors(exc)}


def parse_json_records(text):
    """JSON text (one object or a list of objects) -> list of records.
    Raises ValueError with a readable message on bad JSON."""
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Not valid JSON: {exc.msg} (line {exc.lineno}, column {exc.colno})") from exc
    if isinstance(parsed, dict):
        return [parsed]
    if isinstance(parsed, list):
        return parsed
    raise ValueError("JSON must be an object or a list of objects")


def import_records(records):
    """Save each record independently; returns one result per record, in order."""
    results = []
    for i, data in enumerate(records):
        result = save_record(data)
        sid = data.get("session_id") if isinstance(data, dict) else None
        results.append({"index": i, "session_id": sid, **result})
    return results


# --- Component 4 modules --------------------------------------------------------------

def _load_module(name, path):
    # Loaded by file path under a unique name: component1/2/4 each have a
    # top-level `src` package, so `import src...` would collide in one process.
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def _f1_module():
    return _load_module("c4_emotional_pattern", F1_MODULE_PATH)


# --- Function 1: where the per-child sessions come from ------------------------------

F1_COLUMNS = ["child_id"] + TABLE_COLUMNS

# Each demo child's dominant emotional_state per 2-week phase (~9 weeks).
DEMO_TRAJECTORIES = {
    "C001": ["calm", "calm", "calm", "calm", "calm"],
    "C002": ["unclear", "unclear", "defensive", "defensive", "distressed"],
    "C003": ["distressed", "defensive", "unclear", "calm", "calm"],
    "C004": ["calm", "calm", "unclear", "defensive", "defensive"],
    "C005": ["defensive", "unclear", "unclear", "unclear", "calm"],
}
DEMO_START = datetime(2026, 8, 3, tzinfo=timezone.utc)
DEMO_DAYS = 63
_DEMO_RISK = {"calm": ("low", "low", "moderate"), "unclear": ("low", "moderate", "moderate"),
              "defensive": ("moderate", "moderate", "high"),
              "distressed": ("moderate", "high", "high")}


def demo_sessions(seed=316):
    """Deterministic, clearly synthetic sessions for C001-C005 over ~2 months,
    in the Component 3 contract shape plus child_id. Only used until the
    Component 3 contract carries a child_id. Never written to the database."""
    rng = random.Random(seed)
    rows = []
    for child, phases in DEMO_TRAJECTORIES.items():
        day, n = 0, 0
        while day < DEMO_DAYS:
            dominant = phases[min(day // 14, len(phases) - 1)]
            emotion = dominant if rng.random() < 0.8 else rng.choice(EMOTIONAL_STATES)
            risk = rng.choice(_DEMO_RISK[emotion])
            n += 1
            when = DEMO_START + timedelta(days=day, hours=rng.randint(15, 20),
                                          minutes=rng.choice((0, 15, 30, 45)))
            rows.append({
                "child_id": child,
                "session_id": f"DEMO-{child}-{n:03d}",
                "timestamp": when.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "risk_level": risk,
                "emotional_state": emotion,
                "self_regulation_shown": emotion == "calm" and rng.random() < 0.3,
                "escalation_flag": risk == "high" and emotion == "distressed",
                "dialogue_turns": 3 if emotion == "unclear" else 2,
            })
            day += rng.choice((1, 2, 2, 3))
    return pd.DataFrame(rows, columns=F1_COLUMNS)


def load_sessions_csv(file):
    """CSV with child_id + the contract fields (e.g.
    component4_profiling_xai/data/educator_sessions.csv). dialogue_summary and
    any other extra columns are dropped as soon as the file is read."""
    df = pd.read_csv(file)
    if "child_id" not in df.columns:
        raise ValueError("The CSV has no child_id column")
    return df[[c for c in F1_COLUMNS if c in df.columns]]


def child_session_source(uploaded_csv=None, *, demo_only=False):
    """Where Function 1's per-child data comes from, in priority order:
    an uploaded CSV, else database records that carry child_id (from
    Component 3's data harness), else the demo dataset. The dashboard's explicit
    Demo Mode uses demo_only to bypass uploaded and database records.

    Returns {"source": "upload" | "database" | "demo", "child_ids": [...],
    "sessions": DataFrame, or None for "database" (queried per child)}.
    """
    if not demo_only:
        if uploaded_csv is not None:
            sessions = load_sessions_csv(uploaded_csv)
            return {"source": "upload", "child_ids": child_ids(sessions), "sessions": sessions}
        ids = comp3.list_child_ids()
        if ids:
            return {"source": "database", "child_ids": ids, "sessions": None}
    sessions = demo_sessions()
    return {"source": "demo", "child_ids": child_ids(sessions), "sessions": sessions}


def session_records(source, child_id):
    """One child's whole records from a database source, oldest first. A linked profile's source
    (child_selection.monitoring_source()) keeps only the sessions that belong to that profile, so a device
    that moved from another child's profile shows none of that child's sessions (Component 4's review of #101)."""
    records = comp3.get_sessions_for_child(child_id)
    if "periods" in source:
        records = owned_sessions(records, source["profile_id"], source["periods"])
    return records


def sessions_for_child(source, child_id):
    """One child's sessions (child_id + contract columns) from a child_session_source()."""
    if source["source"] == "database":
        return pd.DataFrame(session_records(source, child_id), columns=F1_COLUMNS)
    sessions = source["sessions"]
    return sessions[sessions["child_id"].astype(str) == child_id].reset_index(drop=True)


def child_ids(sessions):
    return sorted(sessions["child_id"].astype(str).unique())


# --- Function 1: Emotional Pattern Clustering ----------------------------------------
#
# Only the trained model is ever used. If it cannot be loaded there is no
# fallback: callers get ModelUnavailableError and must show no pattern.

class ModelUnavailableError(RuntimeError):
    """A trained Component 4 model could not be loaded; .status says why."""

    def __init__(self, status):
        super().__init__(status["reason"])
        self.status = status


def f1_artifact_dir():
    """Where the trained Function 1 artifacts live; override with C4_F1_ARTIFACT_DIR."""
    return Path(os.environ.get("C4_F1_ARTIFACT_DIR", C4_DIR / "models"))


def _load_strictly(load):
    """Call load() with scikit-learn's version-mismatch warning turned into an
    error: unpickling a model under another sklearn version is not reliable."""
    from sklearn.exceptions import InconsistentVersionWarning

    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        return load()


def function1_status(artifact_dir=None):
    """Can the trained Function 1 model be used?
    {"available", "artifact_dir", "missing", "reason", "metadata"}."""
    artifact_dir = Path(artifact_dir or f1_artifact_dir())
    missing = [f for f in F1_ARTIFACT_FILES if not (artifact_dir / f).is_file()]
    status = {"available": False, "artifact_dir": str(artifact_dir), "missing": missing,
              "reason": None, "metadata": None}
    if missing:
        status["reason"] = f"Missing in {artifact_dir}: " + ", ".join(missing)
        return status
    try:
        import sklearn

        _, _, metadata = _load_strictly(lambda: _f1_module().load_artifacts(artifact_dir))
        trained_with = metadata.get("sklearn_version")
        if trained_with and trained_with != sklearn.__version__:
            raise RuntimeError(f"model was trained with scikit-learn {trained_with}, "
                               f"but {sklearn.__version__} is installed")
    except Exception as exc:  # unreadable pickle, missing/mismatched scikit-learn, bad JSON
        status["reason"] = f"Could not load the model files: {exc}"
        return status
    status.update(available=True, metadata=metadata)
    return status


def _run_function1(df, artifact_dir=None):
    """df must have child_id + the contract columns. Runs the trained model;
    raises ModelUnavailableError if it cannot be loaded."""
    status = function1_status(artifact_dir)
    if not status["available"]:
        raise ModelUnavailableError(status)
    f1 = _f1_module()
    sessions = f1.clean_sessions(df[[c for c in F1_COLUMNS if c in df.columns]])
    patterns, trend = f1.run_dashboard_outputs(sessions, status["artifact_dir"])
    return {"status": status, "sessions": sessions, "patterns": patterns,
            "features": f1.build_features(sessions).round(3), "trend": trend}


def _window_sessions(sessions, window_start, window_days):
    """Select the same half-open UTC window as build_emotion_trend."""
    begin = pd.Timestamp(window_start, tz="UTC")
    in_window = ((sessions["timestamp"] >= begin)
                 & (sessions["timestamp"] < begin + pd.Timedelta(days=window_days)))
    return sessions[in_window]


def emotional_pattern_report(sessions, child_id, artifact_dir=None):
    """Everything the Emotional Pattern page shows for one child.

    sessions: usually just this child's (see sessions_for_child()); the
    2-week trend windows then start at the child's first session.

    Raises ModelUnavailableError if the trained model cannot be loaded --
    checked first, so no result of any kind is produced without it.
    With fewer than MIN_SESSIONS_FOR_PATTERN sessions the model is not run:
    enough_data is False and every pattern field is None / empty.
    Otherwise current_pattern is the latest window with enough sessions
    (falling back to the overall pattern); timeline lists only windows that
    have a pattern.
    """
    status = function1_status(artifact_dir)
    if not status["available"]:
        raise ModelUnavailableError(status)

    f1 = _f1_module()
    metadata = status["metadata"]
    child_rows = sessions.loc[sessions["child_id"].astype(str) == child_id,
                             [c for c in F1_COLUMNS if c in sessions.columns]]
    child_rows = f1.clean_sessions(child_rows)
    n_sessions = len(child_rows)
    if n_sessions < MIN_SESSIONS_FOR_PATTERN:
        return {"enough_data": False, "child_id": child_id, "sessions": n_sessions,
                "min_sessions": MIN_SESSIONS_FOR_PATTERN, "status": status,
                "overall_pattern": None, "current_pattern": None, "current_since": None,
                "trend": None, "severity_change": None, "timeline": [], "features": None,
                "window_features": None, "xai": {
                    "status": "insufficient_data", "pattern": None,
                    "trend": f1.explain_emotion_trend(
                        {"trend": "not enough data", "severity_change": None, "windows": []},
                        metadata),
                }}

    run = _run_function1(child_rows, artifact_dir)
    trend = run["trend"][child_id]
    timeline = [{"date": w["window_start"], "pattern": w["pattern"], "sessions": w["sessions"]}
                for w in trend["windows"] if w["pattern"] in PATTERN_ORDER]
    overall = run["patterns"].loc[child_id, "pattern"]
    window_days = metadata["trend_settings"]["window_days"]
    child_sessions = run["sessions"][run["sessions"]["child_id"] == child_id]
    selected = (_window_sessions(child_sessions, timeline[-1]["date"], window_days)
                if timeline else child_sessions)
    earlier_features = None
    if len(timeline) > 1 and trend["severity_change"] is not None:
        earlier = _window_sessions(child_sessions, timeline[0]["date"], window_days)
        earlier_features = f1.build_features(earlier).loc[child_id].to_dict()
    explanation = f1.explain_pattern(selected, status["artifact_dir"])
    if timeline:
        start = timeline[-1]["date"]
        end = (pd.Timestamp(start) + pd.Timedelta(days=window_days - 1)).date().isoformat()
    else:
        start = selected["timestamp"].min().date().isoformat()
        end = selected["timestamp"].max().date().isoformat()
    if explanation:
        explanation["analysis_period"] = {
            "start": start, "end": end,
            "source": "latest_reliable_window" if timeline else "all_sessions",
        }
    return {
        "enough_data": True,
        "min_sessions": MIN_SESSIONS_FOR_PATTERN,
        "status": run["status"],
        "child_id": child_id,
        "sessions": int(run["patterns"].loc[child_id, "sessions"]),
        "overall_pattern": overall,
        "current_pattern": timeline[-1]["pattern"] if timeline else overall,
        "current_since": timeline[-1]["date"] if timeline else None,
        "trend": trend["trend"],
        "severity_change": trend["severity_change"],
        "timeline": timeline,
        "features": run["features"].loc[child_id].to_dict(),
        # Features behind current_pattern (the latest window); None when there is
        # no window with enough sessions and current_pattern is the overall one.
        "window_features": (f1.build_features(selected).round(3).loc[child_id].to_dict()
                            if timeline else None),
        "earlier_window_features": earlier_features,
        "xai": {"status": "available" if explanation else "unavailable", "pattern": explanation,
                "trend": f1.explain_emotion_trend(trend, metadata)},
    }


FEATURE_LABELS = {
    "p_calm": "Share of calm sessions",
    "p_defensive": "Share of defensive sessions",
    "p_distressed": "Share of distressed sessions",
    "p_unclear": "Share of unclear sessions",
    "selfreg_rate": "Share with self-regulation shown",
    "mean_turns": "Average dialogue turns",
}


_PARENT_PATTERN_GUIDANCE = {
    "Calm / reflective": "Make room for your child to share what felt manageable or enjoyable online.",
    "Defensive": "Keep the conversation low-pressure. Let your child tell their side before offering suggestions.",
    "Distressed": "Offer a quiet moment to listen and ask what kind of support would feel helpful.",
    "Withdrawn / unclear": "Offer a choice about when and how to talk, and give your child time to respond.",
}

_PARENT_TREND_ACTIONS = {
    "worsening": "Check in at the next quiet moment and offer to talk again in a few days.",
    "improving": "At your next check-in, ask what has felt easier lately and what support they want to keep.",
    "stable": "Set aside a few minutes during a regular check-in to ask how things have felt online.",
}

_PARENT_TREND_REASONS = {
    "worsening": "The recent periods shifted toward patterns that may call for more support, so we suggest checking in sooner.",
    "improving": "The recent periods shifted toward calmer patterns, so we suggest asking what has felt easier.",
    "stable": "The pattern showed little overall change across comparable periods, so a regular check-in is a good starting point.",
}

_ZERO_FEATURE_OBSERVATIONS = {
    "p_calm": "No sessions were labeled calm.",
    "p_defensive": "No sessions were labeled defensive.",
    "p_distressed": "No sessions were labeled distressed.",
    "p_unclear": "No sessions were labeled unclear.",
    "selfreg_rate": "Self-regulation was not recorded in these sessions.",
    "mean_turns": "The recorded average was zero dialogue turns.",
}

# Prompts rooted in what was actually recorded. Dialogue length alone does
# not suggest a particular kind of support.
_PARENT_FEATURE_PROMPTS = {
    "p_calm": "What felt manageable or good online lately?",
    "p_defensive": "What would you like me to understand about how that felt?",
    "p_distressed": "Was there a hard moment you’d like me to listen to?",
    "p_unclear": "Would it be easier to talk, write it down, or come back to it later?",
    "selfreg_rate": "Was there anything you tried that helped you feel more settled?",
}


def parent_guidance(report):
    """Turn existing Function 1 evidence into an optional conversation prompt."""
    xai = report.get("xai") or {}
    explanation = xai.get("pattern") or {}
    pattern = report.get("current_pattern")
    trend = report.get("trend")
    observations = []
    supporting_features = []
    prompt_feature = None
    if xai.get("status") == "available" and explanation.get("pattern") == pattern:
        for row in explanation.get("top_supporting_features") or ():
            feature = row.get("feature")
            value = row.get("observed_value")
            contribution = row.get("contribution")
            if (feature not in FEATURE_LABELS
                    or not isinstance(value, (int, float)) or not isfinite(value)
                    or not isinstance(contribution, (int, float))
                    or not isfinite(contribution) or contribution <= 0):
                continue
            formatted = f"{value:.2f}" if feature == "mean_turns" else f"{value:.1%}"
            observations.append({
                "label": FEATURE_LABELS[feature],
                "observed": _ZERO_FEATURE_OBSERVATIONS[feature] if value == 0 else formatted,
                "contribution": contribution,
            })
            supporting_features.append(row)
            if prompt_feature is None and value > 0 and feature in _PARENT_FEATURE_PROMPTS:
                prompt_feature = feature

    next_action = "At a quiet moment, ask how things have felt online and listen at your child’s pace."
    personalized = False
    question = None
    if not report.get("enough_data"):
        guidance = "There are too few recorded sessions to suggest guidance based on a pattern."
        why = "An open question gives your child room to share what matters to them."
    elif explanation.get("equal_distance"):
        guidance = "Two patterns were equally close, so use an open-ended check-in."
        why = "The sessions fit both patterns about equally well, so the suggestion leaves room for your child’s own account."
    elif pattern not in _PARENT_PATTERN_GUIDANCE or not observations:
        guidance = "There isn’t enough supporting information to tailor guidance to this pattern."
        why = "An open-ended check-in leaves room for your child to describe their experience in their own words."
    elif trend not in _PARENT_TREND_ACTIONS:
        guidance = "There are too few comparable periods to tell how the pattern is changing. Keep the check-in open-ended."
        why = (f"The observations support the current {pattern} pattern. More comparable periods "
               "would help decide when to suggest a follow-up.")
    else:
        personalized = True
        guidance = _PARENT_PATTERN_GUIDANCE[pattern]
        next_action = _PARENT_TREND_ACTIONS[trend]
        why = (f"The recorded observations helped the model match the {pattern} pattern, "
               f"which guides the way we suggest starting the conversation. {_PARENT_TREND_REASONS[trend]}")
        if prompt_feature:
            question = _PARENT_FEATURE_PROMPTS[prompt_feature]
            next_action += f' You could ask “{question}”'
            label = FEATURE_LABELS[prompt_feature].lower()
            why += f" The optional question draws on the recorded {label}."
    return {"observations": observations, "guidance": guidance, "next_action": next_action,
            "why": why, "personalized": personalized, "question": question,
            "supporting_features": supporting_features}


def features_table(columns):
    """{column header: feature dict} -> readable table, one value column per entry."""
    names = list(next(iter(columns.values())))
    return pd.DataFrame({"Feature": [FEATURE_LABELS.get(k, k) for k in names],
                         **{header: [f[k] for k in names] for header, f in columns.items()}})


def pattern_features_table(report):
    """The "Why this pattern?" table: the latest 2-week window (behind the badge)
    next to all sessions (behind the overall pattern), each header naming its pattern."""
    columns = {}
    if report["window_features"] is not None:
        columns[f"Latest 2-week window: {report['current_pattern']}"] = report["window_features"]
    columns[f"All sessions: {report['overall_pattern']}"] = report["features"]
    return features_table(columns)


# --- Function 2: Behavioral Anomaly Detection ----------------------------------------
#
# Only the saved Step 3 model is used: One-Class SVM on the 27 daily features
# (Set A). The experimental Step 4A detectors are research outputs and are
# never loaded here. If the model cannot be loaded or its files disagree,
# callers get ModelUnavailableError and must show no prediction.
#
# Data: components 1 and 2 have no database storage yet (db/comp1.py and
# db/comp2.py are placeholders), so rows come from an uploaded daily-feature
# CSV or the bundled SYNTHETIC dataset. Synthetic ground-truth labels are
# dropped on load and never shown.

F2_PACKAGE = "c4_component4_src"          # unique name: never clashes with another `src`
F2_ARTIFACT_FILES = ("behavioral_anomaly_pipeline.pkl", "behavioral_anomaly_metadata.json")
F2_EXPECTED_MODEL = {"algorithm": "one_class_svm", "feature_set": "A_daily", "n_features": 27}
F2_DEMO_DATA = C4_DIR / "data" / "behavioral_daily.csv"
F2_CONTEXT_DAYS = 14                      # the child's own previous days shown for context
F2_TOP_FEATURES = 5
F2_COVERAGE_COLUMNS = ("screen_monitor_observed", "language_monitor_observed")


def _c4_package():
    """component4_profiling_xai/src as a package under a unique name, so its
    relative imports work. (Loading single files, as for Function 1, fails for
    behavioral_anomaly.py: "attempted relative import with no known parent
    package".) Registered once in sys.modules; `src` itself is never imported."""
    if F2_PACKAGE not in sys.modules:
        src = C4_DIR / "src"
        spec = importlib.util.spec_from_file_location(
            F2_PACKAGE, src / "__init__.py", submodule_search_locations=[str(src)])
        package = importlib.util.module_from_spec(spec)
        sys.modules[F2_PACKAGE] = package
        try:
            spec.loader.exec_module(package)
        except Exception:
            del sys.modules[F2_PACKAGE]
            raise
    return sys.modules[F2_PACKAGE]


def _f2_module():
    _c4_package()
    return importlib.import_module(f"{F2_PACKAGE}.behavioral_anomaly")


def _urgent_module():
    _c4_package()
    return importlib.import_module(f"{F2_PACKAGE}.urgent_alerts")


def _behavioral_data_module():
    _c4_package()
    return importlib.import_module(f"{F2_PACKAGE}.behavioral_dataset")


def f2_artifact_dir():
    """Where the trained Function 2 artifacts live; override with C4_F2_ARTIFACT_DIR."""
    return Path(os.environ.get("C4_F2_ARTIFACT_DIR", C4_DIR / "models"))


def function2_status(artifact_dir=None):
    """Can the saved Step 3 Function 2 model be used?
    {"available", "artifact_dir", "missing", "reason", "metadata", "pipeline"}."""
    artifact_dir = Path(artifact_dir or f2_artifact_dir())
    missing = [f for f in F2_ARTIFACT_FILES if not (artifact_dir / f).is_file()]
    status = {"available": False, "artifact_dir": str(artifact_dir), "missing": missing,
              "reason": None, "metadata": None, "pipeline": None}
    if missing:
        status["reason"] = f"Missing in {artifact_dir}: " + ", ".join(missing)
        return status
    try:
        import sklearn

        f2 = _f2_module()
        pipeline, metadata = _load_strictly(lambda: f2.load_artifacts(artifact_dir))
        trained_with = metadata.get("sklearn_version")
        if trained_with and trained_with != sklearn.__version__:
            raise RuntimeError(f"model was trained with scikit-learn {trained_with}, "
                               f"but {sklearn.__version__} is installed")
        for key, expected in F2_EXPECTED_MODEL.items():
            if metadata.get(key) != expected:
                raise RuntimeError(f"expected the Step 3 model ({key}={expected!r}), "
                                   f"found {key}={metadata.get(key)!r}")
        f2.validate_artifacts(pipeline, metadata, expected_features=f2.FEATURE_SET_A)
    except Exception as exc:  # unreadable pickle, wrong sklearn, wrong or mismatched files
        status["reason"] = f"Could not load the model files: {exc}"
        return status
    status.update(available=True, metadata=metadata, pipeline=pipeline)
    return status


F2_FEATURE_LABELS = {
    "screen_incidents": "Screen: flagged incidents",
    "screen_flagged_frames": "Screen: flagged frames",
    "screen_flagged_seconds": "Screen: flagged seconds",
    "screen_max_confidence": "Screen: highest detection confidence",
    "screen_mean_confidence": "Screen: average detection confidence",
    "screen_night_incidents": "Screen: incidents at night (22:00-06:00)",
    "screen_blocked_incidents": "Screen: blocked incidents",
    "screen_escalated_incidents": "Screen: escalated incidents",
    "screen_dismissed_incidents": "Screen: incidents dismissed by the child",
    "language_flags": "Language: flags (all categories)",
    "language_threat_flags": "Language: threat flags",
    "language_hate_identity_flags": "Language: identity-hate flags",
    "language_bullying_flags": "Language: bullying flags",
    "language_self_harm_flags": "Language: self-harm flags",
    "language_grooming_flags": "Language: grooming flags",
    "language_profanity_flags": "Language: profanity flags",
    "language_urgent_flags": "Language: urgent flags",
    "language_block_rung_flags": "Language: flags at block level",
    "language_max_risk": "Language: highest risk score",
    "language_mean_risk": "Language: average risk score",
    "language_night_flags": "Language: flags at night (22:00-06:00)",
    "language_audio_flags": "Language: flags from audio",
    "language_distinct_apps": "Language: different apps flagged",
    "language_distinct_app_categories": "Language: different app types flagged",
    "total_risk_events": "All risk events (screen + language)",
    "night_risk_events": "All risk events at night",
    "is_weekend": "Weekend day (1 = yes)",
}

def _clean_daily(df, what):
    """Validate daily keys, model features, coverage and recorded safety counters.

    Other columns, including synthetic labels, are dropped.
    """
    data = _behavioral_data_module()
    features = data.DAILY_MODEL_FEATURES
    urgent_cols = list(_urgent_module().URGENT_RULE_COLUMNS)
    from component4_profiling_xai.src.behavioral_adaptive_profile import OPTIONAL_CONCERN_COLUMNS
    missing = [c for c in ["child_id", "date"] + features if c not in df.columns]
    if missing:
        raise ValueError(f"{what} is missing required columns: {', '.join(missing)}")
    keep = (["child_id", "date"] + features + [c for c in urgent_cols if c not in features]
            + list(data.COVERAGE_COLUMNS) + list(OPTIONAL_CONCERN_COLUMNS))
    out = df[[c for c in keep if c in df.columns]].copy()
    if out["child_id"].isna().any():
        raise ValueError(f"{what} has rows without a child_id")
    out["child_id"] = out["child_id"].astype(str).str.strip()
    if (out["child_id"] == "").any():
        raise ValueError(f"{what} has rows without a child_id")
    dates = pd.to_datetime(out["date"].astype(str), errors="coerce", format="%Y-%m-%d")
    if dates.isna().any():
        bad = out.loc[dates.isna(), "date"].astype(str).head(3).tolist()
        raise ValueError(f"{what} has dates that are not YYYY-MM-DD: {bad}")
    out["date"] = dates.dt.date
    if out.duplicated(["child_id", "date"]).any():
        raise ValueError(f"{what} has more than one row for the same child and date")

    try:
        out[features] = data.daily_feature_values(out, features)
        for col in data.COVERAGE_COLUMNS:
            if col in out:
                out[col] = data.daily_numeric(out[col], indicator=True)
        for col in urgent_cols:
            if col not in features:
                out[col] = data.daily_numeric(out[col], count=True) if col in out else float("nan")
        for col in OPTIONAL_CONCERN_COLUMNS:
            if col in out:
                # An unusable optional annotation is unavailable; it cannot change model inputs.
                numeric = pd.to_numeric(out[col], errors="coerce")
                out[col] = numeric.where(numeric.ge(0) & numeric.mod(1).eq(0))
    except ValueError as exc:
        raise ValueError(f"{what}: {exc}") from exc
    return out.sort_values(["child_id", "date"]).reset_index(drop=True)


def load_daily_csv(file):
    """A daily-feature CSV (the columns of behavioral_daily.csv): child_id, date
    (YYYY-MM-DD local day) and the 27 model features. Extra columns, synthetic
    labels included, are dropped as soon as the file is read."""
    return _clean_daily(pd.read_csv(file, keep_default_na=False, na_values=[""]), "The CSV")


def load_daily_sqlite(filename, child_id, *, start_date=None, through=None):
    """Load one child's test daily features, with optional inclusive local dates.

    Omit start_date to retain all prior history for an assessment through a
    given day. Unknown child IDs and empty ranges return an empty frame.
    """
    if not isinstance(child_id, str) or not child_id.strip():
        raise ValueError("child_id must be a non-empty string")
    for bound in (start_date, through):
        if bound is not None and type(bound) is not date:
            raise ValueError("SQLite date bounds must be datetime.date values")
    if start_date is not None and through is not None and start_date > through:
        raise ValueError("start_date must be on or before through")

    path = Path(filename).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)

    query = "SELECT * FROM test_c4_daily_features WHERE child_id = ?"
    parameters = [child_id.strip()]
    if start_date is not None:
        query += " AND date >= ?"
        parameters.append(start_date.isoformat())
    if through is not None:
        query += " AND date <= ?"
        parameters.append(through.isoformat())

    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            rows = db.execute(query, parameters)
            columns = [column[0] for column in rows.description]
            daily = pd.DataFrame.from_records(rows.fetchall(), columns=columns)
    except sqlite3.DatabaseError as exc:
        raise ValueError("Could not read test_c4_daily_features from SQLite") from exc

    missing = [column for column in F2_COVERAGE_COLUMNS if column not in daily.columns]
    if missing:
        raise ValueError(f"The SQLite table is missing coverage columns: {', '.join(missing)}")
    return _clean_daily(daily, "The SQLite table")


def configure_sqlite_test_sessions(filename):
    """Bind the existing Function 01 retrieval service for a test-mode launch."""
    path = Path(filename).resolve(strict=True)
    url = URL.create("sqlite", database=path.as_uri(), query={"mode": "ro", "uri": "true"})
    configure(url.render_as_string())


def sqlite_test_children(filename):
    """List children with records for both assessments in the test database."""
    path = Path(filename).resolve(strict=True)
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        daily_ids = {row[0] for row in db.execute("SELECT DISTINCT child_id FROM test_c4_daily_features")}
    return sorted(daily_ids.intersection(comp3.list_child_ids()))


@lru_cache(maxsize=2)
def _demo_daily(path, revision):
    return _clean_daily(pd.read_csv(path), f"The bundled dataset {Path(path).name}")


def behavioral_urgent_review(rows):
    """Run the existing urgent rule without loading the anomaly model."""
    rules = _urgent_module()
    numeric = _behavioral_data_module().daily_numeric
    evidence = rows.reindex(columns=list(rules.URGENT_RULE_COLUMNS)).apply(numeric, count=True)
    # Recorded positive counters remain rule evidence even if monitoring was incomplete.
    alerts = rules.urgent_alerts(rows[["child_id", "date"]].join(evidence))
    complete = evidence.notna().all(axis=1)
    for prefix, column in zip(("screen_", "language_"), F2_COVERAGE_COLUMNS):
        if column in rows:
            covered = numeric(rows[column], indicator=True).eq(1)
            complete &= covered
            evidence.loc[~covered, evidence.columns.str.startswith(prefix)] = float("nan")
    return alerts, evidence.notna().any(axis=1), complete


def behavioral_observed_days(rows):
    """Identify days with at least one observed activity input."""
    features = [name for name in _f2_module().FEATURE_SET_A if name != "is_weekend"]
    observed = rows.reindex(columns=features).notna()
    for prefix, column in zip(("screen_", "language_"), F2_COVERAGE_COLUMNS):
        if column in rows:
            observed.loc[~rows[column].eq(1), observed.columns.str.startswith(prefix)] = False
    covered = rows.reindex(columns=F2_COVERAGE_COLUMNS)
    if any(column in rows for column in F2_COVERAGE_COLUMNS):
        observed.loc[~covered.eq(1).any(axis=1), :] = False
    return observed.any(axis=1)


def behavioral_daily_source(uploaded_csv=None):
    """Function 2's daily rows: an uploaded daily-feature CSV, else the bundled
    synthetic dataset. {"source": "upload" | "demo", "daily", "child_ids"}."""
    if uploaded_csv is not None:
        daily, source = load_daily_csv(uploaded_csv), "upload"
    else:
        stat = F2_DEMO_DATA.stat()
        revision = (stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size, stat.st_ino)
        daily = _demo_daily(str(F2_DEMO_DATA), revision).copy()
        source = "demo"
    return {"source": source, "daily": daily, "child_ids": child_ids(daily)}


def behavioral_external_source(filename):
    """Read and identify the exact local file snapshot used for assessment."""
    path = Path(filename).expanduser().resolve()
    contents = path.read_bytes()
    source = behavioral_daily_source(BytesIO(contents))
    source["identity"] = sha256(os.fsencode(path)).hexdigest()
    source["revision"] = sha256(contents).digest()
    return source


def weekly_summary(table):
    """Monday-to-Sunday weeks from a behavioral_report daily table."""
    week = pd.to_datetime(table["date"]).dt.to_period("W-SUN").dt.start_time.dt.date
    weeks = table.assign(week_start=week).groupby("week_start").agg(
        days=("date", "size"), unusual_days=("unusual", "sum"), urgent_days=("urgent", "sum"),
        highest_score=("anomaly_score", "max"), mean_score=("anomaly_score", "mean"))
    weeks[["unusual_days", "urgent_days"]] = weeks[["unusual_days", "urgent_days"]].astype(int)
    weeks["partial_week"] = weeks["days"] < 7
    return weeks.reset_index()


def _day_explanation(f2, pipeline, X, i):
    """Top observed deviations for row i, plus the child's own previous days."""
    table = f2.explain_day(pipeline, X.iloc[[i]], top_n=F2_TOP_FEATURES)
    previous = X.iloc[max(0, i - F2_CONTEXT_DAYS):i]
    table["child_recent_median"] = [previous[f].median() if len(previous) else float("nan")
                                    for f in table["feature"]]
    table.insert(0, "label", [F2_FEATURE_LABELS.get(f, f) for f in table["feature"]])
    return table


def _behavioral_child_rows(daily, child_id):
    rows = daily[daily["child_id"].astype(str) == str(child_id)].sort_values("date")
    if rows.empty:
        raise ValueError(f"No daily rows for child {child_id}")
    return rows.reset_index(drop=True)


def _behavioral_urgent(rows):
    rules = _urgent_module()
    counts = rows.reindex(columns=["child_id", "date", *rules.URGENT_RULE_COLUMNS])
    alerts = rules.urgent_alerts(counts)
    hits = alerts["is_urgent"]
    incomplete = counts[list(rules.URGENT_RULE_COLUMNS)].isna().any(axis=None)
    data = _behavioral_data_module()
    for col in data.COVERAGE_COLUMNS:
        if col in rows:
            incomplete = incomplete or bool(data.daily_numeric(rows[col], indicator=True).ne(1).any())
    return hits, alerts.loc[hits, ["date", "reasons"]].reset_index(drop=True), incomplete


def behavioral_urgent_report(daily, child_id):
    """Evaluate recorded urgent signals without loading an anomaly model."""
    _, alerts, incomplete = _behavioral_urgent(_behavioral_child_rows(daily, child_id))
    return {"urgent": alerts, "urgent_incomplete": incomplete}


@dataclass(frozen=True)
class EnhancedBehavioralAssessment:
    rows: pd.DataFrame
    status: str
    urgent_review: tuple | None
    history: pd.DataFrame | None = None
    matrix: pd.DataFrame | None = None
    details: pd.DataFrame | None = None
    bundle: dict | None = None


def enhanced_bundle_bytes():
    """Read the deployed bundle. Its bytes identify the exact model and configuration."""
    try:
        from component4_profiling_xai.src.behavioral_profile import BUNDLE

        return BUNDLE.read_bytes()
    except (ImportError, OSError) as error:
        log_assessment_failure("behavioral", "deployed model loading", error)
        return None


@lru_cache(maxsize=2)
def _load_enhanced_bundle(contents):
    import joblib
    import sklearn

    bundle = joblib.load(BytesIO(contents))
    if bundle["sklearn_version"] != sklearn.__version__:
        raise ValueError("The detector needs the scikit-learn version recorded during training.")
    return bundle


def enhanced_behavioral_assessment(daily, child, through, bundle_bytes):
    """Assess validated fictional daily records through an inclusive cutoff."""
    from pickle import UnpicklingError

    rows = daily.loc[daily["child_id"].eq(child) & daily["date"].le(through)]
    rows = rows.sort_values("date").reset_index(drop=True)
    if rows.empty:
        return EnhancedBehavioralAssessment(rows, "missing_records", None)
    try:
        urgent = behavioral_urgent_review(rows)
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        log_assessment_failure("safety", "urgent rule review", error)
        urgent = None

    bundle = None
    if bundle_bytes is not None:
        try:
            bundle = _load_enhanced_bundle(bundle_bytes)
        except (EOFError, ImportError, KeyError, OSError, TypeError, ValueError, UnpicklingError) as error:
            log_assessment_failure("behavioral", "deployed model loading", error)

    matrix = details = None
    try:
        from component4_profiling_xai.src.behavioral_profile import ProfileConfig, profiles, score_history

        config = ProfileConfig(**bundle["profile"]) if bundle is not None else ProfileConfig()
        matrix, details = profiles(rows, config)
        if bundle is not None:
            history = score_history(rows, matrix, bundle)
            return EnhancedBehavioralAssessment(
                rows, "available", urgent, history=history, matrix=matrix, details=details, bundle=bundle,
            )
    except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError, FloatingPointError) as error:
        log_assessment_failure("behavioral", "enhanced activity assessment", error)
        return EnhancedBehavioralAssessment(rows, "failed", urgent, matrix=matrix, details=details)
    return EnhancedBehavioralAssessment(rows, "model_unavailable", urgent, matrix=matrix, details=details)


def behavioral_report(daily, child_id, artifact_dir=None):
    """Everything the Behavioral Anomaly page shows for one child.

    daily: rows from behavioral_daily_source(). Raises ModelUnavailableError if
    the saved model cannot be used. The urgent-only report does not depend on
    model availability. Synthetic labels are never read.

    Returns {"child_id", "status", "threshold", "daily" (date, label,
    anomaly_score, threshold, margin, unusual, imputed, urgent), "weekly",
    "explanations" {date: table} for unusual days, "urgent" (urgent days with
    reasons), "latest" (the last daily row)}.
    """
    status = function2_status(artifact_dir)
    if not status["available"]:
        raise ModelUnavailableError(status)
    f2, pipeline, metadata = _f2_module(), status["pipeline"], status["metadata"]
    rows = _behavioral_child_rows(daily, child_id)

    X = f2.feature_matrix(rows, metadata["features"])
    scores, observed = f2.score_observed_days(pipeline, rows, X)
    threshold = float(metadata["threshold"])
    urgent, urgent_days, incomplete = _behavioral_urgent(rows)
    flags = pd.array(scores > threshold, dtype="boolean")
    flags[~observed.to_numpy()] = pd.NA
    table = pd.DataFrame({
        "date": rows["date"].to_numpy(),
        "anomaly_score": scores,
        "threshold": threshold,
        "margin": scores - threshold,
        "unusual": flags,
        "imputed": (observed & X.isna().any(axis=1)).to_numpy(),
        "urgent": urgent.to_numpy(),
    })
    table.insert(1, "label", table["unusual"].map(
        {True: "Unusual", False: "Normal"}).fillna("Insufficient data"))

    explanations = {table.at[i, "date"]: _day_explanation(f2, pipeline, X, i)
                    for i in table.index[table["unusual"]]}
    return {"child_id": str(child_id), "status": status, "threshold": threshold,
            "daily": table, "weekly": weekly_summary(table), "explanations": explanations,
            "urgent": urgent_days, "urgent_incomplete": incomplete, "latest": table.iloc[-1].to_dict()}


F2_RESEARCH_SHA256 = (
    "25634fbafabd133495bc66b9ced5921f27ddaac222902d72f38a5fe1515774b7",
    "3f5f0fa72eb5ac1cb19644c36d9a96e063a4aa2855515028c97293b406f375a4",
    "2b353eab1b715900458ddfb973e665c8206370b564f15f3b2fdbd307dbd32563",
)


def research_shap_enabled():
    return os.environ.get("C4_F2_RESEARCH_SHAP") == "1"


def research_shap_context(source):
    """Verify the active files even on a rerun that would reuse a result."""
    if not research_shap_enabled():
        raise ValueError("The preview requires research mode and the bundled synthetic data.")
    return _verified_shap_context(source)


def _verified_shap_context(source):
    if source.get("source") != "demo":
        raise ValueError("The preview requires the bundled synthetic data.")
    artifact_dir = f2_artifact_dir().resolve()
    dataset = F2_DEMO_DATA.resolve()
    files = [*(artifact_dir / name for name in F2_ARTIFACT_FILES), dataset]
    fingerprints = tuple(sha256(file.read_bytes()).hexdigest() for file in files)
    if fingerprints != F2_RESEARCH_SHA256:
        raise ValueError("The active model, metadata, and synthetic dataset must match the frozen files.")
    return artifact_dir, dataset, fingerprints


@lru_cache(maxsize=2)
def _research_shap_resources(artifact_dir, dataset, fingerprints):
    raw = dataset.read_bytes()
    if sha256(raw).hexdigest() != fingerprints[-1]:
        raise ValueError("The bundled synthetic data changed during loading.")
    _c4_package()
    shap_module = importlib.import_module(f"{F2_PACKAGE}.behavioral_shap")
    reliability = importlib.import_module(f"{F2_PACKAGE}.behavioral_shap_reliability")
    daily = pd.read_csv(BytesIO(raw))
    explainer = shap_module.BehavioralShap(artifact_dir)
    if tuple(sha256((artifact_dir / name).read_bytes()).hexdigest()
             for name in F2_ARTIFACT_FILES) != fingerprints[:2]:
        raise ValueError("The frozen model files changed during loading.")
    gate = reliability.ReliabilityGate(explainer, daily)
    return gate, _clean_daily(daily, "The verified synthetic dataset")


def _verified_shap_decision(source, child, day, context):
    gate, daily = _research_shap_resources(*context)
    if not daily.equals(source["daily"]):
        raise ValueError("The preview accepts only unmodified bundled synthetic rows.")
    row = daily.loc[daily["child_id"].eq(child) & daily["date"].eq(day)]
    if len(row) != 1:
        raise ValueError("Select one day from the bundled synthetic records.")
    # review calculates exact group-aware explanations only for flagged,
    # assessable rows. Reuse its original reference vectors for display.
    return gate, gate.review(row)


def research_shap_report(source, child, day):
    """Return research diagnostics for one verified synthetic child-day."""
    gate, decision = _verified_shap_decision(source, child, day, research_shap_context(source))
    vectors = decision.diagnostics.get("full_groups", [])
    references = [
        {"size": len(background.values), "seed": background.seed, "groups": groups}
        for background, groups in zip(gate.references[:len(vectors)], vectors, strict=True)
    ]
    return {
        "score": decision.score,
        "threshold": gate.explainer.metadata["threshold"],
        "flag": decision.is_flagged,
        "status": decision.status.value,
        "reasons": decision.reasons,
        "neutral_text": decision.text if decision.status.value == "uncertain" else None,
        "references": references,
    }


def parent_xai_demo_enabled(server_address):
    return (os.environ.get("C4_F2_PARENT_XAI_DEMO") == "1"
            and server_address in ("127.0.0.1", "::1"))


def parent_xai_demo_context(source, server_address):
    if not parent_xai_demo_enabled(server_address):
        raise ValueError("The parent demo requires explicit loopback-only opt-in.")
    return _verified_shap_context(source)


_PARENT_ACTIVITY_FACTORS = {
    "screen-related recorded activity": "Your child's recorded screen-related activity",
    "language-related recorded signals": "Your child's recorded language-related activity",
    "weekday or weekend context": "Whether the activity was recorded on a weekday or weekend",
}


def parent_activity_update(source, child, day, server_address):
    """Expose only plain-language wording from a verified synthetic decision."""
    context = parent_xai_demo_context(source, server_address)
    _, decision = _verified_shap_decision(source, child, day, context)
    status = decision.status.value
    if status == "insufficient_data":
        return "There isn't enough recorded activity to assess today's pattern."
    if status == "not_flagged":
        return "No unusual activity pattern was detected in the available recorded data."
    if status == "uncertain" and decision.is_flagged and decision.text:
        return decision.text
    if status == "reliable" and decision.is_flagged and not decision.reasons:
        leader = decision.diagnostics.get("stability", {}).get("leader")
        factor = _PARENT_ACTIVITY_FACTORS.get(leader)
        if factor:
            return f"We noticed an unusual activity pattern. {factor} contributed most to this pattern."
    return None


def explanation_table(explanation):
    """One day's explanation as a readable table for the page."""
    return pd.DataFrame({
        "Feature": explanation["label"],
        "Observed": explanation["observed"].round(3),
        "Typical normal training day": explanation["typical"].round(3),
        f"Child's previous {F2_CONTEXT_DAYS}-day median": explanation["child_recent_median"].round(3),
        "Difference (standard deviations)": explanation["z"].round(2),
        "Direction": explanation["direction"],
    })


def model_card(metadata):
    """The page's "About this model" rows, read from the saved metadata."""
    test = metadata.get("test", {})
    return {
        "Algorithm": "One-Class SVM (RBF kernel)",
        "Parameters": ", ".join(f"{k}={v}" for k, v in metadata["params"].items()),
        "Features": f"{metadata['n_features']} daily features (screen, language, combined, weekend)",
        "Preprocessing": "median imputation, then standardisation (fitted on normal training days)",
        "Decision threshold": (f"score > {metadata['threshold']:.4f} (the "
                               f"{metadata['threshold_quantile']:.0%} quantile of normal training days)"),
        "Trained on": f"{metadata['trained_on']} (synthetic), scikit-learn {metadata['sklearn_version']}",
        "Synthetic test result": (f"precision {test.get('precision', float('nan')):.3f}, "
                                  f"recall {test.get('recall', float('nan')):.3f}, "
                                  f"F1 {test.get('f1', float('nan')):.3f}"),
    }
