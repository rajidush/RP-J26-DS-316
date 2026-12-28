from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest

from component4_profiling_xai.src import emotional_pattern as f1
from component4_profiling_xai.experiments.function01_step02 import benchmark as data, evaluate as ev, run


@pytest.fixture(scope="module")
def config():
    return json.loads((run.HERE / "protocol.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def cohort(config):
    return data.generate("test", 10, 123, config)


@pytest.fixture(scope="module")
def artifacts():
    return f1.load_artifacts()


def test_generation_repeatable(cohort, config):
    for expected, actual in zip(cohort, data.generate("test", 10, 123, config)):
        pd.testing.assert_frame_equal(expected, actual)


def test_child_disjoint_and_balanced(cohort, config):
    observed, references = cohort
    alternate, alternate_ref = data.generate("other", 10, 123, config)
    assert not set(references.child_id) & set(alternate_ref.child_id)
    assert not set(observed.session_id) & set(alternate.session_id)
    assert len(data.validate(observed, references, "test", config)) == len(observed)


def test_projection_excludes_reference_and_availability_fields(cohort):
    observed, references = cohort
    annotated = observed.merge(references, on="child_id")
    assert list(data.model_input(annotated)) == f1.REQUIRED_COLUMNS


@pytest.mark.parametrize("defect", ["duplicate", "label", "flag", "turns", "late_event", "missing"])
def test_invalid_observation_rejected(cohort, config, defect):
    observed, refs = cohort
    rows = observed.copy()
    if defect == "duplicate":
        rows = pd.concat([rows, rows.iloc[:1]], ignore_index=True)
    elif defect == "label":
        rows.loc[0, "emotional_state"] = "unknown"
    elif defect == "flag":
        rows["self_regulation_shown"] = rows.self_regulation_shown.astype(object)
        rows.loc[0, "self_regulation_shown"] = "true"
    elif defect == "turns":
        rows.loc[0, "dialogue_turns"] = 0
    elif defect == "late_event":
        rows.loc[0, "arrival"] = rows.loc[0, "timestamp"] - pd.Timedelta(days=1)
    else:
        rows.loc[0, "timestamp"] = pd.NaT
    with pytest.raises(ValueError):
        data.validate(rows, refs, "test", config)


def test_cutoffs_filter_event_and_arrival_independently(cohort):
    observed, _ = cohort
    cutoff = data.START + pd.Timedelta(days=28)
    expected = data.available(observed, cutoff)
    assert expected.timestamp.lt(cutoff).all() and expected.arrival.lt(cutoff).all()
    future = observed.iloc[:1].copy()
    future.loc[:, "timestamp"] = cutoff - pd.Timedelta(days=1)
    future.loc[:, "arrival"] = cutoff + pd.Timedelta(days=1)
    actual = data.available(pd.concat([observed, future]), cutoff)
    pd.testing.assert_frame_equal(actual, expected)
    assert f1.build_emotion_trend(f1.clean_sessions(data.model_input(actual))) == (
        f1.build_emotion_trend(f1.clean_sessions(data.model_input(expected)))
    )


def test_production_window_assignments_and_explanation(cohort, artifacts):
    sessions = f1.clean_sessions(data.model_input(cohort[0]))
    groups = {key: rows for key, rows in ev.window_groups(sessions, 14).items() if len(rows) >= 3}
    scored = ev.score(groups, artifacts)
    expected = {(child, item["window"] - 1): item["pattern"]
                for child, report in f1.build_emotion_trend(sessions).items()
                for item in report["windows"] if item["reliable"]}
    assert {key: artifacts[2]["cluster_names"][label] for key, label in scored.cluster.items()} == expected
    ev.parity(groups, scored, artifacts, limit=6)
    assert scored.residual.max() <= 1e-12


def test_perturbation_validity_eligibility_and_reproducibility(cohort, artifacts, config):
    sessions = f1.clean_sessions(data.model_input(cohort[0]))
    key, dense = next((key, rows) for key, rows in ev.window_groups(sessions, 14).items() if len(rows) >= 3)
    groups = {key: dense.iloc[:3]}
    clean = ev.score(groups, artifacts)
    trace = ev.perturbation_results(groups, clean, artifacts, cohort[1], 1, config)
    duplicate_run = ev.perturbation_results(groups, clean, artifacts, cohort[1], 1, config)
    pd.testing.assert_frame_equal(trace, duplicate_run)
    deleted = trace[trace.kind.eq("delete_one")]
    assert len(deleted) == 3 and deleted.altered_n.eq(2).all()
    assert not deleted.eligible.any() and deleted.flip.isna().all()
    for name, rows in ev.perturb(groups[key], np.random.default_rng(8), config):
        assert set(rows.emotional_state) <= set(f1.EMOTIONS)
        assert rows.dialogue_turns.ge(1).all()
        assert rows.self_regulation_shown.map(type).eq(bool).all()
        if name == "resample":
            assert len(rows) == 3


def test_metrics_include_undefined_and_resample_child_units(artifacts, config):
    single = pd.DataFrame([[0, 0, 0, 1, 0, 2]], columns=f1.FEATURES)
    single = single.assign(cluster=3, margin=1)
    metrics = ev.geometry(single, artifacts)
    assert metrics["silhouette"] is None and metrics["occupancy"][3] == 1
    outcomes = pd.Series([0, 1])
    first = ev.interval(outcomes, config)
    assert first == ev.interval(outcomes, config)
    assert first == {"children": 2, "mean": 0.5, "ci95": [0, 1]}


def test_perturbation_group_rates_count_multiple_true_values(config):
    trace = pd.DataFrame({
        "kind": ["delete_one"] * 4, "child_id": ["a", "a", "b", "b"],
        "window": [0, 1, 0, 1], "n": [4] * 4,
        "generator": ["A"] * 4, "scenario": ["stable"] * 4,
        "eligible": [True, True, True, False],
        "flip": pd.Series([True, True, False, None], dtype=object),
    })
    summary = run.perturbation_slices(trace, config)
    assert summary["generator/delete_one/A"]["flip"]["mean"] == 0.5
    assert summary["generator/delete_one/A"]["eligibility"] == 0.75


def test_original_metrics_and_protected_hashes(artifacts):
    original = run.fingerprints()
    # The training copy is the 6 Oct 2026 Component 3 export (754 sessions, 40 children).
    # Component 3 replaced its export on 28 Dec (PR #93), so pin the hash instead of comparing
    # with out/. Line endings are normalised because git may check the CSV out with CRLF.
    training = run.TRAINING.read_bytes().replace(b"\r\n", b"\n")
    assert sha256(training).hexdigest() == (
        "c017fbab8e1ced5a91694722eb633df1c36d18d41884536b6644d0408d290e99"
    )
    assert original["emotional_pattern_kmeans.pkl"] == (
        "2719bae7af662b91dd91cd5b954d39176ab589c13d22f04b455d6fd4c9203a82"
    )
    assert original["emotional_pattern_scaler.pkl"] == (
        "9be824fdf4d4e527ab0220d83711d14a92a4f0a67ad2efdb1420ed21876be9a7"
    )
    metrics = run.reproduce(artifacts)
    assert metrics["window"]["n"] == 147
    assert run.fingerprints() == original
