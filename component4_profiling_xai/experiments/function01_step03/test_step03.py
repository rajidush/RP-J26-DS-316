import json

import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from component4_profiling_xai.experiments.function01_step02 import run as baseline
from component4_profiling_xai.experiments.function01_step03 import models, run


@pytest.fixture
def frame():
    rng = np.random.default_rng(42)
    shares = rng.multinomial(8, [.25] * 4, size=24) / 8
    rows = pd.DataFrame(np.column_stack([shares, rng.random((24, 2)) + [0, 2]]),
                        columns=models.FEATURES)
    return rows.assign(n=8, child_id=np.repeat(["a", "b", "c"], [4, 8, 12]))


@pytest.mark.parametrize("rep", models.COLUMNS)
def test_exact_repeatable_fit_and_score(frame, rep):
    first = models.fit(frame, rep, "window", 42, .5)
    second = models.fit(frame, rep, "window", 42, .5)
    for a, b in zip(first.score(frame), second.score(frame)):
        np.testing.assert_array_equal(a, b)
    assert first.score(frame)[-1].max() <= 1e-12
    assert len(models.COLUMNS[rep]) == first.model.n_features_in_


def test_feature_removal_and_compositional_zeros(frame):
    changed = frame.assign(mean_turns=7, selfreg_rate=0)
    np.testing.assert_array_equal(models.represent(frame, "shares", .5),
                                  models.represent(changed, "shares", .5))
    np.testing.assert_array_equal(models.represent(frame, "no_turns", .5),
                                  models.represent(frame.assign(mean_turns=99), "no_turns", .5))
    np.testing.assert_array_equal(models.represent(frame, "no_flag", .5),
                                  models.represent(frame.assign(selfreg_rate=0), "no_flag", .5))
    assert np.isfinite(models.represent(frame.assign(p_calm=0), "ilr", .5)).all()


def test_child_equal_weight_and_scaling(frame):
    w = models.child_weights(frame)
    np.testing.assert_allclose(pd.Series(w).groupby(frame.child_id).sum(), np.ones(3))
    candidate = models.fit(frame, "balanced", "window", 42, .5)
    target = np.average(frame[models.FEATURES], weights=w, axis=0)
    np.testing.assert_allclose(candidate.scaler.mean_, target)
    candidate.score(frame.assign(mean_turns=5))
    np.testing.assert_allclose(candidate.scaler.mean_, target)
    assert sum(candidate.weights[:4] ** 2) == pytest.approx(sum(candidate.weights[4:] ** 2))


def test_alignment_on_anchor_only(frame):
    candidate = models.fit(frame, "six", "whole", 42, .5)
    mapping = np.array([3, 1, 0, 2])
    result = models.align(candidate, frame, mapping[candidate.score(frame)[0]])
    assert result["agreement"] == 1
    np.testing.assert_array_equal(candidate.alignment, mapping)


def test_development_split_disjoint():
    refs = pd.DataFrame({"child_id": list(range(16)),
                         "generator": ["A", "B"] * 8, "scenario": "stable"})
    splits = run.folds(refs, 316)
    for train, test in splits:
        assert not set(train) & set(test)
    assert sorted(np.concatenate([j for _, j in splits])) == list(range(16))


def test_pair_selection_keeps_identical_draws_and_eligibility(frame):
    keys = pd.DataFrame({"index": [0, 0, 4, 5], "kind": "relabel", "vector": [0, -1, 1, 2]})
    clean, pair, altered = run.select_draws(keys, frame.iloc[:3], frame, {"b"}, "relabel")
    assert clean.child_id.eq("b").all()
    assert pair["index"].tolist() == [0, 1] and pair.vector.tolist() == [0, 1]
    pd.testing.assert_frame_equal(altered, frame.iloc[1:3].reset_index(drop=True))


def test_bootstrap_pair_and_fresh_lock_integrity():
    before = baseline.fingerprints()
    assert run.OUT.is_relative_to(run.HERE) and not run.OUT.is_relative_to(baseline.ARTIFACTS)
    results, _, _ = run.read_dev()
    assert before == results["manifest"]["protected_fingerprints"]
    cfg = {"bootstrap_seed": 5, "bootstrap_resamples": 5000}
    assert run.baseline.interval(pd.Series([.2, .4]), cfg)["mean"] == pytest.approx(.3)
    assert baseline.fingerprints() == before


def test_exact_and_near_tie():
    x = pd.DataFrame(np.zeros((2, 6)), columns=models.FEATURES).assign(n=4)
    x.loc[1, "p_calm"] = 1e-11
    scaler = StandardScaler(with_mean=False, with_std=False).fit(x[models.FEATURES].to_numpy())
    centers = np.zeros((4, 6))
    centers[:, 0] = [-1, 1, -3, 3]
    model = KMeans(n_clusters=4, init=centers, n_init=1).fit(centers)
    arm = models.Candidate("six", "whole", scaler, model, np.ones(6), .5, np.arange(4))
    y, alternative, margin, _, residual = arm.score(x)
    assert y[0] != alternative[0] and margin[0] == 0
    assert 0 < margin[1] < 1e-9 and residual.max() <= 1e-12

