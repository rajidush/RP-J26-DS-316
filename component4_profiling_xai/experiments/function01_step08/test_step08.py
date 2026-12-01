"""Focused equivalence tests on independent synthetic histories."""
import copy
from unittest.mock import patch

import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from component4_profiling_xai.experiments.function01_step08 import benchmark as b, evaluate as e


@pytest.fixture(scope="module", autouse=True)
def numerical_threads():
    with threadpool_limits(limits=1):
        yield


@pytest.fixture(scope="module")
def cases():
    return dict(b.workloads(8401))


@pytest.mark.parametrize("name", ["dense-3", "dense-4", "duration-100", "gap", "fallback",
                                 "empty", "specific", "source", "sparse", "duplicate",
                                 "bad-time", "bad-turn", "bad-label", "bad-flag", "conflict",
                                 "extreme-turn"])
@pytest.mark.parametrize("arm", ["O1", "O7"])
def test_full_report_equivalence(cases, name, arm):
    if name == "empty" and arm == "O7":
        assert e.result(arm, cases[name]) == e.result("O0", cases[name])
        with pytest.raises(AssertionError, match="dtype"):
            e.verify_pair(arm, cases[name], name)
    else:
        e.verify_pair(arm, cases[name], name)


@pytest.mark.parametrize("offset", [0.0, 1e-13, 1e-7, -1e-7])
def test_exact_and_near_centroid_boundaries(cases, offset):
    rows = b.f1.clean_sessions(cases["specific"])
    model, scaler, metadata = b.BASE_LOADER()
    boundary_model = copy.deepcopy(model)
    vector = scaler.transform(b.BASE_FEATURES(rows))[0]
    boundary_model.cluster_centers_[:] = vector + 8
    boundary_model.cluster_centers_[0] = vector
    boundary_model.cluster_centers_[1] = vector
    boundary_model.cluster_centers_[0, 0] -= 1
    boundary_model.cluster_centers_[1, 0] += 1 + offset
    artifacts = (boundary_model, scaler, metadata)
    with patch.object(b, "BASE_LOADER", return_value=artifacts), \
         patch.object(b.f1, "load_artifacts", return_value=artifacts):
        for arm in ("O1", "O2", "O7"):
            e.verify_pair(arm, rows, "boundary")
        output = e.result("O0", rows)[0]["xai"]["pattern"]
    assert output["equal_distance"] == (abs(offset) <= 1e-13)


def test_request_local_artifacts_are_reloaded(cases):
    with patch.object(b, "BASE_LOADER", wraps=b.BASE_LOADER) as disk_reads:
        first = e.run_report("O1", cases["specific"])
        second = e.run_report("O1", cases["specific"])
    assert first == second
    assert disk_reads.call_count == 2


def test_request_isolation_and_offline(cases):
    rows = cases["gap"]
    joined = pd.concat([rows, cases["source"].assign(child_id="other")])
    cutoff = pd.Timestamp("2027-01-01", tz="UTC")
    assert b.offline(lambda: e.run_report("O1", joined, cutoff=cutoff)) == e.result(
        "O0", rows, cutoff=cutoff)
    assert e.result("O1", joined, child="other") == e.result(
        "O0", cases["source"].assign(child_id="other"), child="other")
