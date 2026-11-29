"""Focused protocol, data separation, statistics, and production tests."""
import pandas as pd
import pytest
from scipy.stats import beta
from threadpoolctl import threadpool_limits

from component4_profiling_xai.experiments.function01_step09 import evaluate as e
from ui import emotional_evidence


@pytest.fixture(scope="module", autouse=True)
def threads():
    with threadpool_limits(limits=1):
        yield


def test_frozen_lock_and_metadata():
    lock = e.load_lock()
    assert lock["config"]["children"] == 480
    assert len(lock["source_sha256"]) >= 20


def test_fresh_cohort_disjoint_and_deterministic():
    lock = e.load_lock()
    fresh, reference = e.data.generate("step09", 10, e.CFG["seed"], lock["generator"])
    repeat, ref_repeat = e.data.generate("step09", 10, e.CFG["seed"], lock["generator"])
    past, ref_past = e.data.generate("past", 10, 202612072, lock["generator"])
    pd.testing.assert_frame_equal(fresh,repeat)
    pd.testing.assert_frame_equal(reference,ref_repeat)
    assert set(reference.child_id).isdisjoint(ref_past.child_id)
    assert e.history_hashes(fresh).isdisjoint(e.history_hashes(past))
    assert set(e.data.model_input(fresh))==set(e.f1.REQUIRED_COLUMNS)


def test_chronology_requires_event_and_arrival_before_cutoff():
    cutoff=e.data.START+pd.Timedelta(days=56)
    earlier=cutoff-pd.Timedelta(days=1)
    later=cutoff+pd.Timedelta(days=1)
    input_rows=pd.DataFrame({"timestamp":[earlier,earlier,cutoff,later],
                             "arrival":[earlier,cutoff,cutoff,later]})
    assert e.data.available(input_rows,cutoff).index.tolist()==[0]


def test_production_replay_rubric_and_reconstruction():
    lock=e.load_lock()
    rows=dict(e.runtime.workloads(8401))["specific"]
    report,view,scope,_=emotional_evidence.parent_report(rows,e.runtime.CHILD)
    snapshot=e.independent_snapshot(report,e.f1.clean_sessions(rows),pd.Timestamp("2026-01-06",tz="UTC"))
    reference=e.old.reference_judgment(snapshot,e.f1.load_artifacts())
    assert view==e.prior.view(snapshot,"E3-M",e.old.Rule(**lock["E3"]))
    assert scope==snapshot["scope"]
    assert reference["fidelity"] and reference["model_parity"] and reference["strong_evidence"]
    assessed=e.old.audit(snapshot,view,reference)
    assert assessed["supported_explanation"] and not assessed["unsupported"]
    zero=e.old.audit(snapshot,e.old.validate(snapshot,e.old.Rule("E1")),reference)
    assert zero["supported_available"] and not zero["supported_explanation"]


def test_zero_event_uncertainty_uses_children():
    alpha=e.CFG["familywise_alpha"]/e.CFG["primary_comparisons"]
    assert 1-alpha**(1/480)==pytest.approx(beta.ppf(1-alpha,1,480),abs=1e-14)
    assert 1-alpha**(1/480) > 1-alpha**(1/1440)
