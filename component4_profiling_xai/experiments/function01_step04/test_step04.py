from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from component4_profiling_xai.experiments.function01_step02 import benchmark as data
from component4_profiling_xai.experiments.function01_step02 import run as prior
from component4_profiling_xai.experiments.function01_step04 import run
from component4_profiling_xai.experiments.function01_step04.temporal import Policy, assess, counts, distance, explanation, visible

CALM = [8, 0, 0, 0]
SHIFT = [0, 0, 8, 0]
COUNTER = [0, 8, 0, 0]
GAP = [0, 0, 0, 0]


@pytest.mark.parametrize(("history","status"), [
    ([CALM]*5, "no_clear_change"),
    ([CALM,CALM,SHIFT], "recent"),
    ([CALM,CALM,SHIFT,CALM,CALM], "temporary"),
    ([CALM,CALM,SHIFT,SHIFT], "sustained"),
    ([CALM,CALM,[6,0,2,0],[4,0,4,0],SHIFT], "sustained"),
    ([CALM,CALM,SHIFT,SHIFT,CALM,CALM,SHIFT,SHIFT], "sustained"),
    ([CALM,CALM,SHIFT,COUNTER,SHIFT,COUNTER], "ambiguous"),
    ([[4,0,4,0]]*4, "no_clear_change"),
    ([CALM,CALM,SHIFT,[1,0,1,0]], "insufficient"),
    ([GAP,GAP,CALM,SHIFT], "insufficient"),
    ([CALM,CALM,SHIFT,GAP,SHIFT], "recent"),
    ([CALM,CALM,SHIFT,SHIFT,CALM,CALM], "recovered"),
])
def test_temporal_fixture(history, status):
    table = np.array(history)
    outcome, evidence = assess(table, Policy("T3"))
    assert outcome == status
    assert (outcome,evidence) == assess(table.copy(), Policy("T3"))
    if evidence:
        np.testing.assert_allclose(np.array(evidence["recent_counts"])/evidence["recent_n"] -
                                   np.array(evidence["reference_counts"])/evidence["reference_n"], evidence["delta"])
        assert max(evidence["reference_windows"]) < evidence["recent_window"]


def test_reference_not_contaminated():
    outcome, evidence = assess(np.array([CALM,CALM,SHIFT,SHIFT,SHIFT,SHIFT]), Policy("T3"))
    assert outcome == "sustained"
    assert evidence["reference_counts"] == [16,0,0,0]
    assert "16 of 16 earlier sessions" in explanation(outcome,evidence)


def test_event_arrival_and_completed_windows():
    start = data.START
    cutoff = start + pd.Timedelta(days=21)
    rows = pd.DataFrame({"timestamp":[start+pd.Timedelta(days=d) for d in (2,3,4,16,30)],
                         "arrival":[start+pd.Timedelta(days=d) for d in (2,23,4,16,30)],
                         "emotional_state":"calm"})
    scoring = counts(visible(rows,cutoff),cutoff,start,14,"calendar")
    assert scoring.tolist() == [[2,0,0,0]]
    subset = rows.iloc[[3,2,0]]
    assert np.array_equal(scoring,counts(visible(subset,cutoff),cutoff,start,14,"calendar"))
    later = start + pd.Timedelta(days=28)
    assert counts(visible(rows,later),later,start,14,"calendar").tolist() == [[3,0,0,0],[1,0,0,0]]


def test_late_backfill_changes_first_anchor_only():
    start = data.START
    cutoff = start + pd.Timedelta(days=28)
    rows = pd.DataFrame({"timestamp":[start+pd.Timedelta(days=d) for d in (0,8,15,23)],
                         "arrival":[start+pd.Timedelta(days=d) for d in (25,8,15,23)],
                         "emotional_state":"calm"})
    first = visible(rows, start+pd.Timedelta(days=24))
    assert len(counts(first,cutoff,start,14,"first")) == 1
    assert len(counts(visible(rows,cutoff),cutoff,start,14,"first")) == 2
    assert len(counts(first,cutoff,start,14,"calendar")) == 2


def test_distance_empty_category_and_identity():
    a, b = np.array([1.,0,0,0]), np.array([0.,1,0,0])
    for name in ("tv","js","max_share"):
        assert distance(a,b,name) == pytest.approx(1)
        assert distance(a,a,name) == pytest.approx(0)


def test_episode_one_credit_and_requires_new_signal():
    prefix = pd.DataFrame({"day":[7,14,21,28,35,42], "signal":[True,True,False,True,False,True],
                           "status":"sustained","assessable":True,"covered":True})
    ref = SimpleNamespace(child_id="child", onset_day=12, duration_days=7, scenario="abrupt", generator="A")
    result = run.episode(prefix,ref,{"horizon_days":28,"temporary_grace_days":14})
    assert result["matched_runs"] == 1 and result["timely_delay"] == 16 and result["signal_runs"] == 3


def test_paired_calculation_uses_child_alignment():
    left = pd.DataFrame({"child_id":["a","b"],"temporary_signal":[True,False],
                         "detected":[False,True],"stable_false":[.1,.2]})
    right = left.iloc[::-1]
    result = run.compare(left,right,{"bootstrap_resamples":5000,"bootstrap_seed":4})
    assert all(x["mean"] == 0 and x["ci95"] == [0,0] for x in result.values())


def test_protected_model_and_existing_xai():
    from component4_profiling_xai.src import emotional_pattern as model
    before = prior.fingerprints()
    refs, _, = data.generate("test",10,111,{"days":112,"noise_rates":{"A":.12,"B":.19}})
    clean = model.clean_sessions(data.model_input(refs))
    subset = next(iter(clean.groupby("child_id")))[1]
    xai = model.explain_pattern(subset)
    assert abs(sum(x["contribution"] for x in xai["feature_contributions"])-xai["distance_margin"]) <= 1e-12
    assert before == prior.fingerprints()

