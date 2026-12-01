import json

import numpy as np
import pandas as pd
import pytest

from component4_profiling_xai.src import emotional_pattern as f1
from component4_profiling_xai.experiments.function01_step06 import run
from component4_profiling_xai.experiments.function01_step06.personal import Policy, assess, comparison, reference, wording


@pytest.fixture(scope="module")
def cfg():
    return json.loads((run.HERE/"protocol.json").read_text())


C=[12,0,0,0]
S=[0,0,12,0]
M=[6,0,6,0]
G=[0,0,0,0]


@pytest.mark.parametrize("weight,expected",[
    ("sessions",[.75,0,.25,0]),
    ("equal",[.5,0,.5,0]),
    ("median",[.5,0,.5,0]),
])
def test_reference_weights(weight,expected):
    np.testing.assert_allclose(reference(np.array([[9,0,0,0],[0,0,3,0]]),weight),expected)


def test_median_fallback_on_disjoint_support():
    np.testing.assert_allclose(reference(np.eye(4),"median"),[.25]*4)


def test_invalid_reference():
    with pytest.raises(ValueError):
        reference(np.array([[1,-1,4,0]]),"sessions")


@pytest.mark.parametrize("current,expected",[(C,0),(S,1),(M,.5)])
def test_signed_tv_and_simplex(current,expected):
    p,d,tv=comparison(np.asarray(current),np.array([1,0,0,0]))
    assert np.isclose(p.sum(),1)
    assert tv==expected and abs(d).sum()/2==tv
    if expected:
        assert d[0]<0 and d[2]>0


@pytest.mark.parametrize(("rows","status"),[
    ([G,G,C],"no_history"),
    ([C,C],"insufficient_history"),
    ([C,C,C,[1,0,1,0]],"current_insufficient"),
    ([C,C,C,G,G,G,S],"stale_history"),
    ([C,C,C,C],"no_clear_difference"),
    ([C,C,C,S],"difference"),
])
def test_sufficiency_and_current_exclusion(rows,status,cfg):
    result=assess(np.asarray(rows),Policy("P2",3),cfg)
    assert result["state"]==status
    if result["evidence"]:
        e=result["evidence"]
        assert max(e["reference_windows"])<e["current_window"]
        assert result==assess(np.asarray(rows),Policy("P2",3),cfg)


def test_guard_freeze_contamination_and_recovery(cfg):
    p=Policy("P4",3)
    history=np.array([C]*4+[S]*6)
    frozen=assess(history[:6],p,cfg)
    assert frozen["update"]=="hold" and frozen["evidence"]["q"]==[1,0,0,0]
    rolled=assess(history,Policy("P2",3),cfg)
    assert rolled["evidence"]["q"]==[0,0,1,0]
    assert assess(history,p,cfg)["state"]=="expired_reference"
    recovered=assess(np.vstack([history,C,C]),p,cfg)
    assert recovered["state"]=="recovered"
    assert recovered["update"]=="readmit_after_recovery"


def test_small_gradual_change_can_adapt(cfg):
    result=assess(np.array([C]*4+[[11,0,1,0],[10,0,2,0],[10,0,2,0]]),Policy("P4",3),cfg)
    assert result["update"]=="admit" and result["evidence"]["q"][2]>0
    assert "recorded" in wording(result)


def rows_fixture():
    start=run.data.START
    times=[start+pd.Timedelta(days=i) for i in (1,2,3,15,16,17,29,30,31,43,44,45)]
    return pd.DataFrame({
        "child_id":"a","session_id":[f"id{i}" for i in range(len(times))],"timestamp":times,
        "arrival":times,"emotional_state":"calm","self_regulation_shown":False,"dialogue_turns":2,
    })


def test_early_cutoff_and_late_arrival_order_isolation(cfg):
    rows=rows_fixture()
    earlier=run.data.START+pd.Timedelta(days=56)
    late=rows.iloc[:1].assign(session_id="late",emotional_state="distressed",
                              arrival=earlier+pd.Timedelta(days=2))
    other=rows.assign(child_id="b",session_id=lambda f:"b"+f.session_id,emotional_state="unclear")
    def evaluate(frame,cutoff):
        one=run.visible(frame[frame.child_id.eq("a")],cutoff)
        return run.counts(one,cutoff,run.data.START,14,"calendar")
    mixed=pd.concat([rows,late,other]).sample(frac=1,random_state=2)
    t=evaluate(rows,earlier)
    np.testing.assert_array_equal(t,evaluate(mixed,earlier))
    np.testing.assert_array_equal(t,evaluate(rows.iloc[::-1],earlier))
    assert evaluate(mixed,earlier+pd.Timedelta(days=7))[0,2]==1
    assert assess(t,Policy("P2",3,history_sessions=9),cfg)["evidence"]["tv"]==0


def test_duplicates_are_cleaned_before_replay():
    rows=rows_fixture()
    observed=pd.concat([rows,rows.iloc[:1]],ignore_index=True)
    cleaned=f1.clean_sessions(run.data.model_input(observed))
    assert len(cleaned)==len(rows)


def test_nonemotion_changes_leave_share_comparison_unchanged(cfg):
    output=run.controlled(Policy("P2",3),cfg)
    for name in ("long_turn_only","short_turn_only","flag_only","frequency_only"):
        comparison=output[name]["comparison"]
        assert comparison["state"]=="no_clear_difference"
        assert comparison["evidence"]["tv"]==0
    assert output["long_turn_only"]["T0"]=="worsening"


def test_paired_stats_use_child_ids(cfg):
    values=pd.DataFrame({"child_id":["a","b"],"temporary_signal":[True,False],
                         "detected":[False,True],"stable_false":[.1,.2]})
    result=run.paired(values,values.iloc[::-1],cfg)
    assert all(x["mean"]==0 and x["ci95"]==[0,0] for x in result.values())


def test_protected_inputs_and_existing_xai():
    before=run.protected()
    run.verify()
    clean=f1.clean_sessions(run.data.model_input(rows_fixture()))
    xai=f1.explain_pattern(clean)
    assert abs(sum(x["contribution"] for x in xai["feature_contributions"])-xai["distance_margin"])<=1e-12
    assert run.protected()==before
