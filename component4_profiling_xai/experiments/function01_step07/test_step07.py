from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from component4_profiling_xai.src import emotional_pattern as f1
from component4_profiling_xai.experiments.function01_step07 import run
from component4_profiling_xai.experiments.function01_step07.evidence import Rule, validate


@pytest.fixture(scope="module")
def artifacts():
    return f1.load_artifacts()


def make(labels,turns=2,days=None):
    days=list(range(len(labels))) if days is None else days
    return pd.DataFrame({"child_id":"test","session_id":list(map(str,range(len(labels)))),
        "timestamp":[run.data.START+pd.Timedelta(days=d) for d in days],
        "emotional_state":labels,"self_regulation_shown":False,"dialogue_turns":turns})


@pytest.mark.parametrize(("label","n"),[("calm",8),("distressed",8)])
def test_support_and_independent_counts(label,n,artifacts):
    snap=run.snapshot(f1.clean_sessions(make([label]*n)),"test")
    truth=run.reference_judgment(snap,artifacts)
    view=validate(snap,Rule("E3"))
    assert view["specific_explanation"] and truth["fidelity"] and truth["model_parity"]
    result=run.audit(snap,view,truth)
    assert not result["unsupported"] and result["fact_retained"]==4
    assert view==validate(snap,Rule("E3"))


def test_long_turn_zero_unclear_and_opposing_evidence(artifacts):
    rows=f1.clean_sessions(make(["calm"]*8,4))
    snap=run.snapshot(rows,"test")
    truth=run.reference_judgment(snap,artifacts)
    assert truth["source"] and snap["counts"][3]==0
    assert run.audit(snap,validate(snap,Rule("E0")),truth)["source_unsupported"]
    candidate=validate(snap,Rule("E3"))
    assert candidate["reason"]=="interaction_driven" and not candidate["specific_pattern"]
    assert "Conversation length" in candidate["observation"]
    assert run.audit(snap,candidate,truth)["fact_retained"]==4


@pytest.mark.parametrize(("n","state"),[(2,"insufficient_observations"),(3,"limited_sample")])
def test_sparse_counts_preserved(n,state):
    snap=run.snapshot(f1.clean_sessions(make(["calm"]*n)),"test")
    view=validate(snap,Rule("E3"))
    assert view["reason"]==state and not view["specific_explanation"]
    assert sum(fact[1] for fact in view["facts"])==n


def test_mixed_evidence_and_neutral_guidance():
    snap=run.snapshot(f1.clean_sessions(make(list(f1.EMOTIONS)*2)),"test")
    view=validate(snap,Rule("E3"))
    assert not view["specific_pattern"] and not view["specific_guidance"]


def test_missing_recent_and_scope():
    frame=f1.clean_sessions(make(["distressed"]*8))
    snap=run.snapshot(frame,"test",run.data.START+pd.Timedelta(days=42))
    view=validate(snap,Rule("E3"))
    assert snap["stale"] and view["reason"]=="limited_recent_evidence"
    assert not view["specific_explanation"] and len(view["facts"])==4


@pytest.mark.parametrize("mode",["exact","near","nonfinite"])
def test_ties_and_invalid_explanation(mode):
    snap=run.snapshot(f1.clean_sessions(make(["calm"]*8)),"test")
    x=snap["report"]["xai"]["pattern"]
    if mode!="nonfinite":
        x["equal_distance"]=True
        if mode=="near":
            x["distance_margin"]=4e-13
            x["feature_contributions"][0]["contribution"]=4e-13-sum(
                t["contribution"] for t in x["feature_contributions"][1:])
    else:
        x["feature_contributions"][0]["contribution"]=np.nan
    assert not validate(snap,Rule("E3"))["specific_explanation"]


def test_turn_only_t0_direction_and_observed_temporal_fact(artifacts):
    labels=["calm"]*40
    days=[i//8*14+i%8 for i in range(40)]
    turn=run.snapshot(f1.clean_sessions(make(labels,[2]*24+[5]*16,days)),"test")
    assert turn["report"]["trend"]=="worsening"
    assert not validate(turn,Rule("E3"))["direction_claim"]
    assert validate(turn,Rule("E3"))["temporal_fact"] is None
    change=run.snapshot(f1.clean_sessions(make(["calm"]*8+["distressed"]*8,2,
                                        list(range(8))+list(range(14,22)))),"test")
    v=validate(change,Rule("E3"))
    assert v["temporal_fact"] is not None
    assert not run.audit(change,v,run.reference_judgment(change,artifacts))["unsupported_temporal"]


def test_flag_only_does_not_create_temporal_fact():
    frame=make(["calm"]*40,2,[i//8*14+i%8 for i in range(40)])
    frame.loc[24:,"self_regulation_shown"]=True
    snap=run.snapshot(f1.clean_sessions(frame),"test")
    assert validate(snap,Rule("E3"))["temporal_fact"] is None


def test_audit_detects_wrong_claims(artifacts):
    snap=run.snapshot(f1.clean_sessions(make(["calm"]*8)),"test")
    truth=run.reference_judgment(snap,artifacts)
    view=deepcopy(validate(snap,Rule("E3")))
    view["facts"].append((2,8,8,*snap["scope"]))
    view["model_feature"]=2
    view["specific_pattern"]=False
    flags=run.audit(snap,view,truth)
    assert flags["wrong_observation"] and flags["wrong_term"] and flags["unsupported_guidance"]


def test_eval_is_reproducible_and_child_paired(artifacts):
    snap=run.snapshot(f1.clean_sessions(make(["calm"]*8)),"test")
    args=([("test","A",56,snap)],{"E3":Rule("E3")},artifacts)
    a=run.evaluate(*args)["E3"]
    b=run.evaluate(*args)["E3"]
    assert run.summary(a)["retention"]==1
    pd.testing.assert_frame_equal(a,b)
    assert run.pair(a,b,{"bootstrap_seed":1,"bootstrap_resamples":5000})["unsupported_reduction"]["ci95"]==[0,0]


def test_protected_hashes_and_disjoint_inputs():
    before=run.protected()
    _,_,refs=run.verified_inputs()
    _,prev=run.prior.replay.read_partition(run.prior.OUT,"fresh")
    assert not set(refs.child_id)&set(prev.child_id)
    assert run.protected()==before
