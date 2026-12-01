from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from component4_profiling_xai.src import emotional_pattern as f1
from component4_profiling_xai.experiments.function01_step07b import run
from component4_profiling_xai.experiments.function01_step07.test_step07 import make


@pytest.fixture(scope="module")
def artifacts():
    return f1.load_artifacts()


RULE=run.old.Rule("E3",4,.5)


def snapshot(labels,turns=2,days=None):
    return run.old.snapshot(f1.clean_sessions(make(labels,turns,days)),"test")


@pytest.mark.parametrize(("labels","turns","expected"),[
    (["calm"]*3,2,True),
    (["calm","calm","defensive"],2,False),
    (["calm","distressed","defensive"],2,False),
    (["calm"]*3,5,False),
    (["calm"]*2,2,False),
])
def test_three_session_gate(labels,turns,expected,artifacts):
    snap=snapshot(labels,turns)
    new=run.view(snap,"E3-R",RULE)
    assert new["specific_explanation"]==expected
    assert not new["specific_pattern"] and not new["specific_guidance"]
    assert not run.old.audit(snap,new,run.old.reference_judgment(snap,artifacts))["unsupported"]


def test_interaction_attribution_does_not_inflate_original_retention(artifacts):
    snap=snapshot(["calm"]*4,5)
    new=run.view(snap,"E3-M",RULE)
    truth=run.old.reference_judgment(snap,artifacts)
    assert new["interaction_feature"]==5 and "averaged 5.0 turns" in new["observation"]
    assert not new["specific_pattern"] and not new["specific_explanation"]
    assert not run.old.audit(snap,new,truth)["supported_explanation"]
    assert not run.extended_audit(snap,new,truth,artifacts)["wrong_interaction"]


@pytest.mark.parametrize("mode",["exact_tie","near_tie","nonfinite","bad_margin","feature_order"])
def test_invalid_and_tied_explanations_are_not_refined(mode):
    snap=snapshot(["calm"]*3)
    x=snap["report"]["xai"]["pattern"]
    if mode in ("exact_tie","near_tie"):
        x["equal_distance"]=True
        x["distance_margin"]=0. if mode=="exact_tie" else 4e-13
    elif mode=="nonfinite":
        x["feature_contributions"][0]["contribution"]=float("nan")
    elif mode=="feature_order":
        x["feature_contributions"].reverse()
    else:
        x["distance_margin"]+=1
    result=run.view(snap,"E3-R",RULE)
    assert not result["specific_explanation"] and result["interaction_feature"] is None


def test_stale_window_and_temporal_protection():
    snap=snapshot(["calm"]*8+["distressed"],2,list(range(8))+[18])
    new=run.view(snap,"E3-R",RULE)
    assert snap["stale"] and not new["specific_explanation"] and len(new["facts"])==4
    turn=snapshot(["calm"]*40,[2]*24+[5]*16,[i//8*14+i%8 for i in range(40)])
    assert turn["report"]["trend"]=="worsening"
    output=run.view(turn,"E3-R",RULE)
    assert not output["direction_claim"] and output["temporal_fact"] is None
    assert not output["specific_guidance"]


def test_preserve_report_and_actual_signed_support(artifacts):
    snap=snapshot(["calm"]*3)
    old_x=deepcopy(snap["report"]["xai"])
    val=run.view(snap,"E3-S",RULE)
    term=old_x["pattern"]["feature_contributions"][val["model_feature"]]
    assert term["contribution"]>0
    assert old_x==snap["report"]["xai"]
    assert run.old.reference_judgment(snap,artifacts)["fidelity"]


def test_paired_retention_uses_original_denominator(artifacts):
    cases=[("x","A",56,snapshot(["calm"]*3)),("y","B",56,snapshot(["calm"]*4))]
    first=run.evaluate(cases,("E3","E3-S"),RULE,artifacts)
    second=run.evaluate(cases,("E3","E3-S"),RULE,artifacts)
    pd.testing.assert_frame_equal(first["E3-S"],second["E3-S"])
    cfg={"bootstrap_seed":1,"bootstrap_resamples":5000}
    result=run.pair(first["E3"],first["E3-S"],cfg)
    assert result["retention_gain"]["mean"]==.5
    assert first["E3"].supported_available.equals(first["E3-S"].supported_available)


def test_original_manifest():
    r=run.verify()[1]
    assert r["results"]["selected"]["overall"]["supported_explanation"]==138
    assert r["results"]["selected"]["overall"]["supported_available"]==201
