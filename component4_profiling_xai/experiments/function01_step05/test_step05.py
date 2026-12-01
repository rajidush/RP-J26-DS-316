import json

import numpy as np
import pandas as pd
import pytest

from component4_profiling_xai.src import emotional_pattern as f1
from component4_profiling_xai.experiments.function01_step05 import reliability as rel, controls, run


@pytest.fixture(scope="module")
def cfg():
    return json.loads((run.HERE/"protocol.json").read_text())


@pytest.fixture(scope="module")
def artifacts():
    return f1.load_artifacts()


@pytest.mark.parametrize("case", ["clear_calm","clear_distressed","mixed","three_sessions",
                                  "zero_unclear_short","zero_unclear_long","flag_only"])
def test_signed_margin_and_production_parity(case,cfg,artifacts):
    obs=np.asarray(controls.fixtures()[case])
    raw=rel.vector(obs)
    score=rel.score(raw[None],artifacts,cfg)
    rows=pd.DataFrame({"child_id":"test","emotional_state":np.asarray(f1.EMOTIONS)[obs[:,0]],
                       "self_regulation_shown":obs[:,1].astype(bool),"dialogue_turns":obs[:,2]})
    direct=f1.explain_pattern(rows)
    assert score.cluster[0]==direct["assigned_cluster"] and score.alt[0]==direct["alternative_cluster"]
    np.testing.assert_allclose(score.terms[0],[x["contribution"] for x in direct["feature_contributions"]],atol=1e-12)
    assert score.margin[0]==pytest.approx(score.terms.sum())
    assert score.residual[0]<=cfg["contribution_tolerance"]


def test_exact_and_near_tie_with_valid_scoring():
    z=np.zeros((3,6));z[:,0]=[0,1e-13,1e-8]
    result=rel.from_z(z,controls.TieFixture())
    assert result.tied.tolist()==[True,True,False]
    assert result.margin[0]==0 and result.margin[2]>0
    assert result.dominant[:2].tolist()==[-1,-1]


def test_internal_and_external_perturbations_reproducible_and_separate(cfg,artifacts):
    packed=np.asarray(controls.fixtures()["three_sessions"])
    first,a=rel.perturb([packed],cfg["internal_seed"],rel.INTERNAL,artifacts,cfg)
    again,b=rel.perturb([packed],cfg["internal_seed"],rel.INTERNAL,artifacts,cfg)
    assert a.tolist()==b.tolist() and not a[0,0]
    np.testing.assert_array_equal(first.terms,again.terms)
    assert len(set(rel.EXTERNAL)-set(rel.INTERNAL))==4
    assert cfg["internal_seed"] != cfg["fresh_external_seed"]
    baseline=rel.score(rel.vector(packed)[None],artifacts,cfg)
    metrics=rel.measures(baseline,first,a)
    assert metrics["assignment_loss"][0] >= 1/len(rel.INTERNAL)


@pytest.mark.parametrize("feature", [
    [1,0,0,0,0,np.inf], [1,0,0,0,0,np.nan], [1,-1,1,0,0,2],
    [.2,.2,.2,.2,0,2], [1,0,0,0,1.2,2], [1,0,0,0,0,0],
])
def test_invalid_features_rejected(feature,cfg,artifacts):
    with pytest.raises(ValueError):
        rel.score([feature],artifacts,cfg)


def test_large_margin_source_guard_and_sparse_states(cfg,artifacts):
    results=controls.controlled(cfg,artifacts,"R4",{"a":0,"x":0})
    assert results["zero_unclear_short"]["cluster"] != results["zero_unclear_long"]["cluster"]
    assert results["zero_unclear_long"]["margin"]>5
    assert results["zero_unclear_long"]["source_flag"]
    assert results["zero_unclear_long"]["state"]=="source_sensitive"
    assert results["sparse"]["state"]==results["missing"]["state"]=="insufficient_observations"


def test_ordinary_and_extreme_reconstruction(cfg,artifacts):
    results=controls.extended_reference(artifacts,cfg)
    assert all(x["ordinary_tolerance_pass"] for x in results[:5])
    assert any(not x["ordinary_tolerance_pass"] for x in results[5:])
    assert results[-1]["distance_subtraction_absolute_error"]>results[-1]["factored_absolute_error"]


def test_coverage_and_baseline_pairing(cfg):
    f=pd.DataFrame({"child_id":["a","a","b"],"dominant":[0,-1,1],"source":[False]*3,
                    "external_assignment_loss":[0,.5,1],"external_explanation_loss":[0,1,.5],
                    "external_ineligible":[0,0,0],"external_flip":[0,.5,1],
                    "external_alternative":[0,0,1],"count_a":[3,4,5],"count_x":[3,4,5]})
    a=np.array([True,True,False]);x=np.array([True,False,False])
    summary=run.statistics(f,a,x)
    assert summary["assignment_coverage"]==pytest.approx(2/3)
    assert summary["explanation_coverage"]==.5
    assert summary["reliable_cases"]["assignment"]["withheld_risk"]==1
    for channel,mask in (("a",a),("x",x)):
        same=run.rank_mask(f,"random",channel,int(mask.sum()),cfg,5)
        assert same.sum()==mask.sum()
    assert run.compare(f,(a,x),(a,x),cfg)["explanation"]["ci95"]==[0,0]


def test_child_disjoint_splits_and_protected_files():
    before=run.protected()
    _,_,refs=run.verify()
    _,cal=run.step04.read_partition(run.step03.OUT,"fresh")
    assert not set(refs.child_id)&set(cal.child_id)
    assert before==run.protected()
