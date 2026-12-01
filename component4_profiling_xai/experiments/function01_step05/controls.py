"""Controlled diagnostics on the locked reporting configuration."""

from decimal import Decimal, localcontext
import json

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from component4_profiling_xai.src import emotional_pattern as f1
from . import reliability as rel, run


class TieFixture:
    cluster_centers_ = np.pad(np.array([[-1.],[1.],[3.],[5.]]), ((0,0),(0,5)))

    def predict(self,z):
        return ((z[:,None]-self.cluster_centers_[None])**2).sum(axis=2).argmin(axis=1)


def fixtures():
    return {
        "clear_calm": [[0,0,2]]*8,
        "clear_distressed": [[2,0,2]]*8,
        "mixed": [[0,0,2],[1,0,2],[2,0,2],[3,0,3]]*2,
        "three_sessions": [[0,0,2],[1,1,3],[2,0,2]],
        "sparse": [[0,0,2],[1,1,3]],
        "missing": [],
        "zero_unclear_short": [[0,0,2]]*5+[[1,0,2]]*3+[[2,1,2]]*2,
        "zero_unclear_long": [[0,0,4]]*5+[[1,0,4]]*3+[[2,1,4]]*2,
        "zero_unclear_extreme": [[0,0,99]]*5+[[1,0,99]]*3+[[2,1,99]]*2,
        "flag_only": [[0,1,2]]*5+[[1,1,2]]*3+[[2,1,2]]*2,
    }


def controlled(cfg, artifacts, arm, cut):
    result={}
    for name, values in fixtures().items():
        packed=np.array(values,dtype=int)
        if len(packed)<cfg["minimum_sessions"]:
            result[name]={"state":"insufficient_observations","n":len(packed)}
            continue
        n=np.array([len(packed)])
        v=rel.vector(packed)[None]
        clean=rel.score(v,artifacts,cfg)
        i,e=rel.perturb([packed],cfg["internal_seed"],rel.INTERNAL,artifacts,cfg)
        fx=rel.indicators(v,n,clean,rel.measures(clean,i,e),artifacts,cfg)
        frame=pd.DataFrame(dict(n=n,tied=clean.tied,residual=clean.residual,dominant=clean.dominant,**fx))
        a,x=run.select(frame,arm,cut,cfg)
        result[name]={"state":run.states(frame,a,x,arm,cfg)[0],"n":len(packed),
                      "cluster":int(clean.cluster[0]),"alternative":int(clean.alt[0]),
                      "margin":float(clean.margin[0]),"source_flag":bool(fx["source"][0]),
                      "residual":float(clean.residual[0]),"terms":clean.terms[0].tolist(),
                      "specific":bool(x[0])}
    z=np.zeros((3,6))
    z[:,0]=[0.,1e-13,1e-8]
    scores=rel.from_z(z,TieFixture())
    result["tie_probe"]={"tied":scores.tied.tolist(),"margin":scores.margin.tolist(),
                         "dominant":scores.dominant.tolist()}
    for name,raw in (("nonfinite",[1,0,0,0,0,np.inf]),("invalid_proportion",[1.1,0,0,0,0,2])):
        try:
            rel.score([raw],artifacts,cfg)
        except ValueError:
            result[name]={"rejected":True}
        else:
            raise AssertionError("Invalid feature row reached scoring")
    return result


def extended_reference(artifacts,cfg):
    samples=run.source_and_numeric(artifacts,cfg)
    with localcontext() as context:
        context.prec=70
        for sample in samples:
            values=pd.DataFrame([[.5,.3,.2,0.,.1,sample["turns"]]],columns=f1.FEATURES)
            z=artifacts[1].transform(values)[0]
            centers=artifacts[0].cluster_centers_
            a,b=centers[sample["cluster"]],centers[sample["alternative"]]
            total=sum((Decimal(float(x))-Decimal(float(right)))**2-(Decimal(float(x))-Decimal(float(left)))**2
                      for x,left,right in zip(z,a,b))
            sample["decimal_reference_margin"]=float(total)
            sample["distance_subtraction_absolute_error"]=float(abs(Decimal(sample["margin"])-total))
            factored=np.sum((a-b)*(2*z-a-b))
            sample["factored_absolute_error"]=float(abs(Decimal(float(factored))-total))
    return samples


def independent_diagnostics(artifacts, cfg):
    """Reproduce the external draw stream without using its outcomes to select windows."""
    stored = pd.read_csv(run.OUT/"fresh_windows.csv.gz")
    observed, _ = run.step04.read_partition(run.OUT,"fresh")
    groups = run.base.window_groups(f1.clean_sessions(run.data.model_input(observed)),14)
    packed = [rel.observations(groups[(row.child_id,row.window)]) for row in stored.itertuples()]
    features = stored[[f"feature_{f}" for f in f1.FEATURES]].to_numpy()
    clean = rel.score(features,artifacts,cfg)
    rng = np.random.default_rng(cfg["fresh_external_seed"])
    vectors, eligibility = [], []
    for case in packed:
        for kind in rel.EXTERNAL:
            changed = rel.edited(case,rng,kind)
            keep = len(changed)>=cfg["minimum_sessions"]
            vectors.append(rel.vector(changed if keep else case))
            eligibility.append(keep)
    shape = (len(stored),len(rel.EXTERNAL))
    eligible = np.asarray(eligibility).reshape(shape)
    varied = rel.score(np.asarray(vectors),artifacts,cfg)
    recomputed = rel.measures(clean,varied,eligible)
    np.testing.assert_allclose(stored.external_assignment_loss,recomputed["assignment_loss"])
    np.testing.assert_allclose(stored.external_explanation_loss,recomputed["explanation_loss"])
    # The first four operations are absent from the internal gate.
    selected = np.zeros(shape,bool)
    selected[:,:4] = True
    def by_ops(matrix):
        return matrix[selected].reshape(-1,*matrix.shape[2:])
    filtered = rel.Score(**{name:by_ops(getattr(varied,name).reshape(*shape,*getattr(varied,name).shape[1:]))
                           for name in rel.Score.__dataclass_fields__})
    # Restore flattened rows expected by rel.measures.
    filtered = rel.Score(**{name:getattr(filtered,name).reshape(-1,*getattr(varied,name).shape[1:])
                           for name in rel.Score.__dataclass_fields__})
    structural = rel.measures(clean,filtered,eligible[:,:4])
    subset = stored.assign(**{f"external_{k}":v for k,v in structural.items()})
    a,x = stored.report_assignment.to_numpy(),stored.report_specific.to_numpy()
    _, masks = run.matched(subset,a,x,cfg)
    z = artifacts[1].transform(pd.DataFrame(vectors,columns=f1.FEATURES)).reshape(*shape,6)
    centers = artifacts[0].cluster_centers_
    fixed = (z-centers[clean.alt][:,None])**2-(z-centers[clean.cluster][:,None])**2
    actual = varied.terms.reshape(*shape,6)
    same = eligible & (varied.cluster.reshape(shape)==clean.cluster[:,None])
    def rank_agreement(terms):
        # Fraction of ordered coordinate pairs with the same signed ordering.
        i,j=np.triu_indices(6,1)
        order=np.sign(clean.terms[:,i]-clean.terms[:,j])[:,None]
        overlaps=(np.sign(terms[:,:,i]-terms[:,:,j])==order).mean(axis=2)
        return float(overlaps[same].mean())
    outcomes={}
    for j,kind in enumerate(rel.EXTERNAL):
        keep=eligible[:,j]
        predicted=varied.cluster.reshape(shape)[:,j]
        outcomes[kind]={"eligible":int(keep.sum()),"ari":adjusted_rand_score(clean.cluster[keep],predicted[keep]),
                        "flips":int((keep & (predicted!=clean.cluster)).sum())}
    return {"four_external_only_operations":list(rel.EXTERNAL[:4]),
            "R2_external_only":run.statistics(subset,a,x),
            "external_only_matched":{k:run.compare(subset,(a,x),v,cfg) for k,v in masks.items()},
            "operation_results":outcomes,"actual_alternative_rank_pair_agreement":rank_agreement(actual),
            "fixed_alternative_rank_pair_agreement":rank_agreement(fixed)}


def main():
    lock=json.loads((run.OUT/"selection_lock.json").read_text())
    cfg=lock["config"]
    artifacts=f1.load_artifacts()
    run.io.write_json(run.OUT/"controlled.json",{
        "lock_sha256":run.io.digest(run.OUT/"selection_lock.json"),
        "controlled":controlled(cfg,artifacts,lock["selected"],lock["selected_cuts"]),
        "numeric":extended_reference(artifacts,cfg),
        "held_out_diagnostics":independent_diagnostics(artifacts,cfg),
    })


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
