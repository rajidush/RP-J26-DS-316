"""Locked benchmark and coverage-matched evaluation for frozen-model reporting."""

from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter
import tracemalloc

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from component4_profiling_xai.experiments.function01_step02 import benchmark as data, evaluate as base, run as io
from component4_profiling_xai.experiments.function01_step03 import run as step03
from component4_profiling_xai.experiments.function01_step04 import run as step04
from component4_profiling_xai.src import emotional_pattern as f1
from ui import services
from ui.parent_guidance_view import parent_xai_view
from . import reliability as rel

HERE = Path(__file__).resolve().parent
OUT = HERE / "generated"


def protected():
    digest = sha256(step04.protected().encode())
    for path in sorted(step04.OUT.iterdir()):
        digest.update(path.name.encode()+bytes.fromhex(io.digest(path)))
    return digest.hexdigest()


def verify():
    r, observations, refs = step03.read_dev()
    for module, key in ((step03,"outputs_sha256"),(step04,"output_sha256")):
        results = json.loads((module.OUT/"results.json").read_text())
        assert all(io.digest(module.OUT/name) == expected for name,expected in results[key].items())
    return r, observations, refs


def cohort(observed, refs, cfg, artifacts, external_seed):
    subset = observed[observed.child_id.isin(refs.child_id)]
    sessions = f1.clean_sessions(data.model_input(subset))
    groups = base.window_groups(sessions,cfg["window_days"])
    metadata, vectors, counts, observations = [], [], [], []
    for (child, window), rows in groups.items():
        if len(rows) < cfg["minimum_sessions"]:
            continue
        evidence = rel.observations(rows)
        metadata.append((child,window))
        vectors.append(rel.vector(evidence))
        counts.append(len(rows))
        observations.append(evidence)
    features = np.asarray(vectors)
    size = np.asarray(counts)
    clean = rel.score(features,artifacts,cfg)
    iv, ie = rel.perturb(observations,cfg["internal_seed"],rel.INTERNAL,artifacts,cfg)
    ev, ee = rel.perturb(observations,external_seed,rel.EXTERNAL,artifacts,cfg)
    internal, external = rel.measures(clean,iv,ie), rel.measures(clean,ev,ee)
    signals = rel.indicators(features,size,clean,internal,artifacts,cfg)
    frame = pd.DataFrame(metadata,columns=["child_id","window"]).merge(
        refs[["child_id","generator","scenario"]],on="child_id")
    frame = frame.assign(n=size,cluster=clean.cluster,alternative=clean.alt,
                         margin=clean.margin,assigned_distance=clean.assigned_distance,
                         alternative_distance=clean.alternative_distance,
                         dominant=clean.dominant,residual=clean.residual,tied=clean.tied,
                         p_unclear=features[:,3],turns=features[:,5],**signals,
                         **{f"external_{k}":v for k,v in external.items()},
                         **{f"internal_{k}":v for k,v in internal.items()})
    frame["count_band"] = pd.cut(frame.n,[2,3,4,7,np.inf],labels=["3","4","5-7","8+"])
    for j,f in enumerate(f1.FEATURES):
        frame[f"feature_{f}"] = features[:,j]
        frame[f"contribution_{f}"] = clean.terms[:,j]
    frame.attrs["external_max_residual"] = float(ev.residual.max())
    return frame


def eligible(frame, name, channel, cfg):
    valid = np.ones(len(frame),bool)
    if channel == "x":
        valid &= frame.dominant.ge(0)
    if name.startswith("R") and name != "R0":
        valid &= ~frame.tied & frame.residual.le(cfg["contribution_tolerance"])
    if name == "R4":
        valid &= ~frame.source
    return np.asarray(valid)


def select(frame, name, cuts, cfg):
    a = eligible(frame,name,"a",cfg) & frame[f"{name}_a"].ge(cuts["a"]).to_numpy()
    x = (a & eligible(frame,name,"x",cfg) &
         frame[f"{name}_x"].ge(cuts["x"]).to_numpy())
    return a,x


def budget_cut(values, valid, count):
    series = np.sort(np.asarray(values)[valid])[::-1]
    return float(series[min(max(count,1),len(series))-1]) if len(series) else 1e9


def calibrate(frame, name, cfg):
    if name == "R0":
        return {"a":0.,"x":0.}
    slack = cfg["coverage_calibration_slack"]
    na = math.ceil((cfg["minimum_assignment_coverage"]+slack)*len(frame))
    nx = math.ceil((cfg["minimum_explanation_coverage"]+slack)*frame.dominant.ge(0).sum())
    valid = eligible(frame,name,"a",cfg)
    cut_a = budget_cut(frame[f"{name}_a"],valid,na)
    good = eligible(frame,name,"x",cfg) & valid & frame[f"{name}_a"].ge(cut_a)
    return {"a":cut_a,"x":budget_cut(frame[f"{name}_x"],good,nx)}


def per_child(frame, mask, column):
    return frame.loc[mask].groupby("child_id")[column].mean()


def statistics(frame, a, x):
    common = frame.dominant.ge(0).to_numpy()
    a_count, x_count = int(a.sum()), int(x.sum())
    summary = {
        "qualifying":len(frame),"r0_explanation_eligible":int(common.sum()),
        "reported_assignments":a_count,"specific":x_count,"neutral":a_count-x_count,
        "assignment_coverage":float(a.mean()),"explanation_coverage":x_count/max(1,int(common.sum())),
        "explanation_fraction_qualifying":float(x.mean()),
        "source_specific":int((x & frame.source).sum()),"source_assignment":int((a & frame.source).sum()),
        "reliable_cases":{},
    }
    for channel, mask in (("assignment",a),("explanation",x)):
        field = f"external_{channel}_loss"
        universe = common if channel == "explanation" else np.ones(len(frame),bool)
        accepted = frame.loc[mask,field]
        excluded = frame.loc[~mask & universe,field]
        summary["reliable_cases"][channel] = {
            "micro_risk":accepted.mean(),"child_risk":per_child(frame,mask,field).mean(),
            "withheld_risk":excluded.mean(),"accepted_children":per_child(frame,mask,field).size,
        }
    opp = frame.loc[a,"external_ineligible"].mean()
    summary["assignment_flip_given_eligible"] = frame.loc[a,"external_flip"].mean()/(1-opp) if len(frame.loc[a]) and opp<1 else None
    summary["nearest_alternative_given_eligible"] = frame.loc[a,"external_alternative"].mean()/(1-opp) if len(frame.loc[a]) and opp<1 else None
    return summary


def rank_mask(frame, name, channel, count, cfg, seed=0):
    valid = eligible(frame,name,channel,cfg) if name != "random" else (
        frame.dominant.ge(0).to_numpy() if channel=="x" else np.ones(len(frame),bool))
    values = (np.random.default_rng(seed).random(len(frame)) if name == "random"
              else frame[f"{name}_{channel}"].to_numpy())
    order = np.flatnonzero(valid)
    order = order[np.argsort(-values[order],kind="stable")][:count]
    mask = np.zeros(len(frame),bool)
    mask[order] = True
    return mask


def matched(frame,a,x,cfg):
    result, masks = {}, {}
    for name in ("random","count","margin","R1"):
        am = rank_mask(frame,name,"a",int(a.sum()),cfg,cfg["random_comparator_seed"])
        xm = rank_mask(frame,name,"x",int(x.sum()),cfg,cfg["random_comparator_seed"]+1)
        # Channel-specific diagnostic rankings, independent of paired policy routing.
        out = statistics(frame,am,xm)
        out["neutral"] = None
        result[name] = out
        masks[name]=(am,xm)
    return result,masks


def curves(frame,cfg):
    result = {}
    for name in rel.RANKS+("random",):
        result[name] = {}
        for ch, field in (("a","external_assignment_loss"),("x","external_explanation_loss")):
            n = len(frame) if ch=="a" else int(frame.dominant.ge(0).sum())
            if not n:
                continue
            points = []
            for p in (.20,.30,.40,.50,.60,.70,.80,.90,1.0):
                keep = rank_mask(frame,name,ch,math.ceil(p*n),cfg,cfg["random_comparator_seed"])
                points.append({"requested":p,"coverage":int(keep.sum())/n,"risk":frame.loc[keep,field].mean()})
            common = [v for v in points if v["requested"]<=.8]
            integral = np.trapezoid([x["risk"] for x in common],[x["coverage"] for x in common])
            result[name][ch] = {"points":points,"area_observed_20_to_80":integral}
    return result


def compare(frame, masks, other, cfg):
    values = {}
    for i,ch in enumerate(("assignment","explanation")):
        column = f"external_{ch}_loss"
        before = per_child(frame,other[i],column)
        after = per_child(frame,masks[i],column)
        delta = before-after
        values[ch] = base.interval(delta,cfg)
        values[ch]["paired_sd"]=delta.dropna().std()
    return values


def source_and_numeric(artifacts,cfg):
    xs = []
    for turns in (2.,3.,4.,6.,12.,99.,1e4,1e8):
        xs.append([.5,.3,.2,0.,.1,turns])
    raw=np.asarray(xs)
    scores=rel.score(raw,artifacts,cfg)
    config=cfg["contribution_tolerance"]
    z=artifacts[1].transform(pd.DataFrame(raw,columns=f1.FEATURES))
    model=artifacts[0]
    a,b=model.cluster_centers_[scores.cluster],model.cluster_centers_[scores.alt]
    alternative=(a-b)*(2*z-a-b)
    stable_margin=np.sum(alternative,axis=1)
    wider=np.longdouble
    zw,aw,bw=z.astype(wider),a.astype(wider),b.astype(wider)
    reference=((aw-bw)*(2*zw-aw-bw)).sum(axis=1).astype(float)
    samples=[]
    for i, turns in enumerate(raw[:,5]):
        samples.append({"turns":turns,"cluster":scores.cluster[i],"alternative":scores.alt[i],
                        "margin":scores.margin[i],"terms":scores.terms[i].tolist(),
                        "residual":scores.residual[i],"relative_residual":scores.residual[i]/max(1.,scores.alternative_distance[i]),
                        "production_margin_vs_factored":abs(scores.margin[i]-reference[i]),
                        "factored_margin_vs_reference":abs(stable_margin[i]-reference[i]),
                        "ordinary_tolerance_pass":bool(scores.residual[i]<=config)})
    class FixedModel:
        cluster_centers_=np.array([[-1.],[1.],[3.],[5.]])
        def predict(self, values):
            return ((values[:,None]-self.cluster_centers_[None])**2).sum(axis=2).argmin(axis=1)
    tie=rel.from_z(np.array([[0.],[1e-13],[1e-8]]),FixedModel()) if False else None
    return samples


def states(frame,a,x,name,cfg):
    return np.select([frame.residual.gt(cfg["contribution_tolerance"]),~a&frame.source&(name=="R4"),
                      ~a,x],
                     ["numerically_invalid","source_sensitive","uncertain_assignment","supported_specific"],
                     default="limited_explanation")


def runtime(observed,artifacts,cfg):
    from .reliability import INTERNAL
    largest=observed.groupby("child_id").size().idxmax()
    rows=observed[observed.child_id.eq(largest)]
    result={}
    for n in (3,4,7,12,32,64):
        part=rows.iloc[:n]
        if len(part)<n:
            continue
        clean=f1.clean_sessions(data.model_input(part))
        packed=rel.observations(clean)
        feature=rel.vector(packed)[None]
        existing=rel.score(feature,artifacts,cfg)
        z=artifacts[1].transform(pd.DataFrame(feature,columns=f1.FEATURES))
        def assess():
            scores, eligible_=rel.perturb([packed],cfg["internal_seed"],INTERNAL,artifacts,cfg)
            return rel.indicators(feature,np.array([n]),existing,rel.measures(existing,scores,eligible_),artifacts,cfg)
        methods={"load":f1.load_artifacts,"extract":lambda:f1.build_features(clean),
                 "inference":lambda:artifacts[0].predict(z),"exact_production":lambda:f1.explain_pattern(clean),
                 "R1_margin_and_count":lambda:existing.margin/(existing.assigned_distance+existing.alternative_distance),
                 "R2_to_R4_assessment":assess,
                 "production_report":lambda:services.emotional_pattern_report(clean,largest,f1.ARTIFACT_DIR),
                 "research_report_plus_assessment":lambda:(services.emotional_pattern_report(clean,largest,f1.ARTIFACT_DIR),assess())}
        result[n]={}
        for key,fn in methods.items():
            fn()
            timings=[]
            for _ in range(20):
                start=perf_counter()
                fn()
                timings.append((perf_counter()-start)*1000)
            tracemalloc.start()
            try:
                fn()
                peak=tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            result[n][key]={"ms_median_p95":np.percentile(timings,[50,95]).tolist(),"peak_python_bytes":peak}
    return result


def main():
    cfg=json.loads((HERE/"protocol.json").read_text())
    start=protected()
    prior_result,observed,refs=verify()
    artifacts=f1.load_artifacts()
    OUT.mkdir(exist_ok=True)
    cal_obs,cal_refs=step04.read_partition(step03.OUT,"fresh")
    dev_refs=step04.split(refs,12,5107)
    cal_refs=step04.split(cal_refs,10,5108)
    assert not set(dev_refs.child_id)&set(cal_refs.child_id)
    dev=cohort(observed,dev_refs,cfg,artifacts,cfg["development_external_seed"])
    calibration=cohort(cal_obs,cal_refs,cfg,artifacts,cfg["calibration_external_seed"])
    development={}
    choices=[]
    for name in rel.RANKS:
        cuts=calibrate(calibration,name,cfg)
        a,x=select(dev,name,cuts,cfg)
        sa,sx=select(calibration,name,cuts,cfg)
        cal_stats=statistics(calibration,sa,sx)
        _, masks=matched(calibration,sa,sx,cfg)
        pair=compare(calibration,(sa,sx),masks["R1"],cfg)
        random_pair=compare(calibration,(sa,sx),masks["random"],cfg)
        passing=(cal_stats["assignment_coverage"]>=cfg["minimum_assignment_coverage"] and
                 cal_stats["explanation_coverage"]>=cfg["minimum_explanation_coverage"])
        development[name]={"cuts":cuts,"development":statistics(dev,a,x),"calibration":cal_stats,
                           "matched_R1":pair,"matched_random":random_pair}
        if name in ("R1","R2","R3","R4"):
            value=min(random_pair["assignment"]["mean"],random_pair["explanation"]["mean"])
            both=passing and min(pair["assignment"]["mean"],pair["explanation"]["mean"])>=.05
            choices.append((both,passing,value,-int(name[1]),name))
    name=max(choices)[-1]
    cuts=development[name]["cuts"]
    sd=max(development[name]["matched_R1"][ch]["paired_sd"] for ch in ("assignment","explanation"))
    planned=10*math.ceil((1.96*sd/cfg["precision_half_width"])**2/10)
    n=max(cfg["minimum_fresh_children"],min(cfg["maximum_fresh_children"],planned))
    lock={"config":cfg,"selected":name,"selected_cuts":cuts,"all_cuts":{k:v["cuts"] for k,v in development.items()},
          "fresh_n":n,"paired_sd":sd,"projected_half_width":1.96*sd/math.sqrt(n),
          "development_children":dev_refs.child_id.tolist(),"calibration_children":cal_refs.child_id.tolist(),
          "internal":rel.INTERNAL,"external":rel.EXTERNAL,"primary":"Child-weighted nonretention including ineligible draws versus coverage-matched R1 and random; explanation feature must remain in near-top positive support set on unchanged assignment.",
          "selection":"Prioritize coverage and gains vs R1, then minimum gain vs matched random, then simpler arm.",
          "explanation_denominator":"All original mathematically eligible specific explanations under R0.",
          "assignment_denominator":"All qualifying 14-day windows.",
          "stress_only_turns":[12,99,10000,100000000],"protected_sha256":start,"step09":"not produced or accessed",
          "source_sha256":{p.name:io.digest(p) for p in HERE.iterdir() if p.suffix in {".py",".json"}}}
    io.write_json(OUT/"development.json",development)
    io.write_json(OUT/"selection_lock.json",lock)
    print(f"Locked {name}; generating {n} fresh children",flush=True)
    gen_cfg=prior_result["manifest"]["protocol"]
    obs,ref=data.generate("step05",n,cfg["fresh_seed"],gen_cfg)
    assert not set(ref.child_id)&(set(refs.child_id)|set(cal_refs.child_id))
    data.validate(obs,ref,"step05",gen_cfg)
    io.save(obs,OUT/"fresh_observed.csv.gz")
    io.save(ref,OUT/"fresh_reference.csv")
    frame=cohort(obs,ref,cfg,artifacts,cfg["fresh_external_seed"])
    scores={}
    for arm in rel.RANKS:
        a,x=select(frame,arm,development[arm]["cuts"],cfg)
        scores[arm]=statistics(frame,a,x)
    a,x=select(frame,name,cuts,cfg)
    comparison, masks=matched(frame,a,x,cfg)
    paired={label:compare(frame,(a,x),pair,cfg) for label,pair in masks.items()}
    frame["state"]=states(frame,a,x,name,cfg)
    frame["report_assignment"]=a
    frame["report_specific"]=x
    frame["explanation_instability_withheld"]=a & ~x & frame.dominant.ge(0)
    frame["source_specific"]=x & frame.source
    output=OUT/"fresh_windows.csv.gz"
    io.save(frame,output)
    slices={}
    for field in ("generator","count_band","cluster"):
        slices[field]={}
        for key,rows in frame.groupby(field,observed=True):
            subset=rows.index.to_numpy()
            slices[field][str(key)]={"R0":statistics(rows,np.ones(len(rows),bool),rows.dominant.ge(0).to_numpy()),
                                     name:statistics(rows,a[subset],x[subset])}
    numeric=source_and_numeric(artifacts,cfg)
    source_stress=frame[frame.source]
    large=frame.margin.ge(frame.margin.quantile(.75))
    critical_source_accepted=int((x&frame.source).sum())
    correlated={f:float(frame[f].corr(frame.external_assignment_loss,method="spearman"))
                for f in ("margin","normalized","assigned_distance","alternative_distance","n","R2_a","R3_x")}
    discriminators={f:roc_auc_score(frame.external_assignment_loss.gt(0),-frame[f])
                    for f in ("margin","normalized","n","R2_a") }
    gates={"assignment_coverage":scores[name]["assignment_coverage"]>=cfg["minimum_assignment_coverage"],
           "specific_coverage":scores[name]["explanation_coverage"]>=cfg["minimum_explanation_coverage"],
           "ordinary_fidelity":max(frame.residual.max(),frame.attrs["external_max_residual"])<=cfg["contribution_tolerance"],
           "critical_source_specific":critical_source_accepted==0,
           "comparison":{label:{ch:{"practical":d["mean"]>=cfg[f"minimum_{ch}_improvement"],
                                       "statistical":d["ci95"][0]>0} for ch,d in q.items()}
                         for label,q in paired.items() if label in ("R1","random")},
           "guidance_compatibility":False}
    examples={}
    for state,rows in frame.groupby("state"):
        row=rows.iloc[0]
        if state=="supported_specific":
            features=[{"feature":f,"observed_value":row[f"feature_{f}"],"contribution":row[f"contribution_{f}"]}
                      for f in f1.FEATURES]
            pattern=artifacts[2]["cluster_names"][int(row.cluster)]
            text=parent_xai_view({"current_pattern":pattern,"enough_data":True,"xai":{"status":"available",
                    "pattern":{"pattern":pattern,"session_count":int(row.n),"feature_contributions":features}}})["explanation"]
        elif state=="source_sensitive":
            text="Conversation length influenced the model match. The recorded emotion labels provide limited support for a specific interpretation."
        else:
            text="The recorded sessions do not support a reliable specific interpretation for this period."
        examples[state]={"n":int(row.n),"observation":text,"feature_values":{
            f:float(row[f"feature_{f}"]) for f in f1.FEATURES}}
    print("Fresh evaluation finished; measuring runtime",flush=True)
    timing=runtime(obs,artifacts,cfg)
    assert protected()==start
    result={"cohort":{"children":n,"sessions":len(obs),"nominal_windows":n*8,"qualifying_windows":len(frame),
                      "ineligible_nominal":n*8-len(frame)},
            "selected":name,"scores":scores,"matched":comparison,"paired":paired,"slices":slices,
            "risk_curves":curves(frame,cfg),"by_generator_curves":{g:curves(group,cfg) for g,group in frame.groupby("generator")},
            "states":frame.state.value_counts().to_dict(),"examples":examples,
            "reasons":{"source_flagged":len(source_stress),"source_specific":critical_source_accepted,
                       "source_large_margin":int((frame.source&large).sum()),
                       "cluster3_zero_unclear":int((frame.cluster.eq(3)&frame.p_unclear.eq(0)).sum()),
                       "existing_explanation_ineligible":int(frame.dominant.lt(0).sum()),
                       "supported_assignment_withheld_specific":int((a&~x).sum())},
            "margin_analysis":{"spearman":correlated,"discrimination_auc":discriminators},
            "numeric_probe":numeric,"ordinary_residual":{"clean":frame.residual.max(),"external":frame.attrs["external_max_residual"]},
            "runtime":timing,"gates":gates,"lock_sha256":io.digest(OUT/"selection_lock.json"),
            "output_sha256":{p.name:io.digest(p) for p in OUT.iterdir() if p.name!="results.json"}}
    io.write_json(OUT/"results.json",result)
    print("Step 05 results saved",flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
