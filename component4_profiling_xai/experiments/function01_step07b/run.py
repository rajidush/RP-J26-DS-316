"""Step 07B selection and fresh evaluation using the unmodified Step 07 rubric."""

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter
import tracemalloc
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from component4_profiling_xai.experiments.function01_step07 import run as old
from component4_profiling_xai.src import emotional_pattern as f1
from ui import services
from .refinement import refine

HERE=Path(__file__).resolve().parent
OUT=HERE/"generated"
ARMS=("E0","E1","E3","E3-S","E3-M","E3-R")


def protected():
    digest=sha256(old.protected().encode())
    for path in sorted(old.OUT.iterdir()):
        digest.update(path.name.encode()+bytes.fromhex(old.io.digest(path)))
    return digest.hexdigest()


def verify():
    prior,_,_=old.verified_inputs()
    results=json.loads((old.OUT/"results.json").read_text())
    lock=json.loads((old.OUT/"selection_lock.json").read_text())
    assert all(old.io.digest(old.OUT/k)==v for k,v in results["outputs_sha256"].items())
    assert all(old.io.digest(old.HERE/k)==v for k,v in lock["source_sha256"].items())
    assert results["lock_sha256"]==old.io.digest(old.OUT/"selection_lock.json")
    return prior,results,lock,old.Rule(**lock["selected"])


def view(snap,arm,rule):
    if arm in ("E0","E1"):
        return old.validate(snap,old.Rule(arm))
    return refine(snap,arm,old.validate(snap,rule))


def extended_audit(snap,rendered,oracle,artifacts):
    feature=rendered.get("interaction_feature")
    if feature is None:
        return {"interaction_attribution":False,"wrong_interaction":False}
    x=snap["report"]["xai"]["pattern"]
    n=oracle["n"]
    term=x["feature_contributions"][feature]
    rows=snap["selected"]
    actual=float(rows.dialogue_turns.mean() if feature==5 else rows.self_regulation_shown.mean())
    wrong=not (oracle["fidelity"] and oracle["model_parity"] and n>=4 and not snap["stale"]
               and feature in (4,5) and term["contribution"]>0
               and abs(term["observed_value"]-actual)<=1e-12
               and not rendered["specific_pattern"] and not rendered["specific_guidance"])
    return {"interaction_attribution":True,"wrong_interaction":wrong}


def evaluate(cases,arms,rule,artifacts):
    records={arm:[] for arm in arms}
    for child,source,day,snap in cases:
        oracle=old.reference_judgment(snap,artifacts)
        x=(snap["report"].get("xai") or {}).get("pattern") or {}
        for arm in arms:
            rendered=view(snap,arm,rule)
            audit=old.audit(snap,rendered,oracle)
            extra=extended_audit(snap,rendered,oracle,artifacts)
            records[arm].append({"child_id":child,"generator":source,"day":day,"n":oracle["n"],
                "cluster":x.get("assigned_cluster"),"fidelity":oracle["fidelity"],"model_parity":oracle["model_parity"],
                "stale":snap["stale"],"source":oracle["source"],
                "mixed":snap["counts"].count(max(snap["counts"]))>1 or max(snap["counts"])*2<oracle["n"],
                "history":snap["earlier"] is not None,"extended_unsupported":audit["unsupported"] or extra["wrong_interaction"],
                **audit,**extra})
    return {arm:pd.DataFrame(rows) for arm,rows in records.items()}


def overview(frame):
    return {**old.summary(frame),"interaction_attributions":int(frame.interaction_attribution.sum()),
            "wrong_interaction":int(frame.wrong_interaction.sum()),
            "extended_unsupported":int(frame.extended_unsupported.sum())}


def evidence_record(case,arm,rule):
    child,source,day,s=case
    x=s["report"]["xai"]["pattern"]
    original=view(s,"E3",rule)
    selected=view(s,arm,rule)
    return {"child_id":child,"generator":source,"day":day,"dates":s["scope"],"counts":s["counts"],
            "proportions":[n/sum(s["counts"]) for n in s["counts"]],"cluster":x["assigned_cluster"],
            "alternative":x["alternative_cluster"],"margin":x["distance_margin"],
            "contributions":x["feature_contributions"],
            "strongest_support":max(x["feature_contributions"],key=lambda z:z["contribution"]),
            "strongest_opposition":min(x["feature_contributions"],key=lambda z:z["contribution"]),
            "rubric_supportable":True,"original":original,"refined":selected,
            "classification":"retained as narrow attribution" if selected["specific_explanation"] else
                             "withholding retained under candidate safeguards"}


def selected_cases(obs,refs,ids,requested=None):
    sub=refs[refs.child_id.isin(ids)]
    if requested is None:
        return old.make_cases(obs,sub)
    groups=dict(iter(obs[obs.child_id.isin(ids)].groupby("child_id")))
    result=[]
    for row in requested.itertuples(index=False):
        cutoff=old.data.START+pd.Timedelta(days=row.day)
        part=groups[row.child_id]
        part=part[part.timestamp.lt(cutoff)&part.arrival.lt(cutoff)]
        snap=old.snapshot(f1.clean_sessions(old.data.model_input(part)),row.child_id,cutoff)
        result.append((row.child_id,row.generator,int(row.day),snap))
    return result


def root_cases(obs,refs,rule,artifacts):
    frame=pd.read_csv(old.OUT/"fresh_selected_audit.csv.gz")
    missed=frame[frame.supported_available & ~frame.supported_explanation]
    assert len(missed)==63 and missed.reason.value_counts().to_dict()=={"mixed_or_opposing":35,"limited_sample":28}
    cases=selected_cases(obs,refs,set(missed.child_id),missed)
    result=[]
    for case in cases:
        oracle=old.reference_judgment(case[-1],artifacts)
        assert oracle["strong_evidence"] and not old.validate(case[-1],rule)["specific_explanation"]
        row=evidence_record(case,"E3-R",rule)
        row["assessment_by_arm"]={a:{"specific":v["specific_explanation"],"reason":v["reason"]}
            for a in ARMS[3:] if (v:=view(case[-1],a,rule))}
        result.append(row)
    return result


def pair(a,b,cfg):
    summary=old.pair(a,b,cfg)
    eligible=a.supported_available
    assert eligible.equals(b.supported_available)
    child=pd.DataFrame({"child_id":a.child_id,"n":eligible.astype(int),
                        "gain":b.supported_explanation.astype(int)-a.supported_explanation.astype(int)})
    grouped=child.groupby("child_id").sum()
    grouped=grouped[grouped.n.gt(0)]
    rng=np.random.default_rng(cfg["bootstrap_seed"])
    sampling=rng.integers(len(grouped),size=(cfg["bootstrap_resamples"],len(grouped)))
    dif=grouped.gain.to_numpy()[sampling].sum(axis=1)/grouped.n.to_numpy()[sampling].sum(axis=1)
    summary["retention_gain"]={"mean":float(grouped.gain.sum()/grouped.n.sum()),
                               "ci95":np.quantile(dif,[.025,.975]).tolist(),"children":len(grouped)}
    return summary


def controlled(rule,arm,artifacts):
    original=old.validate
    def routed(snap,policy):
        base=original(snap,policy)
        return refine(snap,arm,base) if policy.arm=="E3" else base
    with patch.object(old,"validate",routed):
        result=old.controlled(artifacts,rule)
    added={}
    for key,labels,turns,days in (
        ("three_unanimous",["calm"]*3,2,[0,1,2]),("three_mixed",["calm","distressed","unclear"],2,[0,1,2]),
        ("three_long_turns",["calm"]*3,5,[0,1,2]),("three_opposing",["calm","calm","defensive"],4,[0,1,2]),
        ("four_long_turns",["calm"]*4,5,[0,1,2,3]),
        ("history_vs_sparse",["calm"]*5+["distressed"],2,[0,1,2,3,4,18]),
        ("empty",[],2,[]),
    ):
        frame=pd.DataFrame({"child_id":pd.Series(["fixture"]*len(labels),dtype=str),
            "session_id":pd.Series([str(i) for i in range(len(labels))],dtype=str),
            "timestamp":pd.to_datetime([old.data.START+pd.Timedelta(days=d) for d in days],utc=True),
            "emotional_state":pd.Series(labels,dtype=str),
            "self_regulation_shown":pd.Series([False]*len(labels),dtype=bool),
            "dialogue_turns":pd.Series([turns]*len(labels),dtype=int)})
        snap=old.snapshot(f1.clean_sessions(frame),"fixture")
        truth=old.reference_judgment(snap,artifacts)
        views={name:view(snap,name,rule) for name in ARMS}
        added[key]={name:{"view":out,"original_rubric":old.audit(snap,out,truth),
                          "extended_rubric":extended_audit(snap,out,truth,artifacts)}
                    for name,out in views.items()}
    return {"original_controls":result,"added_controls":added}


def measure(action):
    action()
    values=[]
    for _ in range(20):
        start=perf_counter()
        action()
        values.append((perf_counter()-start)*1e3)
    tracemalloc.start()
    try:
        action()
        peak=tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return {"median_p95_ms":np.percentile(values,[50,95]).tolist(),"peak_python_bytes":peak}


def timing(observed,arm,rule):
    child=observed.groupby("child_id").size().idxmax()
    history=observed[observed.child_id.eq(child)].sort_values("timestamp")
    records={}
    for n in (3,4,12,32,64,100):
        rows=f1.clean_sessions(old.data.model_input(history.iloc[:n]))
        if len(rows)<n:
            continue
        snap=old.snapshot(rows,child)
        ready=view(snap,arm,rule)
        records[n]={
            "E0_report":measure(lambda:services.emotional_pattern_report(rows,child,f1.ARTIFACT_DIR)),
            "E3_validation":measure(lambda:view(snap,"E3",rule)),
            "refined_validation":measure(lambda:view(snap,arm,rule)),
            "E3_full":measure(lambda:view(old.snapshot(rows,child),"E3",rule)),
            "refined_full":measure(lambda:view(old.snapshot(rows,child),arm,rule)),
            "prepared_explanation":measure(lambda:ready["observation"]),
            "prepared_guidance":measure(lambda:(ready["guidance"],ready["question"])),
        }
    return records


def main():
    cfg=json.loads((HERE/"protocol.json").read_text())
    start=protected()
    prior,previous,_,rule=verify()
    artifacts=f1.load_artifacts()
    OUT.mkdir(exist_ok=True)
    dev_obs,dev_refs=old.prior.replay.read_partition(old.OUT,"fresh")
    cal_obs,cal_refs=old.prior.replay.read_partition(old.prior.OUT,"fresh")
    dev=old.prior.replay.split(dev_refs,8,cfg["development_seed"])
    cal=old.prior.replay.split(cal_refs,8,cfg["calibration_seed"])
    assert not set(dev.child_id)&set(cal.child_id)
    roots=root_cases(dev_obs,dev_refs,rule,artifacts)
    old.io.write_json(OUT/"root_causes.json",roots)
    ds=evaluate(old.make_cases(dev_obs,dev),ARMS,rule,artifacts)
    cs=evaluate(old.make_cases(cal_obs,cal),ARMS,rule,artifacts)
    development={k:{"development":overview(ds[k]),"calibration":overview(cs[k]),
                    "calibration_vs_E3":pair(cs["E3"],cs[k],cfg)} for k in ARMS}
    ranking=[]
    for arm in ARMS[3:]:
        s=development[arm]["calibration"]
        p=development[arm]["calibration_vs_E3"]
        gain=p["retention_gain"]
        passed=(s["supported_retention"]>=cfg["minimum_supported_explanation_retention"] and
                s["extended_unsupported"]==0 and gain["mean"]>=cfg["minimum_retention_gain"] and gain["ci95"][0]>0)
        ranking.append((passed,arm))
    viable=[arm for ok,arm in ranking if ok]
    arm=viable[0] if viable else max(ARMS[3:],key=lambda label:development[label]["calibration"]["supported_retention"])
    pilot=pair(cs["E0"],cs[arm],cfg)
    sd=pilot["unsupported_reduction"]["sd"]
    needed=10*math.ceil((1.96*sd/cfg["precision"])**2/10)
    n=max(cfg["fresh_min"],min(cfg["fresh_max"],needed))
    controls=controlled(rule,arm,artifacts)
    old.io.write_json(OUT/"development.json",development)
    old.io.write_json(OUT/"controlled.json",controls)
    lock={"selected":arm,"E3":rule.__dict__,"config":cfg,"fresh_n":n,
          "projected_half_width":1.96*sd/math.sqrt(n),"calibration_sd":sd,"before_cap":needed,
          "development_children":dev.child_id.tolist(),"calibration_children":cal.child_id.tolist(),
          "cutoffs":old.CUTS,"selection":"First passing sparse-only, semantic-only, combined; otherwise highest calibration retention.",
          "extended_rubric":"Interaction-only attribution must reconstruct and match feature value, with no emotional or specific guidance claim. It never contributes to original supported retention.",
          "retention_denominator":"Unchanged Step 07 independently supported report snapshots.",
          "protected_sha256":start,"step09":"not generated or accessed",
          "source_sha256":{p.name:old.io.digest(p) for p in HERE.iterdir() if p.suffix in {".py",".json"}}}
    old.io.write_json(OUT/"selection_lock.json",lock)
    print("Locked",arm,"fresh children",n,flush=True)
    obs,ref=old.data.generate("step07b",n,cfg["fresh_seed"],prior["manifest"]["protocol"])
    assert not set(ref.child_id)&(set(dev_refs.child_id)|set(cal_refs.child_id))
    old.data.validate(obs,ref,"step07b",prior["manifest"]["protocol"])
    old.io.save(obs,OUT/"fresh_observed.csv.gz")
    old.io.save(ref,OUT/"fresh_reference.csv")
    cases=old.make_cases(obs,ref)
    frames=evaluate(cases,("E0","E1","E3",arm),rule,artifacts)
    summaries={}
    for name,f in frames.items():
        old.io.save(f,OUT/f"fresh_{name}_audit.csv.gz")
        f=f.assign(count_band=pd.cut(f.n,[-1,2,3,4,7,np.inf],labels=["0-2","3","4","5-7","8+"]))
        summaries[name]={"all":overview(f),"slices":{by:{str(k):overview(v) for k,v in f.groupby(by,observed=True)}
                                                         for by in ("generator","count_band","cluster","source","mixed","history")}}
    retained=frames[arm].supported_explanation
    base_retained=frames["E3"].supported_explanation
    available=frames["E3"].supported_available
    overlap={"both":int((retained&base_retained).sum()),"new":int((retained&~base_retained).sum()),
             "lost":int((base_retained&~retained).sum()),"neither":int((available&~retained&~base_retained).sum()),
             "introduced_unsupported":int((frames[arm].extended_unsupported&~frames["E3"].extended_unsupported).sum())}
    examples=[evidence_record(cases[i],arm,rule) for i in np.flatnonzero(retained&~base_retained)[:12]]
    compare={label:pair(frames[label],frames[arm],cfg) for label in ("E0","E1","E3")}
    timing_result=timing(obs,arm,rule)
    s=summaries[arm]["all"]
    e0,e1,e3=(compare[k] for k in ("E0","E1","E3"))
    gates={
        "E0_unsupported_gain":e0["unsupported_reduction"]["mean"]>=cfg["minimum_primary_gain"] and e0["unsupported_reduction"]["ci95"][0]>0,
        "E1_noninferiority":e1["unsupported_reduction"]["ci95"][0]>=-cfg["maximum_e1_risk_increase"],
        "E1_supported_yield":e1["supported_gain"]["mean"]>=cfg["additional_supported_explanation_gain"] and e1["supported_gain"]["ci95"][0]>0,
        "E3_noninferiority":e3["unsupported_reduction"]["ci95"][0]>=-cfg["maximum_e3_risk_increase"] and overlap["introduced_unsupported"]==0,
        "E3_retention_gain":e3["retention_gain"]["mean"]>=cfg["minimum_retention_gain"] and e3["retention_gain"]["ci95"][0]>0,
        "retention":s["supported_retention"]>=cfg["minimum_supported_explanation_retention"],
        "facts":s["retention"]>=cfg["minimum_facts_retention"],
        "fidelity":s["fidelity_failures"]==s["model_disagreements"]==s["wrong_term"]==s["wrong_interaction"]==0,
        "critical_controls":all(not v["E3"]["audit"]["unsupported"] for v in controls["original_controls"].values())
          and all(not v[arm]["original_rubric"]["unsupported"] and not v[arm]["extended_rubric"]["wrong_interaction"]
                  for v in controls["added_controls"].values()),
        "runtime":all(v["refined_full"]["median_p95_ms"][1]<=cfg["desktop_report_p95_ms"]
                      and v["refined_validation"]["median_p95_ms"][0]<=cfg["overhead_median_ms"]
                      for v in timing_result.values()),
    }
    assert protected()==start
    old.io.write_json(OUT/"results.json",{"cohort":{"children":n,"sessions":len(obs),"snapshots":len(cases)},
        "selected":arm,"results":summaries,"overlap":overlap,"examples":examples,"paired":compare,"gates":gates,
        "timing":timing_result,"lock_sha256":old.io.digest(OUT/"selection_lock.json"),
        "outputs_sha256":{p.name:old.io.digest(p) for p in OUT.iterdir() if p.name!="results.json"}})
    print("Step 07B results saved",gates,flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
