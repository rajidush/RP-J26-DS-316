"""Locked personal-reference comparison with unchanged production replay."""

from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter
import tracemalloc

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from component4_profiling_xai.experiments.function01_step02 import benchmark as data, evaluate as base, run as io
from component4_profiling_xai.experiments.function01_step04 import run as replay
from component4_profiling_xai.experiments.function01_step04.temporal import counts, visible
from component4_profiling_xai.experiments.function01_step05 import run as step05
from component4_profiling_xai.src import emotional_pattern as f1
from ui import services
from .personal import Policy, assess, comparison, reference, wording

HERE=Path(__file__).resolve().parent
OUT=HERE/"generated"
SIMPLE={
    "previous": Policy("P1",1,history_windows=1,history_sessions=3),
    "P1": Policy("P1",8),
    "P2": Policy("P2",3),
    "P3": Policy("P3",3,"median"),
}
GRID=[
    Policy("P2",2,history_windows=2,history_sessions=8), Policy("P2",4),
    Policy("P2",4,"equal"), Policy("P2",4,history_windows=4,history_sessions=16),
    Policy("P2",3,threshold=.30),Policy("P2",3,threshold=.40),
    Policy("P3",4,"median"),Policy("P3",3,"median",threshold=.30),
    Policy("P4",3),Policy("P4",4,"equal"),Policy("P4",3,threshold=.30),
]


def protected():
    h=sha256(step05.protected().encode())
    for p in sorted(step05.OUT.iterdir()):
        h.update(p.name.encode()+bytes.fromhex(io.digest(p)))
    return h.hexdigest()


def verify():
    old,observed,refs=step05.verify()
    p=step05.OUT
    result=json.loads((p/"results.json").read_text())
    assert all(io.digest(p/name)==digest for name,digest in result["output_sha256"].items())
    assert json.loads((p/"controlled.json").read_text())["lock_sha256"]==result["lock_sha256"]
    return old,observed,refs


def design_table(obs,refs,cfg,production=True):
    # An identical event arriving twice is available from its earliest arrival.
    # Conflicting session payloads still reach the per-cutoff production validator.
    obs=obs.sort_values("arrival",kind="stable").drop_duplicates(subset=f1.REQUIRED_COLUMNS)
    table=replay.tableau(obs,refs,cfg,use_t0=production)
    def enough(rows):
        if not len(rows) or rows[-1].sum()<cfg["minimum_sessions"]:
            return False
        prior_index=np.flatnonzero(rows[:-1].sum(axis=1)>=cfg["minimum_sessions"])
        return (len(prior_index)>=cfg["minimum_history_windows"] and
                rows[prior_index].sum()>=cfg["minimum_history_sessions"] and
                len(rows)-1-prior_index[-1]<=cfg["maximum_history_gap"])
    table["assessable"]=table.calendar.map(enough)
    return table


def trace(table,policy,cfg,anchor="calendar"):
    frame=table[["child_id","day","assessable"]].copy()
    if policy is None:
        frame["status"]=table.T0
        frame["signal"]=table.T0.isin({"improving","worsening"})
        frame["covered"]=table.T0.ne("not enough data")
        frame["evidence"]=None
        frame["update"]="production"
        frame["freeze_age"]=0
    else:
        results=[assess(x,policy,cfg) for x in table[anchor]]
        frame["status"]=[x["state"] for x in results]
        frame["signal"]=frame.status.eq("difference")
        frame["evidence"]=[x["evidence"] for x in results]
        frame["covered"]=frame.evidence.notna()
        frame["update"]=[x["update"] for x in results]
        frame["freeze_age"]=[x["freeze_age"] for x in results]
    return frame


def summarise(frame,refs,cfg):
    cases=replay.cases(frame,refs,cfg)
    summary=replay.metrics(frame,cases,cfg)
    summary["fallback_fraction"]=1-summary["coverage"]
    return summary,cases


def paired(reference_frame,candidate_frame,cfg):
    pairs=replay.compare(reference_frame,candidate_frame,cfg)
    pairs["temporary_increase"]=pairs.pop("temporary_gain")
    temp=pairs["temporary_increase"]
    temp["mean"] *= -1
    temp["ci95"]=[-x for x in temp["ci95"][::-1]]
    return pairs


def contamination(frame,table,refs):
    """Same-day drift toward an observed post-onset composition, conditional on two references.

    Archived references remain unavailable and are tracked in coverage, not scored as zero drift.
    """
    merged=frame.merge(refs[["child_id","scenario","onset_day"]],on="child_id")
    merged=merged[merged.scenario.isin(["abrupt","gradual"])]
    result=[]
    final=table[table.day.eq(112)].set_index("child_id")
    for child,group in merged.groupby("child_id"):
        onset=int(group.onset_day.iloc[0])
        pre=group[(group.day<=onset)&group.evidence.notna()]
        later=group[(group.day>=onset+28)&group.evidence.notna()]
        observed=final.loc[child,"calendar"]
        post=observed[(np.arange(len(observed))*14>=onset+14)].sum(axis=0)
        if pre.empty or not post.sum():
            continue
        q0=np.asarray(pre.evidence.iloc[-1]["q"])
        target=post/post.sum()-q0
        denom=np.linalg.norm(target)
        if denom<1e-12:
            continue
        for row in later.itertuples():
            shift=np.asarray(row.evidence["q"])-q0
            result.append((child,row.day,float(shift@target/denom),
                           float(abs(shift).sum()/2),row.evidence["reference_windows"]))
    return pd.DataFrame(result,columns=["child_id","day","toward_shift","reference_tv","windows"])


def drift_summary(drift,rolling,cfg):
    pair=drift.merge(rolling,on=["child_id","day"],suffixes=("_candidate","_rolling"))
    gain=(pair.toward_shift_rolling-pair.toward_shift_candidate).groupby(pair.child_id).mean()
    return {"candidate_comparisons":len(drift),"rolling_comparisons":len(rolling),
            "common_child_cutoffs":len(pair),"reduction_on_common":base.interval(gain,cfg),
            "candidate_displacement":base.quantiles(drift.reference_tv),
            "candidate_toward_shift":base.quantiles(drift.toward_shift)}


def cutoff_audit(observed,policy,cfg):
    mismatch=event_only=child_fail=total=0
    for child,rows in observed.groupby("child_id"):
        for day in (28,56,84,112):
            cutoff=data.START+pd.Timedelta(days=day)
            a=counts(visible(rows,cutoff),cutoff,data.START,14,"calendar")
            b=counts(visible(rows[rows.timestamp.lt(cutoff)].iloc[::-1],cutoff),cutoff,data.START,14,"calendar")
            c=counts(rows[rows.timestamp.lt(cutoff)],cutoff,data.START,14,"calendar")
            d=counts(visible(observed[observed.child_id.eq(child)],cutoff),cutoff,data.START,14,"calendar")
            expected=assess(a,policy,cfg)
            mismatch+=int(expected!=assess(b,policy,cfg))
            event_only+=int(expected!=assess(c,policy,cfg))
            child_fail+=int(expected!=assess(d,policy,cfg))
            total+=1
    return {"opportunities":total,"future_removal_and_shuffle_mismatches":mismatch,
            "event_only_differences":event_only,"child_isolation_mismatches":child_fail}


def controlled(policy,cfg):
    c=[12,0,0,0]; swap=[0,0,12,0]; mid=[8,0,4,0]; gap=[0,0,0,0]
    fixtures={
        "stable":[c]*7, "abrupt":[c]*4+[swap]*6,"gradual":[c]*4+[[10,0,2,0],mid,[5,0,7,0],swap],
        "temporary":[c]*4+[swap,c,c,c],"recurrent":[c]*4+[swap,c,c,swap,swap,c,c],
        "legitimate_gradual":[c]*4+[[11,0,1,0],[10,0,2,0],[10,0,2,0],[10,0,2,0]],
        "persistent_concerning":[c]*4+[swap]*6,"sparse_current":[c,c,c,c,[1,0,1,0]],
        "missing_burst":[c,c,c,c,gap,gap,gap,swap],
        "unequal_count":[[4,0,0,0],c,[8,0,0,0],c,[6,0,0,0]],
        "relabel":[c,c,c,c,[11,0,1,0]],"cold_start":[gap,gap,c,swap],
        "archived_recovery":[c]*4+[swap]*6+[c,c,c],
    }
    answers={}
    for key,history in fixtures.items():
        values=np.asarray(history)
        answers[key]={name:[assess(values[:i],p,cfg) for i in range(1,len(values)+1)]
                      for name,p in {"selected":policy,"P2":SIMPLE["P2"],"P4":Policy("P4",3)}.items()}
    for key,turns,flag in (("long_turn_only",5,False),("short_turn_only",1,False),
                           ("flag_only",2,True),("frequency_only",2,False)):
        n=[8]*7 if key!="frequency_only" else [8,8,8,8,3,14,5]
        rows=[]
        for w,num in enumerate(n):
            for row in range(num):
                ts=data.START+pd.Timedelta(days=w*14+(row%14),hours=10)
                rows.append(("fixture",f"{w}-{row}",ts,"calm",flag and w>=4,turns if w>=4 else 2,ts))
        records=pd.DataFrame(rows,columns=data.FIELDS)
        clean=f1.clean_sessions(data.model_input(records))
        cutoff=data.START+pd.Timedelta(days=98)
        table=counts(visible(records,cutoff),cutoff,data.START,14,"calendar")
        personal=assess(table,policy,cfg)
        global_rule=f1.build_emotion_trend(clean)["fixture"]
        answers[key]={"comparison":personal,"T0":global_rule["trend"],"cluster_windows":global_rule["windows"]}
    return answers


def timings(obs,policy,cfg):
    child=obs.groupby("child_id").size().idxmax()
    rows=obs[obs.child_id.eq(child)].sort_values("timestamp")
    result={}
    for n in (12,32,64,100):
        chunk=rows.iloc[:n]
        if len(chunk)<n:
            continue
        clean=f1.clean_sessions(data.model_input(chunk))
        cutoff=chunk.timestamp.max().normalize()+pd.Timedelta(days=14)
        hist=counts(visible(chunk,cutoff),cutoff,data.START,14,"calendar")
        h=hist[hist.sum(axis=1)>=3]
        if len(h)<2:
            continue
        k=h[:-1][-policy.length:]
        q=reference(k,policy.weighting)
        model,scaler,meta=f1.load_artifacts()
        vec=f1.build_features(clean)[meta["features"]]
        z=scaler.transform(vec)
        funcs={"load":f1.load_artifacts,"feature_extract":lambda:f1.build_features(clean),
               "global_inference":lambda:model.predict(z),"exact_xai":lambda:f1.explain_pattern(clean),
               "reference":lambda:reference(k,policy.weighting),"compare":lambda:comparison(h[-1],q),
               "update_and_replay":lambda:assess(hist,policy,cfg),
               "production_report":lambda:services.emotional_pattern_report(clean,child,f1.ARTIFACT_DIR),
               "combined_report":lambda:(services.emotional_pattern_report(clean,child,f1.ARTIFACT_DIR),
                                          assess(counts(visible(chunk,cutoff),cutoff,data.START,14,"calendar"),policy,cfg))}
        result[n]={"bounded_history_count_array_bytes":int(k.nbytes),"replayed_window_count_array_bytes":int(hist.nbytes)}
        for key,fn in funcs.items():
            fn()
            elapsed=[]
            for _ in range(18):
                start=perf_counter()
                fn()
                elapsed.append((perf_counter()-start)*1000)
            tracemalloc.start()
            try:
                fn()
                peak=tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            result[n][key]={"ms_median_p95":np.percentile(elapsed,[50,95]).tolist(),"peak_python_bytes":peak}
    return result


def main():
    cfg=json.loads((HERE/"protocol.json").read_text())
    start=protected()
    old,observed,refs=verify()
    cal_obs,cal_ref=replay.read_partition(step05.OUT,"fresh")
    dev_ref=replay.split(refs,12,cfg["development_seed"])
    cal_ref=replay.split(cal_ref,10,cfg["calibration_seed"])
    assert not set(dev_ref.child_id)&set(cal_ref.child_id)
    OUT.mkdir(exist_ok=True)
    dev=design_table(observed[observed.child_id.isin(dev_ref.child_id)],dev_ref,cfg)
    cal=design_table(cal_obs[cal_obs.child_id.isin(cal_ref.child_id)],cal_ref,cfg)
    comparators={"P0":None,**SIMPLE}
    dev_simple={key:summarise(trace(dev,p,cfg),dev_ref,cfg)[0] for key,p in comparators.items()}
    strongest=max(SIMPLE,key=lambda key:dev_simple[key]["timely_recall"])
    ranking=[]
    for p in GRID:
        m,_=summarise(trace(dev,p,cfg),dev_ref,cfg)
        base_s=dev_simple[strongest]
        acceptable=(m["assessable_coverage"]>=cfg["minimum_assessable_coverage"]
                    and m["timely_recall"]>=base_s["timely_recall"]+cfg["minimum_recall_gain"]
                    and m["stable_false"]<=base_s["stable_false"]+cfg["maximum_stable_increase"]
                    and m["temporary_rate"]<=base_s["temporary_rate"]+cfg["maximum_temporary_increase"])
        ranking.append(((acceptable,m["assessable_coverage"]>=cfg["minimum_assessable_coverage"],
                         m["timely_recall"]-m["stable_false"]-m["temporary_rate"]),p,m))
    rank,selected,_=max(ranking,key=lambda x:x[0])
    cal_stats,ep={},{}
    for key,p in {**comparators,"selected":selected}.items():
        cal_stats[key],ep[key]=summarise(trace(cal,p,cfg),cal_ref,cfg)
    estimate=paired(ep[strongest],ep["selected"],cfg)
    sd=estimate["sustained_gain"]["paired_sd"]
    planned=10*math.ceil((1.96*sd/cfg["precision_half_width"])**2/.4/10)
    n=max(cfg["minimum_fresh_children"],min(cfg["maximum_fresh_children"],planned))
    controls=controlled(selected,cfg)
    io.write_json(OUT/"development.json",{"comparators":dev_simple,
        "grid":[{"rank":r,"policy":asdict(p),"metrics":m} for r,p,m in ranking],
        "calibration":cal_stats,"calibration_paired":estimate,"controlled":controls})
    lock={"config":cfg,"selected":asdict(selected),"selected_passed_dev":bool(rank[0]),
          "primary_comparator":strongest,"primary":"paired timely new signal onset within 28 days on sustained abrupt/gradual scenarios",
          "development_children":dev_ref.child_id.tolist(),"calibration_children":cal_ref.child_id.tolist(),
          "fresh_children":n,"required_before_cap":planned,"calibration_sd":sd,
          "projected_half_width":1.96*sd/math.sqrt(.4*n),
          "fallback":"unchanged P0 remains available; missing comparison is never labeled stable",
          "protected_sha256":start,"step09":"not generated or accessed",
          "source_sha256":{p.name:io.digest(p) for p in HERE.iterdir() if p.suffix in {".py",".json"}}}
    io.write_json(OUT/"selection_lock.json",lock)
    print("Locked",asdict(selected),"vs",strongest,"fresh n",n,flush=True)
    config=old["manifest"]["protocol"]
    obs,fresh=data.generate("step06",n,cfg["fresh_seed"],config)
    assert not set(fresh.child_id)&(set(refs.child_id)|set(cal_ref.child_id))
    data.validate(obs,fresh,"step06",config)
    io.save(obs,OUT/"fresh_observed.csv.gz")
    io.save(fresh,OUT/"fresh_reference.csv")
    table=design_table(obs,fresh,cfg)
    methods={**comparators,"selected":selected,"guarded_secondary":Policy("P4",3)}
    stats,episodes,traces,drifts={},{},{},{}
    for key,p in methods.items():
        frame=trace(table,p,cfg)
        summary,e=summarise(frame,fresh,cfg)
        slices={}
        for source,child in e.groupby("generator"):
            slices[source]=replay.metrics(frame[frame.child_id.isin(child.child_id)],child,cfg)
        if p is not None:
            drifts[key]=contamination(frame,table,fresh)
        trace_frame=frame.copy()
        trace_frame["evidence"]=frame.evidence.map(lambda x: json.dumps(x,sort_keys=True) if x else "")
        io.save(trace_frame,OUT/f"fresh_{key}_trace.csv.gz")
        episodes[key],traces[key]=e,frame
        stats[key]={"all":summary,"by_generator":slices}
    comparisons={key:paired(episodes[key],episodes["selected"],cfg) for key in comparators}
    common = traces["selected"].covered & traces[strongest].covered
    common_stats={}
    for key in (strongest,"selected"):
        frame=traces[key].copy()
        frame["signal"] &= common
        common_stats[key]=summarise(frame,fresh,cfg)[0]
    fallback=traces["selected"].copy()
    fallback["signal"]=fallback.signal.where(fallback.covered,traces["P0"].signal)
    fallback["covered"] |= traces["P0"].covered
    fallback_stats=summarise(fallback,fresh,cfg)[0]
    drift={key:drift_summary(frame,drifts["P2"],cfg) for key,frame in drifts.items()}
    guard_trace=traces["guarded_secondary"]
    guard={"update_counts":guard_trace["update"].value_counts().to_dict(),
           "freeze_age_windows":base.quantiles(guard_trace.freeze_age[guard_trace.freeze_age.gt(0)]),
           "archive_cutoffs":int(guard_trace.status.eq("expired_reference").sum())}
    anchor_sensitivity=summarise(trace(table,selected,cfg,anchor="first"),fresh,cfg)[0]
    audit=cutoff_audit(obs,cfg=cfg,policy=selected)
    chosen=traces["selected"]
    evidence=[x for x in chosen.evidence if x is not None]
    max_residual=max(abs(float(np.abs(e["delta"]).sum()/2)-e["tv"]) for e in evidence)
    simplex_error=max(max(abs(sum(e["p"])-1),abs(sum(e["q"])-1)) for e in evidence)
    past_only=all(max(e["reference_windows"])<e["current_window"] for e in evidence)
    examples={}
    for row in chosen.itertuples():
        if row.status not in examples:
            record={"state":row.status,"evidence":row.evidence}
            examples[row.status]={"observation":wording(record),"evidence":row.evidence}
    primary=comparisons[strongest]
    a,b=stats["selected"]["all"],stats[strongest]["all"]
    gates={
        "recall_practical":primary["sustained_gain"]["mean"]>=cfg["minimum_recall_gain"],
        "recall_statistical":primary["sustained_gain"]["ci95"][0]>0,
        "stable_noninferiority":primary["stable_false_increase"]["ci95"][1]<=cfg["maximum_stable_increase"],
        "temporary_noninferiority":primary["temporary_increase"]["ci95"][1]<=cfg["maximum_temporary_increase"],
        "delay":a["delay"]["0.5"] is not None and b["delay"]["0.5"] is not None and a["delay"]["0.5"]-b["delay"]["0.5"]<=cfg["maximum_delay_increase_days"],
        "coverage":a["assessable_coverage"]>=cfg["minimum_assessable_coverage"],
        "source_controls":all(controls[key]["comparison"]["state"]=="no_clear_difference"
                               for key in ("long_turn_only","short_turn_only","flag_only","frequency_only")),
        "cutoff_and_isolation":all(audit[k]==0 for k in ("future_removal_and_shuffle_mismatches","child_isolation_mismatches")) and past_only,
        "fidelity":max(max_residual,simplex_error)<=1e-12,
        "guidance_compatibility":False,
    }
    if selected.kind=="P4":
        gd=drift["selected"]["reduction_on_common"]
        gates["guard_contamination"]=gd["mean"] is not None and gd["mean"]>=cfg["minimum_contamination_reduction"]
        gates["guard_recovery"]=a["recovery_detected"]/max(1,a["temporary_n"])>=stats["P2"]["all"]["recovery_detected"]/max(1,a["temporary_n"])-cfg["maximum_recovery_loss"]
        gates["legitimate_adaptation_established"]=False
    print("Fresh comparison complete; measuring resources",flush=True)
    runtime=timings(obs,selected,cfg)
    assert protected()==start
    io.write_json(OUT/"results.json",{
        "cohort":{"children":n,"sessions":len(obs),"weekly_cutoffs":len(table),"historically_assessable":int(table.assessable.sum())},
        "methods":stats,"comparison":comparisons,"shared_opportunities":int(common.sum()),"common_coverage_metrics":common_stats,
        "fallback_combined":fallback_stats,"reference_drift":drift,"guarded_secondary":guard,
        "first_observation_anchor_sensitivity":anchor_sensitivity,"cutoff_audit":audit,
        "fidelity":{"comparison_residual":max_residual,"simplex_residual":simplex_error,"past_only":past_only},
        "examples":examples,"runtime":runtime,"gates":gates,
        "lock_sha256":io.digest(OUT/"selection_lock.json"),
        "outputs_sha256":{f.name:io.digest(f) for f in OUT.iterdir() if f.name!="results.json"}})
    print("Step 06 results saved",flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
