"""Independent record-based rubric and locked fresh comparison."""

from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from time import perf_counter
import tracemalloc

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from component4_profiling_xai.experiments.function01_step02 import benchmark as data, evaluate as base, run as io
from component4_profiling_xai.experiments.function01_step06 import run as prior
from component4_profiling_xai.src import emotional_pattern as f1
from ui import services
from ui.overview_summary import emotional_summary
from ui.parent_guidance_view import parent_xai_view
from .evidence import Rule, validate, text_stats

HERE=Path(__file__).resolve().parent
OUT=HERE/"generated"
ARMS=[Rule("E0"),Rule("E1"),*[Rule(arm,n,s) for arm in ("E2","E3") for n in (4,5) for s in (.50,.60)]]
TARGETS=(2,0,1,3)
CUTS=(56,84,112)


def protected():
    h=sha256(prior.protected().encode())
    for f in sorted(prior.OUT.iterdir()):
        h.update(f.name.encode()+bytes.fromhex(io.digest(f)))
    return h.hexdigest()


def verified_inputs():
    results,obs,ref=prior.verify()
    previous=json.loads((prior.OUT/"results.json").read_text())
    assert all(io.digest(prior.OUT/k)==v for k,v in previous["outputs_sha256"].items())
    assert json.loads((prior.OUT/"diagnostics.json").read_text())["lock_sha256"]==previous["lock_sha256"]
    return results,obs,ref


def count_rows(rows):
    label_counts=Counter(rows.emotional_state)
    return [int(label_counts[label]) for label in f1.EMOTIONS]


def start_end(values):
    return values.timestamp.min().date().isoformat(),values.timestamp.max().date().isoformat()


def snapshot(rows,child,cutoff=None):
    report=services.emotional_pattern_report(rows,child,f1.ARTIFACT_DIR)
    explanation=report.get("xai",{}).get("pattern") or {}
    period=explanation.get("analysis_period") or {}
    if period.get("source")=="latest_reliable_window":
        start=pd.Timestamp(period["start"],tz="UTC")
        end=start+pd.Timedelta(days=14)
        selected=rows[rows.timestamp.ge(start)&rows.timestamp.lt(end)]
        stale=bool(rows.timestamp.ge(end).any() or
                   (cutoff is not None and cutoff>=end+pd.Timedelta(days=14)))
    else:
        selected=rows
        stale=False
    scope=(period["start"],period["end"]) if period else start_end(rows) if len(rows) else ("","")
    earlier=None
    if len(report["timeline"])>=2:
        start=pd.Timestamp(report["timeline"][0]["date"],tz="UTC")
        part=rows[rows.timestamp.ge(start)&rows.timestamp.lt(start+pd.Timedelta(days=14))]
        earlier=(count_rows(part),start.date().isoformat(),(start+pd.Timedelta(days=13)).date().isoformat())
    return {"report":report,"counts":count_rows(selected),"scope":scope,"stale":stale,
            "earlier":earlier,"selected":selected}


def reference_judgment(snap,artifacts):
    """Observed counts and independent signed-distance arithmetic for the audit rubric."""
    selected=snap["selected"]
    counts=count_rows(selected)
    n=len(selected)
    result={"counts":counts,"n":n,"expected_feature":None,"strong_evidence":False,
            "rubric_semantic":False,"source":False,"fidelity":True,"model_parity":True}
    if n<3:
        return result
    x=snap["report"]["xai"]["pattern"]
    model,scaler,meta=artifacts
    values=np.r_[np.array(counts)/n,selected.self_regulation_shown.mean(),selected.dialogue_turns.mean()]
    z=(values-scaler.mean_)/scaler.scale_
    scores=np.einsum("ij,ij->i",z-model.cluster_centers_,z-model.cluster_centers_)
    y=int(x["assigned_cluster"])
    alternative=min((k for k in range(4) if k!=y),key=lambda k:(scores[k],k))
    a,b=model.cluster_centers_[[y,alternative]]
    signed=(a-b)*(2*z-a-b)
    terms=np.array([row["contribution"] for row in x["feature_contributions"]])
    target=TARGETS[y]
    fidelity=bool(np.max(abs(terms-signed))<=1e-12 and abs(terms.sum()-x["distance_margin"])<=1e-12)
    result.update(expected_feature=target,
                  strong_evidence=bool(counts[target]>=2 and counts[target]==max(counts)
                      and counts.count(max(counts))==1 and signed[target]>1e-12 and not snap["stale"]
                      and not x["equal_distance"] and fidelity),
                  rubric_semantic=bool(counts[target]>0 and counts[target]==max(counts)
                      and signed[target]>0 and not snap["stale"]),
                  source=bool(max(signed[4:])>max(signed[:4]) and (counts[target]==0 or signed[target]<=0)),
                  fidelity=fidelity,
                  model_parity=bool(scores[y]<=scores.min()+1e-12 and alternative==x["alternative_cluster"]
                      and [t["feature"] for t in x["feature_contributions"]]==meta["features"]))
    return result


def audit(snap,view,oracle):
    # Directional wellbeing claims require independent evidence absent from the synthetic contract.
    semantic=bool(view["specific_pattern"] and not oracle["rubric_semantic"])
    source=bool(view["specific_pattern"] and oracle["source"])
    temporal=bool(view["direction_claim"])
    guidance=bool(view["specific_guidance"] and
                  (not view["specific_pattern"] or semantic or temporal))
    observed=count_rows(snap["selected"])
    n=len(snap["selected"])
    start,end=snap["scope"]
    expected={(j,k,n,start,end) for j,k in enumerate(observed)} if n else set()
    asserted={tuple(row) for row in view["facts"]}
    # E0's renderer reports at most one observed feature. Recover its actual category/count.
    legacy_wrong=False
    if view["reason"]=="existing" and view["specific_explanation"]:
        text=view["observation"]
        phrases=("were recorded as calm","were recorded as guarded","were recorded as showing distress",
                  "were recorded as unclear")
        match=[i for i,p in enumerate(phrases) if p in text or p.replace("were","was") in text]
        if match:
            i=match[0]
            counts=re.search(r"(\d+) out of (\d+)",text)
            percent=re.search(r"About (\d+)%",text)
            verified=(counts is not None and tuple(map(int,counts.groups()))==(observed[i],n))
            verified |= text.startswith("None of") and observed[i]==0
            verified |= percent is not None and int(percent[1])==round(100*observed[i]/n)
            if verified:
                asserted.add((i,observed[i],n,start,end))
            legacy_wrong=not verified
    wrong_observation=bool(asserted-expected) or legacy_wrong
    wrong_temporal=False
    if view["temporal_fact"] is not None:
        j,old,on,new,nn,ps,pe,cs,ce=view["temporal_fact"]
        before=snap["earlier"]
        wrong_temporal=not(before and (old,on,ps,pe)==(before[0][j],sum(before[0]),before[1],before[2])
                           and (new,nn,cs,ce)==(observed[j],n,start,end))
    wrong_term=bool(view["model_feature"] is not None and
                    (view["model_feature"]!=oracle["expected_feature"] or not oracle["fidelity"] or not oracle["model_parity"]))
    return {"unsupported":semantic or source or temporal or guidance or wrong_observation or wrong_temporal or wrong_term,
            "unsupported_pattern":semantic,"source_unsupported":source,"unsupported_temporal":temporal or wrong_temporal,
            "unsupported_guidance":guidance,"wrong_observation":wrong_observation,"wrong_term":wrong_term,
            "specific":view["specific_pattern"],"explanation":view["specific_explanation"],
            "supported_available":oracle["strong_evidence"],
            "supported_explanation":oracle["strong_evidence"] and view["specific_explanation"] and not wrong_term,
            "fact_total":len(expected),"fact_retained":len(asserted&expected),"temporal_fact":view["temporal_fact"] is not None,
            "reason":view["reason"],**text_stats(view)}


def make_cases(obs,refs):
    indexed=dict(iter(obs[obs.child_id.isin(refs.child_id)].groupby("child_id")))
    out=[]
    for item in refs.itertuples(index=False):
        available=indexed[item.child_id]
        for day in CUTS:
            cutoff=data.START+pd.Timedelta(days=day)
            rows=available[available.timestamp.lt(cutoff)&available.arrival.lt(cutoff)]
            clean=f1.clean_sessions(data.model_input(rows))
            out.append((item.child_id,item.generator,day,snapshot(clean,item.child_id,cutoff)))
    return out


def historical_cases(obs,refs,artifacts):
    """Separate all-window interpretation coverage from the repeated report audit."""
    clean=f1.clean_sessions(data.model_input(obs))
    windows={key:rows for key,rows in base.window_groups(clean,14).items() if len(rows)>=3}
    scored=base.score(windows,artifacts)
    source=refs.set_index("child_id").generator.to_dict()
    out=[]
    for (child,window),rows in windows.items():
        row=scored.loc[(child,window)]
        n=len(rows)
        start=rows.window_start.iloc[0]
        end=start+pd.Timedelta(days=13)
        period={"start":start.date().isoformat(),"end":end.date().isoformat(),
                "source":"latest_reliable_window"}
        cluster=int(row.cluster)
        pattern=artifacts[2]["cluster_names"][cluster]
        report={"enough_data":True,"current_pattern":pattern,"current_since":period["start"],
                "sessions":n,"trend":None,"timeline":[],"severity_change":None,
                "xai":{"status":"available","pattern":{
                    "analysis_period":period,"session_count":n,"pattern":pattern,
                    "assigned_cluster":cluster,"alternative_cluster":int(row.alternative),
                    "distance_margin":float(row.margin),"equal_distance":bool(np.isclose(
                        row[f"d{cluster}"],row[f"d{int(row.alternative)}"],atol=1e-12,rtol=1e-12)),
                    "feature_contributions":[{"feature":f,"observed_value":float(row[f]),
                                              "contribution":float(row[f"c_{f}"])} for f in f1.FEATURES],
                    "top_supporting_features":[]}}}
        snap={"selected":rows,"scope":(period["start"],period["end"]),"earlier":None,
              "stale":False,"counts":count_rows(rows),"report":report}
        out.append((child,source[child],int(window),snap))
    return out


def evaluate(cases,arms,artifacts):
    results={k:[] for k in arms}
    for child,source,day,snap in cases:
        truth=reference_judgment(snap,artifacts)
        x=(snap["report"].get("xai") or {}).get("pattern") or {}
        for key,rule in arms.items():
            view=validate(snap,rule)
            row=audit(snap,view,truth)
            results[key].append({"child_id":child,"generator":source,"day":day,
                                 "n":truth["n"],"cluster":x.get("assigned_cluster"),
                                 "fidelity":truth["fidelity"],"model_parity":truth["model_parity"],
                                 "stale":snap["stale"],**row})
    return {key:pd.DataFrame(rows) for key,rows in results.items()}


def summary(frame):
    facts=frame.fact_total.sum()
    support=frame.supported_available.sum()
    return {"snapshots":len(frame),"qualifying_snapshots":int(frame.cluster.notna().sum()),
            "unsupported_child":frame.groupby("child_id").unsupported.mean().mean(),
            **{k:int(frame[k].sum()) for k in ("unsupported","unsupported_pattern","source_unsupported",
                "unsupported_temporal","unsupported_guidance","wrong_observation","wrong_term","specific",
                "explanation","supported_available","supported_explanation","fact_total","fact_retained","temporal_fact","stale")},
            "retention":frame.fact_retained.sum()/facts if facts else None,
            "supported_retention":frame.supported_explanation.sum()/support if support else None,
            "fidelity_failures":int((~frame.fidelity).sum()),"model_disagreements":int((~frame.model_parity).sum()),
            "text":frame[["words","sentences","jargon","clinical_terms","repeated_sentences"]].mean().to_dict(),
            "reasons":frame.reason.value_counts().to_dict()}


def pair(a,b,cfg):
    result={}
    for key,field,sign in (("unsupported_reduction","unsupported",1),("supported_gain","supported_explanation",-1)):
        old=a.groupby("child_id")[field].mean()
        new=b.groupby("child_id")[field].mean()
        diff=(old-new)*sign
        result[key]=base.interval(diff,cfg)
        result[key]["sd"]=diff.std()
    return result


def key(rule):
    return rule.arm if rule.arm in ("E0","E1") else f"{rule.arm}/{rule.minimum}/{rule.share}"


def timing(cases,rule):
    result={}
    for target in (4,8,16):
        _,_,_,snap=min((case for case in cases if case[3]["report"]["enough_data"]),
                         key=lambda case:abs(sum(case[3]["counts"])-target))
        selected=snap["selected"]
        child=str(selected.child_id.iloc[0])
        functions={"existing_render":lambda:validate(snap,Rule("E0")),
                   "candidate_validation_and_render":lambda:validate(snap,rule),
                   "production_report":lambda:services.emotional_pattern_report(selected,child,f1.ARTIFACT_DIR),
                   "report_plus_candidate":lambda:validate(snapshot(selected,child),rule)}
        result[target]={"actual_sessions":len(selected)}
        for name,fn in functions.items():
            fn()
            values=[]
            for _ in range(20):
                start=perf_counter()
                fn()
                values.append((perf_counter()-start)*1e3)
            tracemalloc.start()
            try:
                fn()
                peak=tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            result[target][name]={"ms_median_p95":np.percentile(values,[50,95]).tolist(),"peak_python_bytes":peak}
    return result


def controlled(artifacts,rule):
    rows=[]
    for label,turn,n in (("calm",2,8),("distressed",2,8),("calm",4,8),("calm",2,3),("calm",2,2)):
        rows.append((f"{label}_{turn}_{n}",[label]*n,[turn]*n,[False]*n,list(range(n))))
    rows.extend([
        ("mixed",list(f1.EMOTIONS)*2,[2]*8,[False]*8,list(range(8))),
        ("older_qualifying_recent_sparse",["distressed"]*8+["calm"],[2]*9,[False]*9,list(range(8))+[18]),
        ("all_history_fallback",["calm"]*4,[2]*4,[False]*4,[0,14,28,42]),
        ("whole_history_gap",["calm"]*8+["distressed"]*8,[2]*16,[False]*16,list(range(8))+list(range(42,50))),
        ("temporary_return",["calm"]*8+["distressed"]*8+["calm"]*8,[2]*24,[False]*24,list(range(8))+list(range(14,22))+list(range(28,36))),
        ("interaction_only",["calm"]*40,[2]*24+[5]*16,[False]*40,[i//8*14+i%8 for i in range(40)]),
        ("flag_only",["calm"]*40,[2]*40,[False]*24+[True]*16,[i//8*14+i%8 for i in range(40)]),
        ("extreme_turns",["calm"]*8,[99]*8,[False]*8,list(range(8))),
    ])
    answer={}
    fixture=None
    for name,labels,turns,flags,days in rows:
        frame=pd.DataFrame({"child_id":"fixture","session_id":[str(i) for i in range(len(days))],
                           "timestamp":[data.START+pd.Timedelta(days=day) for day in days],
                           "emotional_state":labels,"self_regulation_shown":flags,"dialogue_turns":turns})
        s=snapshot(f1.clean_sessions(frame),"fixture")
        truth=reference_judgment(s,artifacts)
        views={}
        for policy in (Rule("E0"),Rule("E1"),rule):
            view=validate(s,policy)
            views[policy.arm]={"view":view,"audit":audit(s,view,truth)}
        actual=emotional_summary(frame,"fixture")
        views["overview_current_matches_detail"]=actual.message==views["E0"]["view"]["label"] if s["report"]["enough_data"] else None
        answer[name]=views
        if name=="calm_2_8":
            fixture=s
    for name in ("tie","near_tie","nonfinite"):
        snap=deepcopy(fixture)
        x=snap["report"]["xai"]["pattern"]
        if name=="nonfinite":
            x["feature_contributions"][0]["contribution"]=float("nan")
        else:
            # Inject the same tie barrier used at the production renderer boundary.
            x["equal_distance"]=True
            x["distance_margin"]=0.0 if name=="tie" else 4e-13
            x["feature_contributions"][0]["contribution"]=(
                x["distance_margin"]-sum(v["contribution"] for v in x["feature_contributions"][1:]))
        truth=reference_judgment(snap,artifacts)
        answer[name]={}
        for policy in (Rule("E0"),Rule("E1"),rule):
            view=validate(snap,policy)
            answer[name][policy.arm]={"view":view,"audit":audit(snap,view,truth)}
        answer[name]["injected_test_fixture"]=True
    return answer


def main():
    cfg=json.loads((HERE/"protocol.json").read_text())
    start=protected()
    prev,obs,refs=verified_inputs()
    cal_obs,cal_refs=prior.replay.read_partition(prior.OUT,"fresh")
    dev_refs=prior.replay.split(refs,10,cfg["development_seed"])
    cal_refs=prior.replay.split(cal_refs,8,cfg["calibration_seed"])
    assert not set(dev_refs.child_id)&set(cal_refs.child_id)
    artifacts=f1.load_artifacts()
    OUT.mkdir(exist_ok=True)
    arms={key(rule):rule for rule in ARMS}
    dev=evaluate(make_cases(obs,dev_refs),arms,artifacts)
    cal=evaluate(make_cases(cal_obs,cal_refs),arms,artifacts)
    development={k:{"development":summary(dev[k]),"calibration":summary(cal[k])} for k in arms}
    chosen=max((k for k in arms if arms[k].arm in ("E2","E3")),
               key=lambda k:(-development[k]["development"]["unsupported_child"],
                             development[k]["development"]["supported_retention"],-arms[k].minimum))
    selected=arms[chosen]
    pilot=pair(cal["E0"],cal[chosen],cfg)
    sd=pilot["unsupported_reduction"]["sd"]
    needed=10*math.ceil((1.96*sd/cfg["precision"])**2/10)
    n=min(cfg["fresh_max"],max(cfg["fresh_min"],needed))
    controls=controlled(artifacts,selected)
    io.write_json(OUT/"development.json",development)
    io.write_json(OUT/"controlled.json",controls)
    lock={"config":cfg,"selected":asdict(selected),"key":chosen,"fresh_children":n,
          "before_cap":needed,"paired_sd":sd,"projected_half_width":1.96*sd/math.sqrt(n),
          "development_children":dev_refs.child_id.tolist(),"calibration_children":cal_refs.child_id.tolist(),
          "cutoffs":CUTS,"primary":"child-weighted snapshot with any unsupported specific claim",
          "additional_benefit":"E1 risk noninferiority plus >=10 pp higher child-weighted supported-explanation yield, with a positive lower confidence bound",
          "rubric":"Independent count/scope reconstruction, factored distance checks, contradiction, and absence of independent wellbeing evidence.",
          "protected_sha256":start,"step09":"not produced or accessed",
          "source_sha256":{p.name:io.digest(p) for p in HERE.iterdir() if p.suffix in {".py",".json"}}}
    io.write_json(OUT/"selection_lock.json",lock)
    print("Locked",chosen,"fresh children",n,flush=True)
    gen_cfg=prev["manifest"]["protocol"]
    fresh,refs=data.generate("step07",n,cfg["fresh_seed"],gen_cfg)
    assert not set(refs.child_id)&(set(dev_refs.child_id)|set(cal_refs.child_id))
    data.validate(fresh,refs,"step07",gen_cfg)
    io.save(fresh,OUT/"fresh_observed.csv.gz")
    io.save(refs,OUT/"fresh_reference.csv")
    cases=make_cases(fresh,refs)
    frames=evaluate(cases,{"E0":Rule("E0"),"E1":Rule("E1"),"selected":selected},artifacts)
    results={}
    for name,frame in frames.items():
        io.save(frame,OUT/f"fresh_{name}_audit.csv.gz")
        band=pd.cut(frame.n,[-1,2,3,4,7,np.inf],labels=["0-2","3","4","5-7","8+"])
        results[name]={"overall":summary(frame),
                       "by_generator":{str(k):summary(v) for k,v in frame.groupby("generator")},
                       "by_count":{str(k):summary(v) for k,v in frame.groupby(band,observed=True)},
                       "by_cluster":{str(k):summary(v) for k,v in frame.groupby("cluster")}}
    paired={k:pair(frames[k],frames["selected"],cfg) for k in ("E0","E1")}
    a=results["selected"]["overall"]
    e0,e1=paired["E0"],paired["E1"]
    gates={
        "e0_gain":e0["unsupported_reduction"]["mean"]>=cfg["minimum_primary_gain"] and e0["unsupported_reduction"]["ci95"][0]>0,
        "e1_semantic_noninferiority":e1["unsupported_reduction"]["ci95"][0]>=-cfg["maximum_e1_risk_increase"],
        "e1_supported_yield_gain":e1["supported_gain"]["mean"]>=cfg["additional_supported_explanation_gain"] and e1["supported_gain"]["ci95"][0]>0,
        "facts_retention":a["retention"]>=cfg["minimum_facts_retention"],
        "supported_explanation_retention":a["supported_retention"]>=cfg["minimum_supported_explanation_retention"],
        "ordinary_fidelity":a["fidelity_failures"]==0 and a["wrong_term"]==0 and a["model_disagreements"]==0,
        "critical_controls":all(not record[selected.arm]["audit"]["unsupported"] for record in controls.values()),
        "production_cross_page_compatibility_verified":False,
    }
    runtime=timing(cases,selected)
    gates["runtime"]=all(v["report_plus_candidate"]["ms_median_p95"][1]<=cfg["desktop_report_p95_ms"]
                         and v["candidate_validation_and_render"]["ms_median_p95"][0]<=cfg["overhead_median_ms"]
                         for v in runtime.values())
    assert protected()==start
    windows=historical_cases(fresh,refs,artifacts)
    historical={k:summary(v) for k,v in evaluate(
        windows,{"E0":Rule("E0"),"E1":Rule("E1"),"selected":selected},artifacts).items()}
    io.write_json(OUT/"results.json",{"cohort":{"children":n,"sessions":len(fresh),"snapshots":len(cases)},
                   "selected":chosen,"results":results,"paired":paired,"gates":gates,"runtime":runtime,
                   "all_qualifying_window_interpretation_coverage":historical,
                   "lock_sha256":io.digest(OUT/"selection_lock.json"),
                   "outputs_sha256":{f.name:io.digest(f) for f in OUT.iterdir() if f.name!="results.json"}})
    print("Step 07 results saved",flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
