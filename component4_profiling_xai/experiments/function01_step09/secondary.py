"""Frozen-model geometry, source and temporal probes, and runtime replication."""
from collections import Counter
import json
import random
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from component4_profiling_xai.experiments.function01_step08 import evaluate as runtime_eval
from ui import emotional_evidence, overview_summary, parent_guidance_view, services
from . import evaluate as e

audit, base, data, f1, old = e.audit, e.base, e.data, e.f1, e.old


def geometry(rows, artifacts):
    whole = dict(iter(rows.groupby("child_id")))
    groups = base.window_groups(rows,14)
    eligible = {key:frame for key,frame in groups.items() if len(frame)>=3}
    scores = base.score(eligible,artifacts)
    parity = base.parity(eligible,scores,artifacts,limit=60)
    whole_scores = base.score(whole,artifacts)
    occupied = sum(int(frame.window.max())+1 for _,frame in base.windows(rows,14).groupby("child_id"))
    result = {"whole":base.geometry(whole_scores,artifacts),"window":base.geometry(scores,artifacts),
              "windows_since_first":occupied,"qualifying":len(eligible),"sparse":len(groups)-len(eligible),
              "empty":occupied-len(groups)}
    for key,frame in (("whole",whole_scores),("window",scores)):
        result[key]["assigned_squared_distance"] = base.quantiles(pd.Series(
            frame[[f"d{i}" for i in range(4)]].to_numpy()[np.arange(len(frame)),frame.cluster]))
        result[key]["alternate_squared_distance"] = base.quantiles(pd.Series(
            frame[[f"d{i}" for i in range(4)]].to_numpy()[np.arange(len(frame)),frame.alternative]))
    return result, eligible, scores, whole_scores


def controls(artifacts,rule):
    original = old.validate
    def deployed(snap,policy):
        return emotional_evidence.validated_view(snap) if policy.arm=="E3" else original(snap,policy)
    with patch.object(old,"validate",deployed):
        established = old.controlled(artifacts,rule)
    failures = [name for name,row in established.items() if row["E3"]["audit"]["unsupported"]]
    observed = {}
    for name, labels, turns, flag, days in (
        ("base", ["calm"]*8, 2, False, list(range(8))),
        ("increase_turns", ["calm"]*8, 6, False, list(range(8))),
        ("decrease_turns", ["calm"]*8, 1, False, list(range(8))),
        ("flag_only", ["calm"]*8, 2, True, list(range(8))),
        ("frequency_only", ["calm"]*4, 2, False, list(range(4))),
        ("mixed_three", ["calm","defensive","distressed"], 2, False, list(range(3))),
        ("unanimous_three", ["calm"]*3, 2, False, list(range(3))),
        ("four_supported", ["calm"]*4, 2, False, list(range(4))),
        ("mixed_four", ["calm","calm","defensive","distressed"], 4, False, list(range(4))),
        ("extreme", ["calm"]*8, 10**15, False, list(range(8))),
        ("earlier_and_sparse", ["calm"]*4+["unclear"], 2, False, [0,1,2,3,18]),
        ("fallback", ["calm"]*4, 2, False, [0,14,28,42]),
    ):
        rows = pd.DataFrame(dict(child_id="fixture",session_id=[str(i) for i in range(len(labels))],
            emotional_state=labels,dialogue_turns=turns,self_regulation_shown=flag,
            timestamp=[data.START+pd.Timedelta(days=day) for day in days]))
        report, view, scope, history = emotional_evidence.parent_report(rows,"fixture")
        snap = e.independent_snapshot(report,f1.clean_sessions(rows),data.START+pd.Timedelta(days=max(days)+1))
        oracle = old.reference_judgment(snap,artifacts)
        rubric = old.audit(snap,view,oracle)
        extra = e.prior.extended_audit(snap,view,oracle,artifacts)
        overview = overview_summary.emotional_summary(rows,"fixture")
        pattern = report["xai"]["pattern"] or {}
        coherent = (overview.message,overview.change,overview.related)==(view["label"],view["temporal"],view["guidance"])
        offline = e.runtime.offline(lambda: emotional_evidence.parent_report(rows,"fixture"))==(report,view,scope,history) if name=="base" else None
        if rubric["unsupported"] or extra["wrong_interaction"] or not coherent or offline is False:
            failures.append(name)
        observed[name] = dict(view=view,scope=scope,cluster=pattern.get("assigned_cluster"),
            margin=pattern.get("distance_margin"),terms=pattern.get("feature_contributions"),
            oracle=oracle,overview_agreement=coherent,offline=offline,audit=rubric,interaction=extra)
    audit.save("controls",{"original":established,"active":observed,"failures":failures})


def main(obs,refs,artifacts,record):
    clean = f1.clean_sessions(data.model_input(obs))
    fresh,groups,scores,whole = geometry(clean,artifacts)
    training = pd.read_csv(f1.ARTIFACT_DIR.parent/"data"/"educator_sessions.csv")
    original,_,_,_ = geometry(f1.clean_sessions(training),artifacts)
    baseline = json.loads(((e.HERE.parent/"function01_step02"/"generated")/"results.json").read_text())
    labels = refs.set_index("child_id").generator
    fresh["generator_window"] = {str(k):v.cluster.value_counts().to_dict() for k,v in scores.groupby(
        scores.index.get_level_values(0).map(labels))}
    fresh["generator_whole"] = {str(k):v.cluster.value_counts().to_dict() for k,v in whole.groupby(whole.index.map(labels))}
    fresh["session_count_window"] = {str(k):v.cluster.value_counts().to_dict() for k,v in scores.groupby(pd.cut(
        scores.n,[2,3,4,7,np.inf]),observed=True)}
    audit.save("geometry",dict(training=original,baseline_whole=baseline["whole"],baseline_window=baseline["lengths"]["14"],fresh=fresh))
    control = json.loads((e.temporal.HERE/"protocol.json").read_text())
    table = e.temporal.tableau(obs,refs,control,use_t0=True)
    trace = e.temporal.trace(table,None,control,"T0")
    episodes = e.temporal.cases(trace,refs,control)
    tm = e.temporal.metrics(trace,episodes,control)
    tm.update(missed=tm["sustained_n"]-tm["detected"], insufficient=1-tm["coverage"],
              snapshots=len(trace), stable_signals=int(trace[trace.child_id.isin(refs[refs.scenario=="stable"].child_id)].signal.sum()))
    old.io.save(trace.drop(columns="evidence"),e.OUT/"T0_trace.csv.gz")
    audit.save("temporal",tm)
    cfg = {**record["generator"],"perturbation_seed":e.CFG["perturbation_seed"],"bootstrap_seed":e.CFG["bootstrap_seed"]}
    pilot = json.loads(((e.HERE.parent/"function01_step02"/"generated")/"pilot_lock.json").read_text())
    frame = base.perturbation_results(groups,scores,artifacts,refs,pilot["near_boundary_margin"],cfg)
    full = base.perturb_summary(frame,cfg)
    frame = frame.assign(nonretained=~frame.eligible | frame.flip.eq(True),
                         band=pd.cut(frame.n,[2,3,4,7,np.inf]))
    for name,result in full.items():
        part = frame[frame.kind==name]
        result["nonretention"] = part.nonretained.mean()
        result["subgroups"] = {key:{str(k):{"entries":len(v),"eligibility_loss":1-v.eligible.mean(),
                "nonretention":v.nonretained.mean(),"flip":v.loc[v.eligible,"flip"].astype(float).mean()}
                for k,v in part.groupby(key,observed=True)} for key in ("generator","cluster","band")}
    audit.save("perturbations",full)
    old.io.save(frame,e.OUT/"perturbations.csv.gz")
    controls(artifacts,old.Rule(**record["E3"]))


def runtime():
    e.load_lock()
    r = e.runtime
    rows = dict(r.workloads(8203))
    cfg = runtime_eval.CONFIG
    states = {}
    def md0(frame):
        report = services.emotional_pattern_report(frame,r.CHILD)
        guide = parent_guidance_view.parent_guidance_view(report)
        return (report,guide,parent_guidance_view.emotional_change_view(report,guide),
                parent_guidance_view.parent_xai_view(report))
    for name in (*r.REPRESENTATIVE,"dense-250","dense-500","dense-1000","duration-500","gap"):
        frame = rows[name]
        paths = {"M0":lambda:md0(frame),"M3":lambda:emotional_evidence.parent_report(frame,r.CHILD)}
        for _ in range(cfg["warmups_per_arm"]):
            for action in paths.values():
                action()
        times = {name:[] for name in paths}
        rng = random.Random(202612094)
        for _ in range(cfg["confirmatory_pairs"] if name in r.REPRESENTATIVE else cfg["stress_pairs"]):
            order = list(paths)
            rng.shuffle(order)
            for arm in order:
                times[arm].append(r.elapsed(paths[arm])[1])
        states[name] = {"summary":{k:r.summary(v) for k,v in times.items()},"raw_ms":times,
            "memory":{k:r.memory(v) for k,v in paths.items()},"call_counts_M3":runtime_eval.calls("O0",frame)}
        audit.save("runtime",states)
    with patch.object(r,"save",audit.save):
        r.profile()
        r.cold()


if __name__=="__main__":
    with threadpool_limits(limits=1):
        runtime()
