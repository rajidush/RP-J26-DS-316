"""Child-disjoint development, locked, arrival-aware temporal comparison."""

from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
from time import perf_counter
import tracemalloc

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from component4_profiling_xai.experiments.function01_step02 import benchmark as data
from component4_profiling_xai.experiments.function01_step02 import evaluate as prior
from component4_profiling_xai.experiments.function01_step02 import run as io
from component4_profiling_xai.experiments.function01_step03 import run as step03
from component4_profiling_xai.src import emotional_pattern as f1
from ui import services
from .temporal import Policy, assess, counts, explanation, visible

HERE = Path(__file__).resolve().parent
OUT = HERE / "generated"
INSUFFICIENT = {"insufficient", "not enough data"}
SIGNALS = {"T0": {"improving", "worsening"}, "T1": {"recent"}, "challenger": {"sustained"}}


def protected():
    paths = [Path(f) for f in subprocess.check_output(["git", "ls-files", "-z"]).decode().split("\0") if f]
    paths.extend([*step03.OUT.glob("*"), *(io.HERE/"generated").glob("*"), *io.ARTIFACTS.glob("*")])
    digest = sha256()
    for path in sorted(set(paths)):
        if path.is_file():
            digest.update(path.as_posix().encode() + b"\0" + sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def read_partition(directory, prefix):
    return pd.read_csv(directory/f"{prefix}_observed.csv.gz", parse_dates=["timestamp", "arrival"]), pd.read_csv(
        directory/f"{prefix}_reference.csv"
    )


def split(refs, n_per_cell, seed):
    return refs.groupby(["generator", "scenario"], group_keys=False).sample(
        n=n_per_cell, random_state=seed).reset_index(drop=True)


def tableau(observed, refs, cfg, use_t0=False):
    rows = []
    for day in range(cfg["cutoff_days"], 113, cfg["cutoff_days"]):
        cutoff = data.START + pd.Timedelta(days=day)
        available = visible(observed, cutoff)
        clean = f1.clean_sessions(data.model_input(available))
        grouped = dict(iter(available.groupby("child_id")))
        trends = f1.build_emotion_trend(clean) if use_t0 and len(clean) else {}
        for child in refs.child_id:
            child_rows = grouped.get(child, available.iloc[:0])
            fixed = counts(child_rows, cutoff, data.START, cfg["window_days"], "calendar")
            anchored = counts(child_rows, cutoff, data.START, cfg["window_days"], "first")
            good = fixed.sum(axis=1) >= cfg["minimum_sessions"]
            assessable = len(good) >= 3 and bool(good[-1]) and good[:-1].sum() >= 2
            rows.append((child, day, fixed, anchored, assessable, trends.get(child, {}).get("trend", "not enough data")))
    return pd.DataFrame(rows, columns=["child_id", "day", "calendar", "first", "assessable", "T0"])


def trace(table, policy, cfg, method):
    if policy is None:
        status, evidence = table.T0, [None] * len(table)
    else:
        results = [assess(x, policy, cfg["minimum_sessions"]) for x in table[policy.anchor]]
        status, evidence = zip(*results)
    frame = table[["child_id", "day", "assessable"]].assign(status=list(status), evidence=list(evidence))
    return frame.assign(covered=~frame.status.isin(INSUFFICIENT), signal=frame.status.isin(SIGNALS[method]))


def episode(group, ref, cfg):
    """Count positive runs, credit at most one run per matched reference interval."""
    start = int(ref.onset_day)
    end = start + cfg["horizon_days"]
    signal = group.signal.to_numpy(bool)
    days = group.day.to_numpy()
    edges = days[signal & ~np.r_[False, signal[:-1]]]
    sustained = ref.scenario in {"abrupt", "gradual"}
    timely = edges[(edges >= start) & (edges <= end)]
    temporary_end = start + int(ref.duration_days)
    temp = edges[(edges >= start) & (edges <= temporary_end + cfg["temporary_grace_days"])]
    recovery = days[(days >= temporary_end) & group.status.isin({"temporary", "recovered"}).to_numpy()]
    return {
        "child_id": ref.child_id, "generator": ref.generator, "scenario": ref.scenario,
        "detected": bool(len(timely)) if sustained else None,
        "timely_delay": int(timely[0]-start) if sustained and len(timely) else None,
        "temporary_signal": bool(len(temp)) if ref.scenario == "temporary" else None,
        "recovery_delay": int(recovery[0]-temporary_end) if ref.scenario == "temporary" and len(recovery) else None,
        "signal_runs": len(edges), "matched_runs": int(sustained and len(timely) > 0),
        "stable_false": group.signal.mean() if ref.scenario == "stable" else None,
        "coverage": group.covered.mean(),
        "assessable": int(group.assessable.sum()),
        "covered_assessable": int((group.covered & group.assessable).sum()),
    }


def cases(frames, refs, cfg):
    groups = dict(iter(frames.groupby("child_id", sort=False)))
    return pd.DataFrame([episode(groups[ref.child_id], ref, cfg) for ref in refs.itertuples(index=False)])


def metrics(frame, episodes, cfg):
    sustained = episodes[episodes.detected.notna()]
    temporary = episodes[episodes.temporary_signal.notna()]
    stable = episodes[episodes.stable_false.notna()]
    # Recurrent histories lack a fully annotated sustained episode start and duration list.
    matching = episodes[episodes.scenario.isin(["abrupt", "gradual", "temporary", "stable"])]
    recall = sustained.detected.astype(float).mean()
    precision = matching.matched_runs.sum()/matching.signal_runs.sum() if matching.signal_runs.sum() else None
    return {
        "timely_recall": recall, "episode_precision": precision,
        "episode_f1": 2*precision*recall/(precision+recall) if precision is not None and precision+recall else None,
        "detected": int(sustained.detected.sum()), "sustained_n": len(sustained),
        "temporary_rate": temporary.temporary_signal.astype(float).mean(), "temporary_n": len(temporary),
        "stable_false": stable.stable_false.mean(),
        "coverage": frame.covered.mean(),
        "assessable_coverage": episodes.covered_assessable.sum()/episodes.assessable.sum(),
        "delay": prior.quantiles(sustained.timely_delay.dropna()),
        "recovery_delay": prior.quantiles(temporary.recovery_delay.dropna()),
        "recovery_detected": int(temporary.recovery_delay.notna().sum()),
        "statuses": frame.status.value_counts().to_dict(),
        "by_scenario": episodes.assign(detected=episodes.detected.astype("Float64")).groupby("scenario").agg(detected=("detected", "sum"),
            children=("child_id", "size"), coverage=("coverage", "mean")).to_dict("index"),
    }


def policies(cfg):
    for kind in ("T2", "T3"):
        for measure in cfg["methods"]:
            for threshold in cfg["thresholds"]:
                yield Policy(kind, measure, threshold, cfg["recovery_threshold"], cfg["minimum_direction_cosine"])
    yield Policy("T3", reference="fixed")
    yield Policy("T3", reference="rolling")
    yield Policy("T3", anchor="first")
    yield Policy("T3", persistence=3)


def compare(left, right, cfg):
    columns = {"temporary_gain": "temporary_signal", "sustained_gain": "detected",
               "stable_false_increase": "stable_false"}
    result = {}
    for label, col in columns.items():
        a, b = (x.set_index("child_id")[col].dropna().astype(float) for x in (left, right))
        diff = a-b if label == "temporary_gain" else b-a
        result[label] = prior.interval(diff, cfg)
        result[label]["paired_sd"] = diff.std()
    return result


def gates(summary, baselines, paired, cfg):
    comparisons = {}
    for name in ("T0", "T1"):
        base, diff = baselines[name], paired[name]
        a, b = summary["delay"]["0.5"], base["delay"]["0.5"]
        comparisons[name] = {
            "temporary_practical": diff["temporary_gain"]["mean"] >= cfg["temporary_improvement"],
            "temporary_statistical": diff["temporary_gain"]["ci95"][0] > 0,
            "sustained_noninferiority": diff["sustained_gain"]["ci95"][0] >= -cfg["sustained_noninferiority"],
            "stable_false_noninferiority": diff["stable_false_increase"]["ci95"][1] <= cfg["stable_false_increase"],
            "delay": a is not None and b is not None and a-b <= cfg["max_median_delay_increase_days"],
        }
    return {"comparisons": comparisons,
            "coverage": summary["assessable_coverage"] >= cfg["assessable_coverage"]}


def runtime(observed, challenger, cfg):
    result = {}
    child = observed.groupby("child_id").size().idxmax()
    complete = observed[observed.child_id.eq(child)].sort_values("timestamp")
    for n in (12, 32, 64, 100):
        rows = complete.iloc[:n]
        if len(rows) < n:
            continue
        cutoff = rows.timestamp.max().normalize() + pd.Timedelta(days=14)
        clean = f1.clean_sessions(data.model_input(rows))
        visible_rows = visible(rows, cutoff)
        wide = counts(visible_rows, cutoff, data.START, 14, challenger.anchor)
        functions = {
            "artifact_load": f1.load_artifacts,
            "T0_temporal": lambda: f1.build_emotion_trend(clean),
            "aggregation": lambda: counts(visible_rows, cutoff, data.START, 14, challenger.anchor),
            "challenger_temporal": lambda: assess(wide, challenger),
            "production_report": lambda: services.emotional_pattern_report(clean, child, f1.ARTIFACT_DIR),
            "challenger_sparse": lambda: assess(wide * (np.arange(len(wide)) % 2)[:, None], challenger),
            "research_report_plus_temporal": lambda: (
                services.emotional_pattern_report(clean, child, f1.ARTIFACT_DIR),
                assess(counts(visible_rows, cutoff, data.START, 14, challenger.anchor), challenger)),
        }
        result[n] = {}
        for name, fn in functions.items():
            fn()
            values = []
            for _ in range(24):
                start = perf_counter()
                fn()
                values.append((perf_counter()-start)*1000)
            tracemalloc.start()
            try:
                fn()
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            result[n][name] = {"ms_median_p95": np.percentile(values, [50, 95]).tolist(), "peak_python_bytes": peak}
    return result


def controlled(policy, cfg):
    calm, other, mixed, counter, gap = [8,0,0,0], [0,0,8,0], [4,0,4,0], [0,8,0,0], [0,0,0,0]
    scenarios = {
        "stable": [calm]*6, "isolated": [calm,calm,other], "temporary_recovery": [calm,calm,other,calm,calm],
        "sustained": [calm,calm,other,other,other], "gradual": [calm,calm,[6,0,2,0],mixed,other,other],
        "recurrent": [calm,calm,other,other,calm,calm,other,other],
        "alternating": [calm,calm,other,counter,other,counter],
        "mixed": [mixed]*6, "gap": [calm,calm,other,gap,other,other],
        "sparse": [calm,calm,other,[1,0,1,0]], "cold_start": [gap,gap,calm,other],
        "relabel_noise": [calm,calm,[7,0,1,0],calm],
    }
    results = {name: [assess(np.asarray(history[:i]), policy, cfg["minimum_sessions"])[0]
                      for i in range(1,len(history)+1)] for name,history in scenarios.items()}
    for kind in ("turn_only", "flag_only"):
        source = pd.DataFrame({
            "child_id": "fixture", "session_id": [f"fixture-{i}" for i in range(48)],
            "timestamp": [data.START + pd.Timedelta(days=i//8*14+i%8) for i in range(48)],
            "emotional_state": "calm", "self_regulation_shown": False, "dialogue_turns": 2,
        })
        source["arrival"] = source.timestamp + pd.Timedelta(minutes=5)
        if kind == "turn_only":
            source.loc[24:, "dialogue_turns"] = 5
        else:
            source.loc[24:, "self_regulation_shown"] = True
        result = {}
        for method, rule in (("T1",Policy("T1", reference="adjacent")),("challenger",policy)):
            table = counts(source, data.START+pd.Timedelta(days=84), data.START,14,rule.anchor)
            result[method] = [assess(table[:i],rule)[0] for i in range(1,7)]
        result["T0"] = [f1.build_emotion_trend(f1.clean_sessions(data.model_input(source.iloc[:i*8])))["fixture"]["trend"]
                        for i in range(1,7)]
        results[kind] = result
    return results


def cutoff_audit(fresh, cfg, policy):
    invariance = revisions = total = 0
    for _, rows in fresh.groupby("child_id"):
        for day in (28, 56, 84, 112):
            cutoff = data.START + pd.Timedelta(days=day)
            available = visible(rows, cutoff)
            reversed_prefix = visible(rows[rows.timestamp.lt(cutoff)].iloc[::-1], cutoff)
            first = counts(available, cutoff, data.START, 14, policy.anchor)
            second = counts(reversed_prefix, cutoff, data.START, 14, policy.anchor)
            invariance += int(assess(first, policy) != assess(second, policy))
            revisions += int(assess(first, policy) != assess(
                counts(rows[rows.timestamp.lt(cutoff)], cutoff, data.START, 14, policy.anchor), policy))
            total += 1
    return {"opportunities": total, "changed_after_future_removal_and_shuffle": invariance,
            "event_only_counterfactual_differences": revisions}


def main():
    cfg = json.loads((HERE/"protocol.json").read_text())
    started = protected()
    baseline, observed, refs = step03.read_dev()
    s3 = json.loads((step03.OUT/"results.json").read_text())
    assert all(io.digest(step03.OUT/k)==v for k,v in s3["outputs_sha256"].items())
    cfg_data = baseline["manifest"]["protocol"]
    calibration, calibration_refs = read_partition(step03.OUT, "fresh")
    dev_refs = split(refs, 12, cfg["development_seed"])
    cal_refs = split(calibration_refs, 8, cfg["development_seed"])
    assert not set(dev_refs.child_id) & set(cal_refs.child_id)
    OUT.mkdir(exist_ok=True)
    dev = tableau(observed[observed.child_id.isin(dev_refs.child_id)], dev_refs, cfg, use_t0=True)
    cal = tableau(calibration[calibration.child_id.isin(cal_refs.child_id)], cal_refs, cfg, use_t0=True)
    t1 = Policy("T1", threshold=.35, reference="adjacent")
    rankings, method_data = [], {}
    base_metrics = {}
    for name, policy in (("T0",None),("T1",t1)):
        f = trace(dev, policy, cfg, name)
        base_metrics[name] = metrics(f, cases(f, dev_refs,cfg),cfg)
    for policy in policies(cfg):
        f = trace(dev, policy, cfg, "challenger")
        e = cases(f,dev_refs,cfg)
        score = metrics(f,e,cfg)
        rank = (score["assessable_coverage"] >= cfg["assessable_coverage"],
                score["timely_recall"] >= base_metrics["T0"]["timely_recall"]-cfg["sustained_noninferiority"],
                score["timely_recall"] - score["temporary_rate"] - score["stable_false"])
        rankings.append((rank, policy, score))
    selected = max(rankings,key=lambda item:item[0])[1]
    for name,policy in (("T0",None),("T1",t1),("challenger",selected)):
        f = trace(cal,policy,cfg,name)
        e = cases(f,cal_refs,cfg)
        method_data[name] = (metrics(f,e,cfg),e)
    pairing = {name:compare(method_data[name][1],method_data["challenger"][1],cfg) for name in ("T0","T1")}
    sd = max(pairing[k]["temporary_gain"]["paired_sd"] for k in pairing)
    planned = 10 * math.ceil(5 * (1.96 * sd/cfg["precision_half_width"])**2 / 10)
    n = min(cfg["maximum_fresh_children"],max(cfg["minimum_fresh_children"],planned))
    io.write_json(OUT/"development.json", {"comparators":base_metrics,
        "candidate_grid":[{"policy":asdict(p),"rank":r,"metrics":m} for r,p,m in rankings],
        "calibration":{name:m for name,(m,_) in method_data.items()}, "calibration_paired":pairing,
        "controlled": controlled(selected,cfg)})
    lock = {"config":cfg,"candidate":asdict(selected),"T1":asdict(t1),"fresh_n":n,
        "calibration_temporary_paired_sd":sd,"projected_half_width":1.96*sd/math.sqrt(n/5),
        "development_children":dev_refs.child_id.tolist(),"calibration_children":cal_refs.child_id.tolist(),
        "match":"First rising signal within onset+28 days for sustained; onset through temporary end+14 days for temporary.",
        "T0_mapping":"Improving/worsening operational proxy. T1 threshold crossing proxy. Challenger requires sustained status.",
        "selection":"Lexicographic assessable coverage, T0 recall margin, then recall minus temporary rate minus stable false rate.",
        "protected_sha256":started,"step02_results_sha256":io.digest(io.HERE/"generated"/"results.json"),
        "step03_results_sha256":io.digest(step03.OUT/"results.json"),"step09":"not produced or accessed",
        "source_hashes":{p.name:io.digest(p) for p in HERE.iterdir() if p.suffix in {".py",".json"}}}
    io.write_json(OUT/"selection_lock.json",lock)
    print("Locked",asdict(selected),"fresh children",n,flush=True)
    fresh, fresh_refs = data.generate("step04",n,cfg["fresh_seed"],cfg_data)
    assert not set(fresh_refs.child_id) & (set(refs.child_id)|set(calibration_refs.child_id))
    data.validate(fresh,fresh_refs,"step04",cfg_data)
    io.save(fresh,OUT/"fresh_observed.csv.gz")
    io.save(fresh_refs,OUT/"fresh_reference.csv")
    table = tableau(fresh,fresh_refs,cfg,use_t0=True)
    output, summaries, episode_frames = {}, {}, {}
    for name,policy in (("T0",None),("T1",t1),("challenger",selected)):
        f = trace(table,policy,cfg,name)
        e = cases(f,fresh_refs,cfg)
        summaries[name]=metrics(f,e,cfg)
        episode_frames[name]=e
        slices = {}
        for source,part in e.groupby("generator"):
            slices[source]=metrics(f[f.child_id.isin(part.child_id)],part,cfg)
        output[name]={"all":summaries[name],"generators":slices}
        f["evidence"] = f.evidence.map(lambda x:json.dumps(x,sort_keys=True) if x else "")
        io.save(f,OUT/f"fresh_{name}_trace.csv.gz")
        io.save(e,OUT/f"fresh_{name}_episodes.csv")
    paired = {name:compare(episode_frames[name],episode_frames["challenger"],cfg) for name in ("T0","T1")}
    cutoff = cutoff_audit(fresh, cfg, selected)
    challenger_trace = trace(table, selected, cfg, "challenger")
    expected_insufficient = sum(not len(x) or x[-1].sum() < cfg["minimum_sessions"]
                                for x in table[selected.anchor])
    missing_correct = all(status == "insufficient" for status, x in zip(
        challenger_trace.status, table[selected.anchor]) if not len(x) or x[-1].sum() < cfg["minimum_sessions"])
    examples = {}
    for row in challenger_trace.itertuples(index=False):
        if row.status not in examples:
            examples[row.status] = {"evidence": row.evidence, "statement": explanation(row.status, row.evidence)}
    gate_results = gates(summaries["challenger"],summaries,paired,cfg)
    gate_results["cutoff_invariance"] = cutoff["changed_after_future_removal_and_shuffle"] == 0
    gate_results["missing_handling"] = missing_correct
    gate_results["production_guidance_compatibility"] = False
    print("Fresh comparison complete; measuring desktop runtime",flush=True)
    measurements=runtime(fresh,selected,cfg)
    assert protected()==started
    io.write_json(OUT/"results.json",{"fresh":{"children":n,"sessions":len(fresh),
        "weekly_opportunities":len(table),"assessable":int(table.assessable.sum())},
        "methods":output,"paired":paired,"gates":gate_results,"cutoff_audit":cutoff,
        "missing_or_open_only_opportunities":expected_insufficient,"explanation_examples":examples,
        "runtime":measurements,"lock_sha256":io.digest(OUT/"selection_lock.json"),
        "output_sha256":{f.name:io.digest(f) for f in OUT.iterdir() if f.name!="results.json"}})
    print("Step 04 results saved",flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
