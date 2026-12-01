"""Compare historical and active reporting on a once-locked fresh synthetic cohort."""
import json
import math
from hashlib import sha256
import random
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import beta
from threadpoolctl import threadpool_limits

from component4_profiling_xai.experiments.function01_step07b import run as prior
from component4_profiling_xai.experiments.function01_step04 import run as temporal
from component4_profiling_xai.experiments.function01_step08 import benchmark as runtime
from ui import emotional_evidence, overview_summary, services
from . import audit

HERE, OUT, ROOT = audit.HERE, audit.OUT, audit.ROOT
old, data, base, f1 = prior.old, prior.old.data, prior.old.base, runtime.f1
CFG = json.loads((HERE / "protocol.json").read_text())
ARMS = CFG["arms"]


def historical_config():
    read = lambda module, name: json.loads((module.OUT / name).read_text())
    previous = read(prior, "results.json")
    baseline = json.loads((HERE.parent / "function01_step02" / "generated" / "results.json").read_text())
    return previous, baseline["manifest"]["protocol"], read(old, "selection_lock.json")["selected"]


def source_hashes():
    paths = [p for p in HERE.glob("*") if p.suffix in (".py", ".json") and p.name != "selection_lock.json"]
    for step in ("02", "04", "07", "07b", "08"):
        paths += list((HERE.parent / f"function01_step{step}").glob("*.py"))
    paths += [ROOT / name for name in ("ui/services.py", "ui/parent_guidance_view.py",
              "ui/emotional_evidence.py", "ui/overview_summary.py",
              "ui/dashboard_pages/emotional_pattern.py",
              "component4_profiling_xai/src/emotional_pattern.py")]
    return {p.relative_to(ROOT).as_posix(): audit.digest(p) for p in sorted(set(paths))}


def lock():
    initial = audit.verify()
    assert (OUT / "historical_objects.json").is_file()
    previous, generator, rule = historical_config()
    assert all(previous["gates"].values())
    assert (previous["cohort"]["children"], previous["cohort"]["snapshots"]) == (240, 720)
    established = json.loads((prior.HERE / "protocol.json").read_text())
    for final, past in {
        "minimum_supported_retention": "minimum_supported_explanation_retention",
        "minimum_facts_retention": "minimum_facts_retention",
        "minimum_unsupported_reduction": "minimum_primary_gain",
        "minimum_supported_yield_gain": "additional_supported_explanation_gain",
        "minimum_retention_gain": "minimum_retention_gain",
        "maximum_e3_risk_increase": "maximum_e3_risk_increase",
        "maximum_e1_risk_increase": "maximum_e1_risk_increase",
    }.items():
        assert CFG[final] == established[past]
    required = CFG["familywise_alpha"] / CFG["primary_comparisons"]
    size = CFG["children"]
    projected = previous["results"]["E3-M"]["all"]["supported_available"] * size / 240
    record = {"config": CFG, "head": initial["head"], "generator": generator, "E3": rule,
              "source_sha256": source_hashes(), "initial_audit_sha256": audit.digest(OUT / "initial_integrity.json"),
              "historical_object_search_sha256": audit.digest(OUT / "historical_objects.json"),
              "projected_supportable": projected, "projected_retention_gain": previous["paired"]["E3"]["retention_gain"],
              "projected_unsupported_gain_sd": previous["paired"]["E0"]["unsupported_reduction"]["sd"],
              "projected_zero_event_upper": 1 - required ** (1 / size)}
    path = HERE / "selection_lock.json"
    if path.exists():
        assert json.loads(path.read_text()) == record
    else:
        path.write_text(json.dumps(record, indent=2), encoding="utf-8")


def load_lock():
    record = json.loads((HERE / "selection_lock.json").read_text())
    assert record["source_sha256"] == source_hashes() and record["config"] == CFG
    assert record["initial_audit_sha256"] == audit.digest(OUT / "initial_integrity.json")
    assert record["historical_object_search_sha256"] == audit.digest(OUT / "historical_objects.json")
    assert record["head"] == audit.verify()["head"]
    return record


def history_hashes(frame):
    hashes = set()
    for _, rows in frame.groupby("child_id"):
        columns = ["timestamp", "emotional_state", "self_regulation_shown", "dialogue_turns", "arrival"]
        normalized = rows[columns].sort_values(columns).to_csv(index=False).encode()
        hashes.add(sha256(normalized).hexdigest())
    return hashes


def generate(record):
    obs, ref = data.generate("step09", CFG["children"], CFG["seed"], record["generator"])
    data.validate(obs, ref, "step09", record["generator"])
    train = pd.read_csv(f1.ARTIFACT_DIR.parent / "data" / "educator_sessions.csv")
    previous_ids = set(train.child_id)
    previous_histories = set()
    audited = []
    for step in ("02", "03", "04", "05", "06", "07", "07b"):
        for path in (HERE.parent / f"function01_step{step}" / "generated").glob("*observed.csv.gz"):
            df = pd.read_csv(path, parse_dates=["timestamp", "arrival"])
            previous_ids.update(df.child_id)
            previous_histories.update(history_hashes(df))
            audited.append(path.name)
    assert not set(ref.child_id) & previous_ids
    uniq = history_hashes(obs)
    assert len(uniq) == obs.child_id.nunique() and not uniq & previous_histories
    scheduled = ((obs.timestamp - data.START).dt.days // 14)
    counts = obs.groupby([obs.child_id, scheduled]).size()
    after_gap = obs.merge(ref[["child_id", "gap_start_day", "observation_start_day"]], on="child_id")
    event_day = (after_gap.timestamp - data.START).dt.days
    assert not ((event_day >= after_gap.gap_start_day) & (event_day < after_gap.gap_start_day + 10)).any()
    assert (event_day >= after_gap.observation_start_day).all()
    assert set(data.model_input(obs)) == set(f1.REQUIRED_COLUMNS)
    old.io.save(obs, OUT / "fresh_observed.csv.gz")
    old.io.save(ref, OUT / "fresh_reference.csv")
    audit.save("cohort", {"children": len(ref), "sessions": len(obs), "observation_days": record["generator"]["days"],
        "snapshots": len(ref)*len(CFG["cutoffs"]), "calendar_windows": len(ref)*8,
        "qualifying_calendar": int((counts >= 3).sum()), "sparse_calendar": int((counts < 3).sum()),
        "empty_calendar": len(ref)*8-len(counts), "cells": ref.groupby(["generator","scenario"]).size().unstack().to_dict(),
        "late_over_24h": int((obs.arrival-obs.timestamp >= pd.Timedelta(days=1)).sum()),
        "previous_observation_files": len(audited), "previous_children": len(previous_ids),
        "unique_new_histories": len(uniq), "previous_history_overlap": 0})
    return obs, ref


def independent_snapshot(report, rows, cutoff):
    period = (report["xai"]["pattern"] or {}).get("analysis_period", {})
    if period.get("source") == "latest_reliable_window":
        start = pd.Timestamp(period["start"], tz="UTC")
        end = start + pd.Timedelta(days=14)
        selected = rows[(rows.timestamp >= start) & (rows.timestamp < end)]
        stale = bool(rows.timestamp.ge(end).any() or cutoff >= end + pd.Timedelta(days=14))
    else:
        selected, stale = rows, False
    scope = (period["start"], period["end"]) if period else old.start_end(rows) if len(rows) else ("", "")
    earlier = None
    if len(report["timeline"]) >= 2:
        date = report["timeline"][0]["date"]
        start = pd.Timestamp(date, tz="UTC")
        section = rows[rows.timestamp.ge(start) & rows.timestamp.lt(start + pd.Timedelta(days=14))]
        earlier = (old.count_rows(section), date, (start + pd.Timedelta(days=13)).date().isoformat())
    return dict(report=report, counts=old.count_rows(selected), scope=scope, stale=stale, earlier=earlier, selected=selected)


def audit_reports(obs, refs, rule, artifacts):
    indexed = dict(iter(obs.groupby("child_id")))
    frame = {name: [] for name in ARMS}
    parity, maximum_residual, late_excluded, checks = [], 0.0, 0, 0
    for i, ref in enumerate(refs.itertuples(index=False)):
        available = indexed[ref.child_id]
        for day in CFG["cutoffs"]:
            cutoff = data.START + pd.Timedelta(days=day)
            eligible = data.available(available, cutoff)
            late_excluded += int((available.timestamp.lt(cutoff) & available.arrival.ge(cutoff)).sum())
            assert eligible.timestamp.lt(cutoff).all() and eligible.arrival.lt(cutoff).all()
            rows = f1.clean_sessions(data.model_input(eligible))
            report, deployed, scope, history = emotional_evidence.parent_report(rows, ref.child_id, cutoff=cutoff)
            snap = independent_snapshot(report, rows, cutoff)
            oracle = old.reference_judgment(snap, artifacts)
            x = report["xai"]["pattern"] or {}
            if x:
                residual = abs(sum(term["contribution"] for term in x["feature_contributions"]) - x["distance_margin"])
                maximum_residual = max(maximum_residual, residual)
            reference = prior.view(snap, "E3-M", rule)
            if deployed != reference or scope != snap["scope"]:
                parity.append((ref.child_id,day,"E3-M"))
            if i < 20:
                unordered = available.sample(frac=1, random_state=i+day)
                future = available.iloc[:1].assign(timestamp=cutoff+pd.Timedelta(days=1),
                                                   arrival=cutoff+pd.Timedelta(days=2), session_id="future-probe")
                changed = pd.concat([unordered, future], ignore_index=True)
                reordered = data.model_input(data.available(changed, cutoff))
                if emotional_evidence.parent_report(reordered, ref.child_id, cutoff=cutoff) != (report,deployed,scope,history):
                    parity.append((ref.child_id,day,"order_or_future"))
                checks += 1
            candidates = {"M0": old.validate(snap, old.Rule("E0")), "M1":old.validate(snap,old.Rule("E1")),
                          "M2":prior.view(snap,"E3",rule), "M3":deployed}
            for arm, view in candidates.items():
                basic = old.audit(snap, view, oracle)
                extra = prior.extended_audit(snap, view, oracle, artifacts)
                frame[arm].append(dict(child_id=ref.child_id,generator=ref.generator,scenario=ref.scenario,
                    day=day,n=oracle["n"],cluster=x.get("assigned_cluster"),fidelity=oracle["fidelity"],
                    model_parity=oracle["model_parity"],stale=snap["stale"],source=oracle["source"],
                    sparse=oracle["n"]<=3,mixed=snap["counts"].count(max(snap["counts"]))>1
                    or max(snap["counts"])*2<oracle["n"],history=snap["earlier"] is not None,
                    extended_unsupported=basic["unsupported"] or extra["wrong_interaction"],**basic,**extra))
        if (i+1)%100 == 0:
            print("production children", i+1, flush=True)
    result = {arm:pd.DataFrame(items) for arm, items in frame.items()}
    for arm, table in result.items():
        old.io.save(table, OUT / f"{arm}_audit.csv.gz")
    return result, dict(mismatches=parity, snapshot_checks=len(result["M3"]), invariance_checks=checks,
                        late_exclusions=late_excluded,max_residual=maximum_residual)


def intervals(dataframes):
    summary = {arm:prior.overview(frame) for arm,frame in dataframes.items()}
    comparisons = {}
    a = dataframes["M3"]
    rng = np.random.default_rng(CFG["bootstrap_seed"])
    paired = {"M0_risk":("M0","extended_unsupported","reduce"), "M1_yield":("M1","supported_explanation","gain"),
              "M2_retention":("M2","supported_explanation","retention"),
              "M2_risk":("M2","extended_unsupported","reduce")}
    alpha = CFG["familywise_alpha"]/CFG["primary_comparisons"]
    for name,(arm,column,kind) in paired.items():
        other = dataframes[arm]
        assert a[["child_id","day"]].equals(other[["child_id","day"]])
        assert a.supported_available.equals(other.supported_available)
        divisor = a.supported_available.astype(int) if kind == "retention" else pd.Series(1,index=a.index)
        delta = a[column].astype(int)-other[column].astype(int)
        if kind == "reduce":
            delta = -delta
        totals = pd.DataFrame(dict(child=a.child_id, delta=delta, divisor=divisor)).groupby("child").sum().to_numpy()
        count = len(totals)
        draws = totals[rng.integers(count,size=(CFG["bootstrap_resamples"],count))].sum(axis=1)
        ratios = np.divide(draws[:,0],draws[:,1],out=np.zeros(len(draws)),where=draws[:,1]>0)
        comparisons[name] = dict(children=count,estimate=totals[:,0].sum()/totals[:,1].sum(),
            ci95=np.quantile(ratios,[.025,.975]).tolist(), familywise_one_sided_lower=float(np.quantile(ratios,alpha)))
    observed = int(a.groupby("child_id").extended_unsupported.any().sum())
    extra = int((a.extended_unsupported & ~dataframes["M2"].extended_unsupported).groupby(a.child_id).any().sum())
    n = a.child_id.nunique()
    return summary, comparisons, {"children":n,"affected":observed,
        "upper95":float(beta.ppf(.95,observed+1,n-observed)) if observed<n else 1.0,
        "incremental_affected":extra,"adjusted_upper":float(beta.ppf(1-alpha,extra+1,n-extra)) if extra<n else 1.0}


def subgroup(frame):
    frame = frame.assign(count_band=pd.cut(frame.n,[-1,2,3,4,7,np.inf],labels=["0-2","3","4","5-7","8+"]))
    result = {}
    for key in CFG["subgroups"]:
        result[key] = {}
        for name, part in frame.groupby(key,observed=True,dropna=False):
            eligible = int(part.supported_available.sum())
            count = part.child_id.nunique()
            positive = int(part.groupby("child_id").extended_unsupported.any().sum())
            result[key][str(name)] = {"children":count,"snapshots":len(part),"eligible":eligible,
                "retained":int(part.supported_explanation.sum()),"unsupported":int(part.extended_unsupported.sum()),
                "upper_child_risk_95":float(beta.ppf(.95,positive+1,count-positive)) if positive<count else 1.0,
                "interaction_only":int(part.interaction_attribution.sum())}
    return result


def main():
    from . import secondary

    record = load_lock()
    if (OUT / "fresh_observed.csv.gz").exists() or (OUT / "fresh_reference.csv").exists():
        obs, refs = temporal.read_partition(OUT,"fresh")
        generated = data.generate("step09", CFG["children"], CFG["seed"], record["generator"])
        for actual, expected in zip((obs,refs),generated):
            pd.testing.assert_frame_equal(actual,expected,check_dtype=False)
    else:
        obs, refs = generate(record)
    artifacts = f1.load_artifacts()
    rule = old.Rule(**record["E3"])
    frames, replay = audit_reports(obs,refs,rule,artifacts)
    audit.save("production_replay", replay)
    metrics, pairs, risk = intervals(frames)
    m3 = frames["M3"]
    s = metrics["M3"]
    overlap = {key:int(value.sum()) for key,value in {
        "both":m3.supported_explanation & frames["M2"].supported_explanation,
        "new":m3.supported_explanation & ~frames["M2"].supported_explanation,
        "lost":~m3.supported_explanation & frames["M2"].supported_explanation,
        "neither":m3.supported_available & ~(m3.supported_explanation | frames["M2"].supported_explanation)}.items()}
    gates = {
        "retention":s["supported_retention"]>=CFG["minimum_supported_retention"],
        "facts":s["retention"]>=CFG["minimum_facts_retention"],
        "E0_unsupported_gain":pairs["M0_risk"]["estimate"]>=CFG["minimum_unsupported_reduction"] and pairs["M0_risk"]["familywise_one_sided_lower"]>0,
        "E1_supported_yield":pairs["M1_yield"]["estimate"]>=CFG["minimum_supported_yield_gain"] and pairs["M1_yield"]["familywise_one_sided_lower"]>0,
        "E1_noninferiority":risk["upper95"]<=CFG["maximum_e1_risk_increase"] and not frames["M1"].extended_unsupported.any(),
        "E3_retention_gain":pairs["M2_retention"]["estimate"]>=CFG["minimum_retention_gain"] and pairs["M2_retention"]["familywise_one_sided_lower"]>0,
        "E3_noninferiority":risk["adjusted_upper"]<=CFG["maximum_e3_risk_increase"] and risk["incremental_affected"]==0,
        "fidelity":s["fidelity_failures"]==s["model_disagreements"]==s["wrong_term"]==s["wrong_interaction"]==0,
        "production_replay":not replay["mismatches"],
    }
    audit.save("reporting",dict(arms=metrics,paired=pairs,risk=risk,overlap=overlap,subgroups=subgroup(m3),gates=gates))
    secondary.main(obs,refs,artifacts,record)
    audit.verify()
    print(gates, flush=True)


if __name__ == "__main__":
    import sys
    with threadpool_limits(limits=1):
        {"lock":lock,"run":main}[sys.argv[1]]()
