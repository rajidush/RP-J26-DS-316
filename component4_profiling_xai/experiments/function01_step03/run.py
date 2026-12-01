"""Lock development choices before creating the fresh comparison cohort."""

from hashlib import sha256
import json
import math
import pickle
from pathlib import Path
from time import perf_counter
import tracemalloc

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from component4_profiling_xai.experiments.function01_step02 import benchmark as generator
from component4_profiling_xai.experiments.function01_step02 import evaluate as baseline
from component4_profiling_xai.experiments.function01_step02 import run as step02
from component4_profiling_xai.src import emotional_pattern as f1
from . import metrics
from .models import ARMS, Candidate, align, fit

HERE = Path(__file__).resolve().parent
OUT = HERE / "generated"


def lock_hash(value):
    return sha256(json.dumps(step02.json_ready(value), sort_keys=True).encode()).hexdigest()


def read_dev():
    source = step02.HERE / "generated"
    result = json.loads((source / "results.json").read_text())
    for name, digest in result["output_fingerprints"].items():
        assert step02.digest(source / name) == digest, name
    assert step02.fingerprints() == result["manifest"]["protected_fingerprints"]
    return result, pd.read_csv(source / "baseline_observed.csv.gz", parse_dates=["timestamp", "arrival"]), pd.read_csv(
        source / "baseline_reference.csv"
    )


def folds(refs, seed):
    strata = refs.generator + "/" + refs.scenario
    return list(StratifiedKFold(4, shuffle=True, random_state=seed).split(refs, strata))


def subset(frame, ids):
    return frame[frame.child_id.isin(ids)].reset_index(drop=True)


def select_draws(keys, vectors, windows, ids, kind):
    mask = windows.child_id.isin(ids)
    old = windows.index[mask]
    selected = keys[keys["index"].isin(old) & keys.kind.eq(kind)].copy()
    selected["index"] = selected["index"].map(dict(zip(old, range(len(old)))))
    used = selected.vector.ge(0)
    altered = vectors.iloc[selected.loc[used, "vector"]].reset_index(drop=True)
    selected.loc[used, "vector"] = np.arange(len(altered))
    return windows.loc[mask].reset_index(drop=True), selected, altered


def child_flips(trace, kind):
    rows = trace[trace.kind.eq(kind)]
    return rows.groupby(["child_id", "index"]).flip.mean().groupby(level=0).mean()


def development(config, refs, window, whole, keys, altered, m0):
    primary = config["primary_perturbation"]
    outcomes, records, membership = {}, [], []
    for i, (itrain, itest) in enumerate(folds(refs, config["fold_seed"])):
        train_ids, test_ids = refs.iloc[itrain].child_id, refs.iloc[itest].child_id
        assert not set(train_ids) & set(test_ids)
        membership.append({"train": train_ids.tolist(), "validation": test_ids.tolist()})
        train = {"window": subset(window, train_ids), "whole": subset(whole, train_ids)}
        test, pair, perturbed = select_draws(keys, altered, window, test_ids, primary)
        m0_summary, m0_trace = metrics.study(m0, test, pair, perturbed)
        base_rates = child_flips(m0_trace, primary)
        for name, (rep, unit) in ARMS.items():
            fitted = fit(train[unit], rep, unit, config["development_seeds"][0], config["smoothing"])
            alignment = align(fitted, train["window"], m0.score(train["window"])[0])
            summary, trace = metrics.study(fitted, test, pair, perturbed)
            rates = child_flips(trace, primary)
            outcomes.setdefault(name, []).append((base_rates-rates).rename("gain"))
            geo = metrics.evaluate(fitted, test, detailed=False)
            labels = fitted.alignment[fitted.score(test)[0]]
            occupancy = pd.crosstab(test.generator, labels, normalize="index").reindex(columns=range(4), fill_value=0)
            generator_gain = {g: m0_summary[primary]["by_generator"][g] - summary[primary]["by_generator"][g]
                              for g in ("A", "B")}
            records.append({"arm": name, "fold": i, "alignment": alignment, "geometry": geo,
                            "maximum_source_share": occupancy.max(axis=1).to_dict(),
                            "source_gain": generator_gain, "primary": summary[primary]})
    contrasts = {name: pd.concat(values) for name, values in outcomes.items()}
    eligible = []
    ranking = {}
    for name, values in contrasts.items():
        entries = [x for x in records if x["arm"] == name]
        worst_share = max(max(x["maximum_source_share"].values()) for x in entries)
        worst_gain = min(min(x["source_gain"].values()) for x in entries)
        min_cluster = min(min(x["geometry"]["occupancy"]) / x["geometry"]["n"] for x in entries)
        passed = (worst_share <= config["maximum_generator_concentration"]
                  and worst_gain >= -config["maximum_generator_flip_regression"]
                  and min_cluster >= config["minimum_pooled_cluster_share"])
        ranking[name] = {"paired_gain": baseline.interval(values, config), "worst_source_share": worst_share,
                         "worst_source_gain": worst_gain, "minimum_fold_cluster_share": min_cluster,
                         "eligible_on_development": passed}
        if passed:
            eligible.append(name)
    ordered = sorted(eligible or list(ARMS), key=lambda name: (-contrasts[name].mean(), name))
    return ordered[0], contrasts, {"folds": records, "ranking": ranking, "membership": membership}


def fit_all(config, m0, window, whole):
    fits, diagnostics = {"M0": m0}, {}
    features = {"whole": whole, "window": window}
    reference = m0.score(window)[0]
    for name, (rep, unit) in ARMS.items():
        seeds = [fit(features[unit], rep, unit, seed, config["smoothing"]) for seed in config["development_seeds"]]
        model = seeds[0]
        alignment = align(model, window, reference)
        labels = [m.score(window)[0] for m in seeds]
        diagnostics[name] = {"alignment": alignment,
                             "seed_aris": [adjusted_rand_score(labels[i], labels[j])
                                           for i in range(len(labels)) for j in range(i)],
                             "fit_seconds": model.fit_seconds}
        fits[name] = model
    return fits, diagnostics


def assessment(fits, windows, whole, keys, altered):
    report, traces = {}, {}
    reference = fits["M0"].score(windows)[0]
    for name, model in fits.items():
        stability, trace = metrics.study(model, windows, keys, altered, detailed=True)
        labels = model.alignment[model.score(windows)[0]]
        current = windows.assign(changed=labels != reference).groupby("child_id").changed.mean()
        report[name] = {
            "window": metrics.evaluate(model, windows), "whole": metrics.evaluate(model, whole),
            "stability": stability, "turn_probe_zero_unclear": metrics.turn_probe(model, windows),
            "sequence": {"same_position_disagreement": current.mean(),
                         "children_with_at_least_one_changed_window": int(current.gt(0).sum()),
                         "ari_vs_m0": adjusted_rand_score(reference, labels)},
        }
        traces[name] = trace
    return report, traces


def matched(candidate, groups, windows, config):
    rng = np.random.default_rng(config["perturbation_seed"])
    indices, rows = [], []
    for i, frame in enumerate(groups):
        if windows.iloc[i].scenario != "stable" or len(frame) < 8:
            continue
        for mode in ("nested", "disjoint"):
            if mode == "disjoint" and len(frame) < 16:
                continue
            for rep in range(4):
                a = rng.permutation(len(frame))
                b = rng.permutation(len(frame)) if mode == "nested" else a[8:]
                for n in (3, 4, 6, 8):
                    indices.append((windows.iloc[i].child_id, mode, n))
                    rows.extend([frame.iloc[a[:n]], frame.iloc[b[:n]]])
    if not rows:
        return {}
    y = candidate.score(metrics.vectors(rows))[0]
    frame = pd.DataFrame(indices, columns=["child_id", "mode", "n"])
    frame["flip"] = (y[::2] != y[1::2]).astype(float)
    return {f"{mode}/{n}": baseline.interval(part.groupby("child_id").flip.mean(), config)
            for (mode, n), part in frame.groupby(["mode", "n"])}


def runtime(model, frame):
    sample = frame.iloc[:1]
    z = model.transform(sample)
    data = {}
    for name, action in {"transform": lambda: model.transform(sample),
                         "predict_precomputed": lambda: model.model.predict(z),
                         "explain": lambda: model.score(sample)}.items():
        action()
        elapsed = []
        for _ in range(120):
            start = perf_counter()
            action()
            elapsed.append((perf_counter()-start)*1000)
        data[name] = np.percentile(elapsed, [50, 95]).tolist()
    tracemalloc.start()
    try:
        model.score(sample)
        _, data["peak_traced_bytes"] = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return data


def main():
    config = json.loads((HERE / "protocol.json").read_text())
    step2, observed, refs = read_dev()
    config.update({"large_turn_probe": 12})
    protected = step02.fingerprints()
    model, scaler, _ = f1.load_artifacts()
    m0 = Candidate("six", "frozen", scaler, model, np.ones(6), config["smoothing"], np.arange(4))
    OUT.mkdir(exist_ok=True)
    dataset_config = step2["manifest"]["protocol"]
    window, whole, groups = metrics.prepare(generator.validate(observed, refs, "baseline", dataset_config), refs)
    print("Building paired development perturbations", flush=True)
    keys, altered = metrics.perturbations(groups, config)
    primary, contrasts, dev = development(config, refs, window, whole, keys, altered, m0)
    fits, diagnostics = fit_all(config, m0, window, whole)
    print(f"Development selected {primary} for fresh research comparison", flush=True)
    dev["full"], _ = assessment(fits, window, whole, keys, altered)
    dev["diagnostics"] = diagnostics
    dev["smoothing"] = {}
    for smooth in config["smoothing_sensitivity"]:
        for name, unit in (("M6", "whole"), ("M6W", "window")):
            fit_set = whole if unit == "whole" else window
            fit_smooth = fit(fit_set, "ilr", unit, config["development_seeds"][0], smooth)
            dev["smoothing"][f"{name}/{smooth}"] = {
                "ari_vs_default": adjusted_rand_score(fits[name].score(window)[0], fit_smooth.score(window)[0]),
                "geometry": metrics.evaluate(fit_smooth, window, detailed=False),
                "stability": metrics.study(fit_smooth, window, keys, altered)[0],
            }
    step02.write_json(OUT / "development.json", dev)
    candidate = fits[primary]
    # Lock directional models before the fresh cross-source stress evaluation.
    cross = {}
    for source in ("A", "B"):
        train = (whole if candidate.unit == "whole" else window)
        anchor = window[window.generator.eq(source)]
        transfer = fit(train[train.generator.eq(source)], candidate.rep, candidate.unit,
                       config["development_seeds"][0], config["smoothing"])
        align(transfer, anchor, m0.score(anchor)[0])
        cross[source] = transfer
    for name, item in {primary: candidate, **{f"{primary}_train_{g}": x for g,x in cross.items()}}.items():
        joblib.dump(item, OUT / f"{name}.joblib")
    sd = contrasts[primary].std()
    planned = 10 * math.ceil((1.96 * sd / config["precision_half_width"])**2 / 10)
    n = max(config["minimum_fresh_children"], min(config["maximum_fresh_children"], planned))
    shift = dict(dataset_config, noise_rates={"A": .20, "B": .27})
    lock = {"primary": primary, "config": config, "development_dataset": {
        k: step2["output_fingerprints"][k] for k in ("baseline_observed.csv.gz", "baseline_reference.csv")},
        "fresh_n": n, "development_paired_sd": sd, "projected_half_width": 1.96*sd/math.sqrt(n),
        "fresh_generator": dataset_config, "shift_generator": shift,
        "shift_rules": {"remove_every_fifth_session": True, "increase_turns_by_one": True,
                        "toggle_flag_every_seventh_session": True},
        "source_sha256": {name: step02.digest(HERE / name) for name in ("models.py","metrics.py","run.py","protocol.json")},
        "protected": protected, "step02_results_sha256": step02.digest(step02.HERE/"generated"/"results.json"),
        "locked_models": {p.name: step02.digest(p) for p in sorted(OUT.glob("*.joblib"))},
        "step09": "not generated or inspected"}
    step02.write_json(OUT / "selection_lock.json", lock)
    print(f"Locked {primary}; generating {n} fresh children", flush=True)
    fresh, fresh_refs = generator.generate("step03", n, config["fresh_seed"], dataset_config)
    assert not set(fresh_refs.child_id) & (set(refs.child_id) | set(pd.read_csv(step02.TRAINING).child_id))
    step02.save(fresh, OUT / "fresh_observed.csv.gz")
    step02.save(fresh_refs, OUT / "fresh_reference.csv")
    fw, fc, fg = metrics.prepare(generator.validate(fresh, fresh_refs, "step03", dataset_config), fresh_refs)
    fk, fa = metrics.perturbations(fg, config)
    paired_fits = {"M0": m0, primary: candidate}
    result, traces = assessment(paired_fits, fw, fc, fk, fa)
    for name, c in paired_fits.items():
        result[name]["matched"] = matched(c, fg, fw, config)
        result[name]["runtime"] = runtime(c, fw)
        result[name]["artifact_sizes"] = {"scaler": len(pickle.dumps(c.scaler)),
                                          "model": len(pickle.dumps(c.model))}
    kind = config["primary_perturbation"]
    gains = child_flips(traces["M0"], kind)-child_flips(traces[primary], kind)
    result["paired"] = {"overall": baseline.interval(gains, config), "by_source": {
        source: baseline.interval(gains.reindex(part.child_id), config)
        for source, part in fresh_refs.groupby("generator")}}
    result["transfer"] = {}
    for source, item in cross.items():
        target = "B" if source == "A" else "A"
        tw, tk, ta = select_draws(fk, fa, fw, fresh_refs.loc[fresh_refs.generator.eq(target), "child_id"], kind)
        result["transfer"][f"{source}_to_{target}"] = {
            "geometry": metrics.evaluate(item, tw, detailed=False), "primary": metrics.study(item, tw, tk, ta)[0][kind]}
    # Fixed stress conditions, distinct from the primary fresh comparison.
    stressed, shifted_refs = generator.generate("step03stress", n, config["fresh_seed"]+1, shift)
    order = stressed.groupby("child_id").cumcount()
    stressed = stressed.loc[order.mod(5).ne(0)].copy()
    stressed["dialogue_turns"] += 1
    stressed["self_regulation_shown"] ^= order.reindex(stressed.index).mod(7).eq(0)
    step02.save(stressed, OUT / "stress_observed.csv.gz")
    step02.save(shifted_refs, OUT / "stress_reference.csv")
    sw, _, sg = metrics.prepare(generator.validate(stressed, shifted_refs, "step03stress", shift), shifted_refs)
    sk, sa = metrics.perturbations(sg, config)
    result["compound_shift"] = {name: {"window": metrics.evaluate(c, sw),
                                       "stability": metrics.study(c, sw, sk, sa)[0]}
                                for name, c in paired_fits.items()}
    primary_result = result[primary]
    ci = result["paired"]["overall"]
    source = result["paired"]["by_source"]
    occupancy = primary_result["window"]
    result["gates"] = {
        "practical": ci["mean"] >= config["minimum_improvement"],
        "statistical": ci["ci95"][0] > 0,
        "coverage": 0 <= config["maximum_coverage_loss"],
        "pooled_occupancy": min(occupancy["all"]["occupancy"]) / len(fw) >= config["minimum_pooled_cluster_share"],
        "generator_robustness": all(source[g]["mean"] >= -config["maximum_generator_flip_regression"]
                                    and occupancy[g]["largest_share"] <= config["maximum_generator_concentration"]
                                    for g in ("A","B")),
        "fidelity": primary_result["stability"]["max_residual"] <= 1e-12,
        "independent_semantic_agreement": None,
    }
    result["cohort"] = {"children": n, "sessions": len(fresh), "eligible_windows": len(fw),
                        "nominal_opportunities": n * 8, "coverage": len(fw)/(n*8),
                        "stress_children": n, "stress_sessions": len(stressed), "stress_windows": len(sw)}
    for name, c in paired_fits.items():
        y, a, m, terms, residual = c.score(fw)
        trace = fw.assign(cluster=c.alignment[y], nearest_alternative=c.alignment[a], margin=m, residual=residual)
        for j in range(terms.shape[1]):
            trace[f"contribution_{j}"] = terms[:,j]
        step02.save(trace, OUT / f"fresh_{name}_scores.csv.gz")
    result["selection_lock_sha256"] = step02.digest(OUT/"selection_lock.json")
    result["outputs_sha256"] = {p.name: step02.digest(p) for p in sorted(OUT.iterdir()) if p.name != "results.json"}
    assert step02.fingerprints() == protected
    step02.write_json(OUT / "results.json", result)
    print("Step 03 results saved", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()



