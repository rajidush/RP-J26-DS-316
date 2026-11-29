"""Reproduce the frozen baseline, lock pilot decisions, then evaluate new children."""

from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from component4_profiling_xai.src import emotional_pattern as f1

from . import benchmark as data
from . import evaluate as ev

HERE = Path(__file__).resolve().parent
ARTIFACTS = f1.ARTIFACT_DIR
TRAINING = ARTIFACTS.parent / "data" / "educator_sessions.csv"
COMPONENT3 = ARTIFACTS.parent.parent / "component3_socratic_educator" / "out" / "educator_sessions.csv"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fingerprints():
    return {path.name if path != COMPONENT3 else "component3_educator_sessions.csv": digest(path)
            for path in [TRAINING, COMPONENT3, *sorted(ARTIFACTS.glob("*"))] if path.is_file()}


def json_ready(value):
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.generic):
        return json_ready(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, item):
    path.write_text(json.dumps(json_ready(item), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save(frame, path, index=False):
    frame.to_csv(path, index=index, lineterminator="\n",
                 compression={"method": "gzip", "mtime": 0} if path.suffix == ".gz" else None)


def reproduce(artifacts):
    train = f1.clean_sessions(pd.read_csv(TRAINING))
    groups = ev.window_groups(train, 14)
    assert len(train) == 754 and train.child_id.nunique() == 40 and len(groups) == 195
    assignment = f1.predict_patterns(train)
    whole = ev.score(dict(iter(train.groupby("child_id"))), artifacts)
    assert whole.cluster.eq(assignment.cluster).all()
    window = ev.score({key: rows for key, rows in groups.items() if len(rows) >= 3}, artifacts)
    assert len(window) == 147
    original = {"whole": ev.geometry(whole, artifacts), "window": ev.geometry(window, artifacts)}
    for scope, points in [("whole", (0.6428, 0.5214)), ("window", (0.3797, 0.9485))]:
        for metric, target in zip(("silhouette", "davies_bouldin"), points):
            assert round(original[scope][metric], 4) == target
    return original


def sample_size(matched, refs, config):
    # Pilot precision for the paired stable-history 3-vs-8 repeatability contrast.
    usable = len(matched)
    if usable < 2:
        raise RuntimeError("Pilot cannot estimate paired child-level precision")
    contrast = matched[3] - matched[8]
    sd = float(contrast.std())
    usable_fraction = usable / len(refs)
    required_paired = math.ceil((1.96 * sd / config["target_half_width"]) ** 2)
    required_total = 10 * math.ceil(required_paired / usable_fraction / 10)
    chosen = min(config["maximum_evaluation_children"],
                 max(config["minimum_evaluation_children"], required_total))
    return {"pilot_paired_children": usable, "pilot_paired_sd": sd,
            "pilot_paired_fraction_all": usable_fraction, "required_paired": required_paired,
            "required_total_before_cap": required_total, "evaluation_children": chosen,
            "projected_paired_half_width": 1.96 * sd / math.sqrt(chosen * usable_fraction)}


def count_band(count):
    return pd.cut(count, [2, 3, 4, 7, np.inf], labels=["3", "4", "5-7", "8+"])


def breakdown(scored, refs, artifacts):
    labeled = scored.reset_index().merge(refs[["child_id", "generator", "scenario"]], on="child_id")
    labeled["count_band"] = count_band(labeled.n)
    return {
        column: {name: ev.geometry(part, artifacts) for name, part in labeled.groupby(column, observed=True)}
        for column in ("generator", "scenario", "count_band")
    }


def data_quality(observed, sessions, refs, groups, config):
    counts = sessions.groupby("child_id").size().reindex(refs.child_id, fill_value=0)
    n_windows = config["days"] // 14
    scheduled = len(refs) * n_windows
    eligible = sum(len(rows) >= 3 for rows in groups.values())
    return {
        "children": len(refs), "sessions": len(sessions), "duration_days": config["days"],
        "scheduled_windows_14": scheduled, "empty_14": scheduled - len(groups),
        "sparse_14": len(groups) - eligible, "qualifying_14": eligible,
        "coverage_14": eligible / scheduled, "session_counts": ev.quantiles(counts),
        "late_more_than_one_day": int(((observed.arrival - observed.timestamp).dt.days >= 1).sum()),
        "invalid_cells": int(observed.isna().sum().sum()), "duplicate_session_ids": int(observed.session_id.duplicated().sum()),
        "cells": {f"{g}/{s}": int(n) for (g, s), n in refs.groupby(["generator", "scenario"]).size().items()},
        "by_generator": {
            g: {"sessions": len(part), "label_counts": part.emotional_state.value_counts().to_dict(),
                "flag_rate": float(part.self_regulation_shown.mean()), "turns": ev.quantiles(part.dialogue_turns),
                "mean_turns_by_label": part.groupby("emotional_state").dialogue_turns.mean().to_dict()}
            for g, part in observed.merge(refs[["child_id", "generator"]], on="child_id").groupby("generator")
        },
    }


def perturbation_slices(trace, config):
    results = {}
    trace = trace.assign(count_band=count_band(trace.n))
    for column in ("count_band", "scenario", "generator"):
        for (kind, name), rows in trace.groupby(["kind", column], observed=True):
            eligible = rows.loc[rows.eligible].copy()
            eligible["flip"] = eligible.flip.astype("float64")
            values = eligible.groupby(["child_id", "window"]).flip.mean()
            results[f"{column}/{kind}/{name}"] = {
                "flip": ev.interval(values.groupby(level="child_id").mean(), config),
                "eligibility": float(rows.eligible.mean()), "draws": len(rows),
            }
    return results


def main():
    start = perf_counter()
    config = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
    out = HERE / "generated"
    out.mkdir(exist_ok=True)
    protected = fingerprints()
    artifacts = f1.load_artifacts()
    model, scaler, metadata = artifacts
    assert type(model).__name__ == "KMeans" and type(scaler).__name__ == "StandardScaler"
    assert model.n_clusters == 4 and metadata["features"] == f1.FEATURES
    assert metadata["sklearn_version"] == sklearn.__version__
    assert metadata["trend_settings"]["window_days"] == 14
    assert metadata["trend_settings"]["min_sessions"] == config["min_sessions"] == ev.MIN
    original = reproduce(artifacts)
    print("Frozen original baseline reproduced", flush=True)

    pilot, pilot_refs = data.generate("pilot", config["pilot_children"], config["pilot_seed"], config)
    pilot_clean = data.validate(pilot, pilot_refs, "pilot", config)
    pilot_groups = ev.window_groups(pilot_clean, 14)
    pilot_eligible = {key: rows for key, rows in pilot_groups.items() if len(rows) >= ev.MIN}
    pilot_scored = ev.score(pilot_eligible, artifacts)
    pilot_matched = ev.matched(pilot_eligible, pilot_refs, artifacts, config)
    resolution = sample_size(pilot_matched, pilot_refs, config)
    boundary = float(pilot_scored.margin.quantile(config["near_boundary_pilot_quantile"]))
    manifest = {
        "protocol": config, "pilot_resolution": resolution, "near_boundary_margin": boundary,
        "protected_fingerprints": protected,
        "source_fingerprints": {file: digest(HERE / file)
                                for file in ("benchmark.py", "evaluate.py", "run.py", "protocol.json")},
        "environment": {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
                        "pandas": pd.__version__, "sklearn": sklearn.__version__, "numeric_threads": 1},
    }
    save(pilot, out / "pilot_observed.csv.gz")
    save(pilot_refs, out / "pilot_reference.csv")
    write_json(out / "pilot_lock.json", {**manifest, "pilot_fingerprints": {
        name: digest(out / name) for name in ("pilot_observed.csv.gz", "pilot_reference.csv")
    }})
    print(f"Pilot locked before evaluation: {resolution}", flush=True)

    observed, refs = data.generate("baseline", resolution["evaluation_children"], config["evaluation_seed"], config)
    sessions = data.validate(observed, refs, "baseline", config)
    assert not set(refs.child_id) & set(pilot_refs.child_id)
    assert not set(refs.child_id) & set(pd.read_csv(TRAINING).child_id)
    assert list(data.model_input(observed)) == f1.REQUIRED_COLUMNS
    save(observed, out / "baseline_observed.csv.gz")
    save(refs, out / "baseline_reference.csv")
    observations = {key: rows for key, rows in sessions.groupby("child_id") if len(rows) >= ev.MIN}
    whole = ev.score(observations, artifacts)
    whole.index.name = "child_id"
    whole["scope"] = "whole_observed_history"
    save(whole, out / "whole_scores.csv.gz", index=True)
    lengths = {}
    for days in config["window_lengths"]:
        groups = ev.window_groups(sessions, days)
        qualified = {key: rows for key, rows in groups.items() if len(rows) >= ev.MIN}
        scored = ev.score(qualified, artifacts)
        scored.index.names = ["child_id", "window"]
        scored["scope"] = f"{days}_day_first_observation_anchored"
        scored["window_start"] = [rows.window_start.iloc[0] for rows in qualified.values()]
        scheduled = len(refs) * math.ceil(config["days"] / days)
        lengths[days] = {"geometry": ev.geometry(scored, artifacts), "scheduled": scheduled,
                         "empty": scheduled - len(groups), "sparse": len(groups) - len(qualified),
                         "coverage": len(qualified) / scheduled,
                         "quality_features": ev.feature_summary(scored)}
        if days == 14:
            primary, primary_groups, all_groups = scored, qualified, groups
        save(scored, out / f"window_{days}_scores.csv.gz", index=True)
    ev.parity(primary_groups, primary, artifacts)
    print("Independent scores and explanation parity complete", flush=True)

    matched = ev.matched(primary_groups, refs, artifacts, config)
    save(matched, out / "matched_child_rates.csv", index=True)
    matched_results = {n: ev.interval(matched[n], config) for n in (3, 4, 6, 8)}
    matched_results["paired_3_minus_8"] = ev.interval(matched[3] - matched[8], config)
    perturbed = ev.perturbation_results(primary_groups, primary, artifacts, refs, boundary, config)
    save(perturbed, out / "perturbations.csv.gz")
    print(f"Scored {len(perturbed)} paired perturbation opportunities", flush=True)
    trace, temporal = ev.replay(observed, refs, config)
    save(trace, out / "replay.csv.gz")
    open_view = trace[trace.view.eq("open")].set_index(["child_id", "day"])
    event_view = trace[trace.view.eq("event_only")].set_index(["child_id", "day"])
    changed = open_view.status.ne(event_view.status)
    temporal["arrival_counterfactual"] = {
        "status_disagreements": int(changed.sum()), "opportunities": len(changed),
        "child_weighted_difference": ev.interval(changed.groupby(level="child_id").mean(), config),
    }

    timings = ev.runtime(sessions, artifacts)
    assert fingerprints() == protected
    result = {
        "manifest": manifest,
        "original_reproduction": original,
        "data_quality": data_quality(observed, sessions, refs, all_groups, config),
        "whole": {"geometry": ev.geometry(whole, artifacts), "features": ev.feature_summary(whole),
                  "slices": breakdown(whole, refs, artifacts),
                  "coverage": len(whole) / len(refs)},
        "lengths": lengths, "primary_slices": breakdown(primary, refs, artifacts),
        "matched": matched_results, "perturbations": ev.perturb_summary(perturbed, config),
        "perturbation_slices": perturbation_slices(perturbed, config),
        "temporal": temporal, "runtime": timings,
        "primary_parent_evidence_count": sum(
            ev.parent_evidence(row, metadata) is not None for _, row in primary.iterrows()
        ),
        "max_clean_residual": max(float(whole.residual.max()), float(primary.residual.max())),
        "artifact_bytes": sum((ARTIFACTS / name).stat().st_size for name in (
            "emotional_pattern_kmeans.pkl", "emotional_pattern_scaler.pkl", "emotional_pattern_metadata.json"
        )),
        "elapsed_seconds": perf_counter() - start,
        "output_fingerprints": {
            path.name: digest(path) for path in sorted(out.iterdir()) if path.is_file() and path.name != "results.json"
        },
    }
    write_json(out / "results.json", result)
    print(f"Results: {out / 'results.json'}", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
