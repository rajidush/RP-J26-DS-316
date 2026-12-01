"""Frozen-model geometry, paired perturbations, and chronological replay."""

from time import perf_counter
import tracemalloc

import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.metrics import (
    adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score,
)

from component4_profiling_xai.src import emotional_pattern as f1
from ui import services
from ui.parent_guidance_view import parent_xai_view

from . import benchmark as data

MIN = 3
SIGNALS = {"improving", "worsening"}


def windows(sessions, days):
    starts = sessions.groupby("child_id").timestamp.transform("min").dt.normalize()
    ordinal = (sessions.timestamp - starts).dt.days // days
    return sessions.assign(window=ordinal, window_start=starts + pd.to_timedelta(ordinal * days, unit="D"))


def window_groups(sessions, days):
    return dict(iter(windows(sessions, days).groupby(["child_id", "window"], sort=True)))


def score(groups, artifacts):
    """Batch production feature building and prediction; check geometry against the production explainer."""
    model, scaler, metadata = artifacts
    if not groups:
        return pd.DataFrame()
    stacked = pd.concat([rows.assign(child_id=i) for i, rows in enumerate(groups.values())],
                        ignore_index=True)
    features = f1.build_features(stacked)[metadata["features"]]
    z = scaler.transform(features)
    assigned = model.predict(z)
    square = (z[:, None, :] - model.cluster_centers_[None, :, :]) ** 2
    distances = square.sum(axis=2)
    alternate_distances = distances.copy()
    order = np.arange(len(z))
    alternate_distances[order, assigned] = np.inf
    alternate = alternate_distances.argmin(axis=1)
    contributions = square[order, alternate] - square[order, assigned]
    margin = distances[order, alternate] - distances[order, assigned]
    residual = np.abs(contributions.sum(axis=1) - margin)
    if np.max(residual) > 1e-12:
        raise AssertionError("Centroid explanation reconstruction failed")
    output = features.copy()
    output["n"] = [len(rows) for rows in groups.values()]
    output["cluster"] = assigned
    output["alternative"] = alternate
    output["margin"] = margin
    output["residual"] = residual
    for i in range(distances.shape[1]):
        output[f"d{i}"] = distances[:, i]
    for i, feature in enumerate(features.columns):
        output[f"c_{feature}"] = contributions[:, i]
    output.index = pd.Index(list(groups))
    return output


def parent_evidence(row, metadata):
    pattern = metadata["cluster_names"][row.cluster]
    report = {
        "enough_data": True, "current_pattern": pattern,
        "xai": {"status": "available", "pattern": {
            "pattern": pattern, "session_count": int(row.n),
            "equal_distance": bool(np.isclose(
                row[f"d{int(row.cluster)}"], row[f"d{int(row.alternative)}"], rtol=1e-12, atol=1e-12
            )),
            "feature_contributions": [
                {"feature": feature, "observed_value": row[feature],
                 "contribution": row[f"c_{feature}"]}
                for feature in metadata["features"]
            ],
        }},
    }
    return parent_xai_view(report)["observation"]


def parity(groups, scored, artifacts, limit=60):
    metadata = artifacts[2]
    for key in list(groups)[::max(1, len(groups) // limit)][:limit]:
        expected = f1.explain_pattern(groups[key])
        row = scored.loc[key]
        assert row.cluster == expected["assigned_cluster"]
        assert row.alternative == expected["alternative_cluster"]
        assert abs(row.margin - expected["distance_margin"]) <= 1e-12
        for term in expected["feature_contributions"]:
            assert abs(row[f"c_{term['feature']}"] - term["contribution"]) <= 1e-12
        report = {"enough_data": True, "current_pattern": expected["pattern"],
                  "xai": {"status": "available", "pattern": expected}}
        assert parent_evidence(row, metadata) == parent_xai_view(report)["observation"]


def geometry(scored, artifacts):
    if scored.empty:
        return {"n": 0, "silhouette": None, "davies_bouldin": None, "calinski_harabasz": None}
    y = scored.cluster
    z = artifacts[1].transform(scored[f1.FEATURES])
    valid = 1 < y.nunique() < len(y)
    occupancy = y.value_counts().reindex(range(4), fill_value=0)
    return {
        "n": len(y), "occupancy": occupancy.to_dict(),
        "occupied": int((occupancy > 0).sum()),
        "largest_share": float(occupancy.max() / len(y)),
        "silhouette": silhouette_score(z, y) if valid else None,
        "davies_bouldin": davies_bouldin_score(z, y) if valid else None,
        "calinski_harabasz": calinski_harabasz_score(z, y) if valid else None,
        "margin_quantiles": quantiles(scored.margin),
        "per_cluster": {
            int(k): {"margin": quantiles(part.margin), "feature_means": part[f1.FEATURES].mean().to_dict()}
            for k, part in scored.groupby("cluster")
        },
    }


def quantiles(series):
    return {str(q): float(series.quantile(q)) if len(series) else None for q in (0, .05, .25, .5, .75, .95, 1)}


def feature_summary(scored):
    features = scored[f1.FEATURES]
    return {"quantiles": {c: quantiles(features[c]) for c in features},
            "zeros": features.eq(0).sum().to_dict(), "pearson": features.corr().to_dict()}


def interval(values, config):
    """Resample child summaries, preserving the pairing already computed within each child."""
    values = np.asarray(values.dropna(), dtype=float)
    if not len(values):
        return {"children": 0, "mean": None, "ci95": [None, None]}
    rng = np.random.default_rng(config["bootstrap_seed"])
    draws = rng.integers(len(values), size=(config["bootstrap_resamples"], len(values)))
    low, high = np.quantile(values[draws].mean(axis=1), [.025, .975])
    return {"children": len(values), "mean": float(values.mean()), "ci95": [float(low), float(high)]}


def matched(groups, references, artifacts, config):
    rng = np.random.default_rng(config["matched_seed"])
    inputs = {}
    stable = set(references.loc[references.scenario.eq("stable"), "child_id"])
    for (child, window), rows in groups.items():
        if child not in stable or len(rows) < 8:
            continue
        # Same evidence ordering, two independently drawn nested subsamples.
        for replicate in range(6):
            first, second = rng.permutation(len(rows)), rng.permutation(len(rows))
            for n in (3, 4, 6, 8):
                inputs[(child, window, replicate, n, "a")] = rows.iloc[first[:n]]
                inputs[(child, window, replicate, n, "b")] = rows.iloc[second[:n]]
    scored = score(inputs, artifacts)
    if scored.empty:
        return pd.DataFrame(columns=[3, 4, 6, 8])
    scored.index.names = ["child_id", "window", "replicate", "n", "draw"]
    pairs = scored.cluster.unstack("draw")
    return pairs.a.ne(pairs.b).groupby(level=["child_id", "n"]).mean().unstack("n")


def perturb(rows, rng, config):
    for i in range(len(rows)):
        yield "delete_one", rows.iloc[np.arange(len(rows)) != i]
    yield "random_remove", rows.iloc[rng.random(len(rows)) >= 0.20]
    start = int(rng.integers(0, 10))
    day = (rows.timestamp - rows.window_start).dt.days.to_numpy()
    yield "missing_burst", rows.iloc[(day < start) | (day >= start + 4)]
    pos = int(rng.integers(len(rows)))
    row_index = rows.index[pos]
    replacement = data.LABELS[rng.choice(data.CONFUSIONS[list(data.LABELS).index(rows.iloc[pos].emotional_state)])]
    yield "relabel", rows.assign(emotional_state=rows.emotional_state.mask(rows.index == row_index, replacement))
    yield "toggle_flag", rows.assign(
        self_regulation_shown=rows.self_regulation_shown ^ (rows.index == row_index)
    )
    turns = rows.dialogue_turns.copy()
    turns.loc[row_index] = max(1, turns.loc[row_index] + int(rng.choice([-1, 1])))
    yield "bounded_turn", rows.assign(dialogue_turns=turns)
    yield "resample", rows.iloc[rng.integers(len(rows), size=len(rows))]
    coordinated = rows.copy()
    coordinated.loc[row_index, ["emotional_state", "self_regulation_shown", "dialogue_turns"]] = [
        replacement, replacement == "calm", 4 if replacement == "unclear" else 2,
    ]
    yield "coordinated", coordinated
    yield "large_turn_probe", rows.assign(dialogue_turns=rows.dialogue_turns.mask(
        rows.index == row_index, config["large_turn_probe"]
    ))


def top(values):
    index = int(np.argmax(values))
    return index if values[index] > 1e-12 else -1


def perturbation_results(groups, clean, artifacts, references, boundary, config):
    rng = np.random.default_rng(config["perturbation_seed"])
    records = []
    model, scaler, metadata = artifacts
    terms = [f"c_{feature}" for feature in f1.FEATURES]
    for offset in range(0, len(groups), 100):
        batch = {}
        keys = list(groups)[offset:offset + 100]
        for key in keys:
            for j, (kind, altered) in enumerate(perturb(groups[key], rng, config)):
                batch[(*key, kind, j)] = altered
        eligible = {key: rows for key, rows in batch.items() if len(rows) >= MIN}
        changed = score(eligible, artifacts)
        if offset == 0:
            parity(eligible, changed, artifacts, limit=30)
        z = dict(zip(changed.index, scaler.transform(changed[f1.FEATURES]))) if len(changed) else {}
        for key, rows in batch.items():
            child, window, kind, j = key
            before = clean.loc[(child, window)]
            base_text = parent_evidence(before, metadata)
            record = {
                "child_id": child, "window": window, "kind": kind, "draw": j,
                "n": int(before.n), "altered_n": len(rows), "cluster": int(before.cluster),
                "margin": float(before.margin), "near": before.margin <= boundary,
                "eligible": key in eligible, "original_evidence": base_text,
            }
            if record["eligible"]:
                after = changed.loc[key]
                first, second = before[terms].to_numpy(float), after[terms].to_numpy(float)
                after_text = parent_evidence(after, metadata)
                fixed = ((z[key] - model.cluster_centers_[int(before.alternative)]) ** 2
                         - (z[key] - model.cluster_centers_[int(before.cluster)]) ** 2)
                record.update(
                    altered_cluster=int(after.cluster), flip=before.cluster != after.cluster,
                    alternative_changed=before.alternative != after.alternative,
                    margin_delta=after.margin - before.margin, top_changed=top(first) != top(second),
                    sign_retention=np.mean(np.sign(np.where(abs(first) > 1e-12, first, 0))
                                           == np.sign(np.where(abs(second) > 1e-12, second, 0))),
                    rank_tau=kendalltau(first, second).statistic,
                    fixed_rank_tau=kendalltau(first, fixed).statistic, residual=after.residual,
                    altered_evidence=after_text,
                )
            record["evidence_retained"] = bool(
                base_text and record["eligible"] and not record.get("flip") and
                base_text == record.get("altered_evidence")
            )
            records.append(record)
    return pd.DataFrame(records).merge(references[["child_id", "generator", "scenario"]], on="child_id")


def perturb_summary(frame, config):
    result = {}
    for name, part in frame.groupby("kind"):
        retained = part.loc[part.eligible].copy()
        # Missing flips are expected for ineligible draws. Convert the remaining
        # object-valued booleans before grouped sums and means.
        retained["flip"] = retained.flip.astype("float64")
        unchanged = retained[retained.flip.eq(False)]
        evidence = part[part.original_evidence.notna()]
        # ARI needs a single partition per view. Use the first eligible paired draw per window.
        one = retained.drop_duplicates(["child_id", "window"])
        by_window = part.groupby(["child_id", "window"]).eligible.mean()
        eligible_window = retained.groupby(["child_id", "window"]).flip.mean()
        result[name] = {
            "opportunities": len(part), "eligible": len(retained),
            "eligibility": float(part.eligible.mean()),
            "eligibility_child": interval(by_window.groupby(level="child_id").mean(), config),
            "flip": float(retained.flip.mean()),
            "flip_child": interval(eligible_window.groupby(level="child_id").mean(), config),
            "ari_first_eligible_pair": adjusted_rand_score(one.cluster, one.altered_cluster) if len(one) > 1 else None,
            "ari_pairs": len(one),
            "per_cluster_retention": (1 - retained.groupby("cluster").flip.mean()).to_dict(),
            "near_flip": retained.groupby("near").flip.mean().to_dict(),
            "margin_delta": quantiles(retained.margin_delta),
            "alternative_change": float(retained.alternative_changed.mean()),
            "same_assignment_alternative_change": float(unchanged.alternative_changed.mean()),
            "same_assignment_top_change": float(unchanged.top_changed.mean()),
            "same_assignment_sign_retention": float(unchanged.sign_retention.mean()),
            "same_assignment_rank_tau": float(unchanged.rank_tau.mean()),
            "same_assignment_fixed_rank_tau": float(unchanged.fixed_rank_tau.mean()),
            "parent_evidence_retention": float(evidence.evidence_retained.mean()),
            "parent_evidence_n": len(evidence),
            "max_residual": float(retained.residual.max()),
        }
    return result


def replay(observed, references, config):
    rows = []
    horizon = config["event_horizon_days"]
    for day in range(config["replay_interval_days"], config["days"] + 1, config["replay_interval_days"]):
        cutoff = data.START + pd.Timedelta(days=day)
        visible = f1.clean_sessions(data.model_input(data.available(observed, cutoff)))
        event_to_cutoff = observed[observed.timestamp < cutoff]
        event_only = f1.clean_sessions(data.model_input(event_to_cutoff))
        for view in ("open", "completed", "event_only"):
            sessions = event_only if view == "event_only" else visible
            if view == "completed" and len(sessions):
                anchors = sessions.groupby("child_id").timestamp.transform("min").dt.normalize()
                ending = anchors + pd.to_timedelta(((sessions.timestamp - anchors).dt.days // 14 + 1) * 14, unit="D")
                sessions = sessions[ending <= cutoff]
            trend = f1.build_emotion_trend(sessions) if len(sessions) else {}
            for child in references.child_id:
                details = trend.get(child, {"trend": "not enough data", "windows": []})
                qualified = [window for window in details["windows"] if window["reliable"]]
                latest = qualified[-1] if qualified else {}
                rows.append({
                    "child_id": child, "day": day, "view": view, "status": details["trend"],
                    "qualified": len(qualified), "scope_start": latest.get("window_start"),
                    "current": latest.get("pattern"), "signal": details["trend"] in SIGNALS,
                    "current_window_open": bool(latest and pd.Timestamp(latest["window_start"], tz="UTC")
                                                + pd.Timedelta(days=14) > cutoff),
                })
    trace = pd.DataFrame(rows).merge(references, on="child_id")
    result = {}
    for (view, scenario), part in trace.groupby(["view", "scenario"]):
        covered = part.status.ne("not enough data")
        in_event = part.day.ge(part.onset_day) & part.day.le(part.onset_day + horizon)
        if scenario == "temporary":
            in_event = part.day.ge(part.onset_day) & part.day.le(part.onset_day + part.duration_days)
        first = part[part.signal & in_event].groupby("child_id").apply(
            lambda child: (child.day - child.onset_day).min(), include_groups=False
        )
        indexed = part.drop_duplicates("child_id").set_index("child_id")
        detected = indexed.index.to_series().isin(first.index).astype(float)
        result[f"{view}/{scenario}"] = {
            "children": len(indexed), "replay_opportunities": len(part), "coverage": float(covered.mean()),
            "directional_signal_rate": float(part.signal.mean()),
            "signals_per_100_child_weeks": float(part.signal.mean() * 100),
            "exactly_three": int(part.qualified.eq(3).sum()),
            "signals_exactly_three": int((part.signal & part.qualified.eq(3)).sum()),
            "encountered_open_pattern": int(part.current_window_open.sum()),
            "by_onset_or_temporary_interval": interval(detected, config) if scenario != "stable" else None,
            "delay_days_detected_only": quantiles(pd.Series(first, dtype=float)),
        }
    return trace, result


def runtime(sessions, artifacts):
    rng = np.random.default_rng(902)
    timings = {}
    model, scaler, _ = artifacts
    cases = [rows for _, rows in sessions.groupby("child_id") if len(rows) >= 3]
    for requested in (12, 32, 64):
        choices = [case for case in cases if len(case) >= requested]
        if not choices:
            continue
        values = {k: [] for k in ("load", "transform_predict", "explain_including_load", "report")}
        for i in range(26):
            rows = choices[int(rng.integers(len(choices)))].iloc[:requested]
            feature = f1.build_features(rows)
            timings_to_run = {
                "load": f1.load_artifacts,
                "transform_predict": lambda: model.predict(scaler.transform(feature)),
                "explain_including_load": lambda: f1.explain_pattern(rows),
                "report": lambda: services.emotional_pattern_report(rows, rows.child_id.iloc[0], f1.ARTIFACT_DIR),
            }
            for name, action in timings_to_run.items():
                start = perf_counter()
                action()
                if i:
                    values[name].append((perf_counter() - start) * 1000)
        rows = choices[0].iloc[:requested]
        tracemalloc.start()
        try:
            services.emotional_pattern_report(rows, rows.child_id.iloc[0], f1.ARTIFACT_DIR)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        timings[requested] = {
            "ms_median_p95": {name: np.percentile(v, [50, 95]).tolist() for name, v in values.items()},
            "peak_traced_bytes_single_report": peak, "timed_iterations": 25,
        }
    return timings
