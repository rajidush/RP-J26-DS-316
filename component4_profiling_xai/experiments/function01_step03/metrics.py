"""Common windows, paired perturbations and model evaluation."""

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, silhouette_score, davies_bouldin_score, calinski_harabasz_score
from scipy.stats import rankdata

from component4_profiling_xai.experiments.function01_step02 import evaluate as baseline
from component4_profiling_xai.src import emotional_pattern as f1

from .models import FEATURES, COLUMNS, represent


def vectors(groups):
    chunks = []
    for i, rows in enumerate(groups):
        chunks.append(rows.assign(child_id=i))
    x = f1.build_features(pd.concat(chunks, ignore_index=True))
    x["n"] = [len(rows) for rows in groups]
    return x.reset_index(drop=True)


def prepare(sessions, refs):
    windows = {key: rows for key, rows in baseline.window_groups(sessions, 14).items() if len(rows) >= 3}
    rows = vectors(list(windows.values()))
    rows[["child_id", "window"]] = pd.DataFrame(list(windows))
    whole = dict(iter(sessions.groupby("child_id")))
    aggregates = vectors(list(whole.values()))
    aggregates["child_id"] = list(whole)
    info = refs[["child_id", "generator", "scenario"]]
    return rows.merge(info, on="child_id"), aggregates.merge(info, on="child_id"), list(windows.values())


def perturbations(groups, config):
    rng = np.random.default_rng(config["perturbation_seed"])
    keys, eligible = [], []
    for i, rows in enumerate(groups):
        for kind, altered in baseline.perturb(rows, rng, config):
            keys.append((i, kind, len(altered), len(eligible) if len(altered) >= 3 else -1))
            if len(altered) >= 3:
                eligible.append(altered)
    return pd.DataFrame(keys, columns=["index", "kind", "n", "vector"]), vectors(eligible)


def profiles(frame, z, y, margin):
    groups = np.bincount(y, minlength=4)
    valid = 1 < len(np.unique(y)) < len(y)
    return {
        "n": len(y), "occupancy": groups.tolist(), "largest_share": groups.max() / len(y),
        "silhouette": silhouette_score(z, y) if valid else None,
        "db": davies_bouldin_score(z, y) if valid else None,
        "ch": calinski_harabasz_score(z, y) if valid else None,
        "margin_quantiles": np.quantile(margin, [.05, .5, .95]).tolist(),
        "original_profile": frame.assign(cluster=y).groupby("cluster")[FEATURES].mean().to_dict("index"),
    }


def evaluate(candidate, frame, detailed=True):
    y, _, margin, _, residual = candidate.score(frame)
    y = candidate.alignment[y]
    z = candidate.transform(frame)
    if not detailed:
        return profiles(frame, z, y, margin)
    band = pd.cut(frame.n, [2, 3, 4, 7, np.inf], labels=["3", "4", "5-7", "8+"])
    slices = {"all": np.ones(len(frame), bool), "A": frame.generator.eq("A"),
              "B": frame.generator.eq("B"), "stable": frame.scenario.eq("stable"),
              "changing": frame.scenario.ne("stable")}
    slices.update({str(key): band.eq(key) for key in band.cat.categories})
    result = {name: profiles(frame.loc[mask], z[mask], y[mask], margin[mask])
              for name, mask in slices.items() if mask.sum() > 1}
    raw = pd.DataFrame(represent(frame, candidate.rep, candidate.smoothing), columns=COLUMNS[candidate.rep])
    result["representation"] = {
        "scaler_mean": candidate.scaler.mean_.tolist(), "scaler_scale": candidate.scaler.scale_.tolist(),
        "weights": candidate.weights.tolist(), "max_residual": residual.max(),
        "by_source": {source: {"quantiles": raw.loc[mask].quantile([.05, .5, .95]).to_dict(),
                               "zero": raw.loc[mask].eq(0).sum().to_dict(),
                               "missing": raw.loc[mask].isna().sum().to_dict(),
                               "correlation": raw.loc[mask].corr().to_dict(),
                               "observable_correlation": frame.loc[mask, FEATURES].corr().to_dict()}
                      for source, mask in slices.items() if source in ("all", "A", "B")},
    }
    return result


def study(candidate, clean, keys, altered, detailed=False):
    y, a, margin, c, clean_residual = candidate.score(clean)
    yp, ap, mp, cp, residual = candidate.score(altered)
    valid = keys[keys.vector.ge(0)].copy()
    i, j = valid["index"].to_numpy(), valid.vector.to_numpy()
    valid["flip"] = (y[i] != yp[j]).astype(float)
    valid["alternative"] = (a[i] != ap[j]).astype(float)
    valid["original"] = candidate.alignment[y[i]]
    valid["changed"] = candidate.alignment[yp[j]]
    valid["child_id"] = clean.child_id.to_numpy()[i]
    valid["generator"] = clean.generator.to_numpy()[i]
    valid["margin_change"] = mp[j] - margin[i]
    valid["top_change"] = (c[i].argmax(axis=1) != cp[j].argmax(axis=1)).astype(float)
    valid["sign_retention"] = (np.sign(c[i]) == np.sign(cp[j])).mean(axis=1)
    cr, cpr = rankdata(c[i], axis=1), rankdata(cp[j], axis=1)
    cr -= cr.mean(axis=1, keepdims=True)
    cpr -= cpr.mean(axis=1, keepdims=True)
    denominator = np.linalg.norm(cr, axis=1) * np.linalg.norm(cpr, axis=1)
    valid["rank_correlation"] = np.divide((cr*cpr).sum(axis=1), denominator,
                                          out=np.full(len(i), np.nan), where=denominator > 0)
    result = {}
    for kind, part in valid.groupby("kind"):
        by_child = part.groupby(["child_id", "index"]).flip.mean().groupby(level=0).mean()
        unchanged = part[part.flip.eq(0)]
        entry = {"aggregate_flip": part.flip.mean(), "child_flip": by_child.mean(),
                 "coverage": len(part) / keys.kind.eq(kind).sum(),
                 "by_generator": part.groupby(["generator", "child_id", "index"]).flip.mean()
                 .groupby(level=[0, 1]).mean().groupby(level=0).mean().to_dict(),
                 "by_cluster_retention": (1-part.groupby("original").flip.mean()).to_dict(),
                 "alternative_change": part.alternative.mean(), "margin_change_median": part.margin_change.median(),
                 "top_change_same_assignment": unchanged.top_change.mean(),
                 "sign_retention_same_assignment": unchanged.sign_retention.mean(),
                 "rank_same_assignment": unchanged.rank_correlation.mean()}
        if detailed:
            first = part.drop_duplicates("index")
            entry["ari"] = adjusted_rand_score(first.original, first.changed)
        result[kind] = entry
    result["max_residual"] = max(residual.max(), clean_residual.max())
    return result, valid


def turn_probe(candidate, frame):
    frame = frame[frame.p_unclear.eq(0)]
    base = candidate.score(frame)
    result = {}
    for turns in (2, 3, 4, 6, 12):
        y, a, m, c, residual = candidate.score(frame.assign(mean_turns=turns))
        result[turns] = {"n": len(y), "cluster3_share": (candidate.alignment[y] == 3).mean(),
                         "flip_vs_observed": (y != base[0]).mean(),
                         "alternative_change": (a != base[1]).mean(), "median_margin": np.median(m),
                         "mean_signed_terms": dict(zip(COLUMNS[candidate.rep], c.mean(axis=0)))}
    return result

