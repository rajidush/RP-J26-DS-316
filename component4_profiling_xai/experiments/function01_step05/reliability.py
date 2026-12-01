"""Research-only reliability signals around the frozen centroid model."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from component4_profiling_xai.src import emotional_pattern as f1
from component4_profiling_xai.experiments.function01_step02 import benchmark

LABELS = list(f1.EMOTIONS)
RANKS = ("R0", "count", "margin", "R1", "R2", "R3", "R4")


@dataclass
class Score:
    cluster: np.ndarray
    alt: np.ndarray
    margin: np.ndarray
    assigned_distance: np.ndarray
    alternative_distance: np.ndarray
    terms: np.ndarray
    residual: np.ndarray
    dominant: np.ndarray
    supports: np.ndarray
    tied: np.ndarray


def from_z(z, model, tolerance=1e-12, support_fraction=.95):
    z = np.asarray(z, dtype=float)
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite model vector")
    cluster = model.predict(z)
    squared = (z[:, None] - model.cluster_centers_[None]) ** 2
    distances = squared.sum(axis=2)
    i = np.arange(len(z))
    other = distances.copy()
    other[i, cluster] = np.inf
    alt = other.argmin(axis=1)
    a, b = distances[i, cluster], distances[i, alt]
    terms = squared[i, alt] - squared[i, cluster]
    margin = b-a
    residual = abs(terms.sum(axis=1) - margin)
    tied = np.isclose(a, b, atol=tolerance, rtol=tolerance)
    # Production parent XAI allows four label shares and the language flag.
    raw = terms[:, :5]
    strongest = raw.max(axis=1)
    dominant = np.where((strongest > tolerance) & ~tied & (residual <= tolerance),
                        raw.argmax(axis=1), -1)
    supports = (raw > tolerance) & (raw >= strongest[:, None] * support_fraction)
    supports &= dominant[:, None] >= 0
    return Score(cluster, alt, margin, a, b, terms, residual, dominant, supports, tied)


def score(features, artifacts, config):
    model, scaler, meta = artifacts
    frame = pd.DataFrame(features, columns=meta["features"])
    valid = frame.notna().all(axis=1) & np.isfinite(frame).all(axis=1)
    valid &= frame.iloc[:, :5].ge(0).all(axis=1) & frame.iloc[:, :5].le(1).all(axis=1)
    valid &= np.isclose(frame.iloc[:, :4].sum(axis=1), 1, atol=1e-12, rtol=0) & frame.mean_turns.ge(1)
    if not valid.all():
        raise ValueError("Invalid model features")
    return from_z(scaler.transform(frame), model, config["contribution_tolerance"],
                  config["near_support_fraction"])


def observations(rows):
    return np.column_stack([pd.Categorical(rows.emotional_state, categories=LABELS).codes,
                            rows.self_regulation_shown.to_numpy(int), rows.dialogue_turns.to_numpy(int)])


def vector(rows):
    return np.r_[np.bincount(rows[:, 0], minlength=4)/len(rows), rows[:, 1:].mean(axis=0)]


def edited(rows, rng, kind):
    edit = rows.copy()
    n = len(rows)
    i = int(rng.integers(n))
    if kind == "delete":
        return np.delete(edit, i, axis=0)
    if kind == "single_relabel":
        edit[i, 0] = rng.choice(benchmark.CONFUSIONS[edit[i, 0]])
    elif kind == "flag":
        edit[i, 1] ^= 1
    elif kind == "turn":
        edit[i, 2] = max(1, edit[i, 2] + int(rng.choice([-1, 1])))
    elif kind == "resample":
        return edit[rng.integers(n, size=n)]
    elif kind == "burst":
        start = int(rng.integers(n))
        return np.delete(edit, np.arange(start, min(n, start+max(1, n//3))), axis=0)
    elif kind == "double_relabel":
        for j in rng.choice(n, size=2, replace=False):
            edit[j, 0] = rng.choice(benchmark.CONFUSIONS[edit[j, 0]])
    elif kind == "coordinated":
        edit[i, 0] = rng.choice(benchmark.CONFUSIONS[edit[i, 0]])
        edit[i, 1] ^= 1
        edit[i, 2] = min(9, edit[i, 2]+1)
    return edit


def perturb(rows, seed, kinds, artifacts, config):
    rng = np.random.default_rng(seed)
    features, eligible = [], []
    for case in rows:
        for kind in kinds:
            altered = edited(case, rng, kind)
            enough = len(altered) >= config["minimum_sessions"]
            features.append(vector(altered if enough else case))
            eligible.append(enough)
    keep = np.asarray(eligible).reshape(len(rows), len(kinds))
    return score(np.asarray(features), artifacts, config), keep


INTERNAL = ("delete", "single_relabel", "single_relabel", "flag", "turn")
EXTERNAL = ("double_relabel", "resample", "burst", "coordinated", "delete", "single_relabel", "flag", "turn")


def measures(clean, varied, eligible):
    size = eligible.shape
    fields = lambda x: x.reshape(size)
    flip = fields(varied.cluster) != clean.cluster[:, None]
    alt = fields(varied.alt) != clean.alt[:, None]
    top = fields(varied.dominant) != clean.dominant[:, None]
    original = np.maximum(clean.dominant, 0)
    still_supported = varied.supports.reshape(*size,5)[
        np.arange(size[0])[:, None], np.arange(size[1])[None, :], original[:,None]]
    explanation_loss = (~eligible | flip | ~still_supported)
    agree = eligible & ~flip
    signs = (np.sign(varied.terms.reshape(*size,6)) == np.sign(clean.terms[:,None,:])).mean(axis=2)
    ranking = rankdata(varied.terms, axis=1).reshape(*size,6) - 3.5
    base = rankdata(clean.terms, axis=1)[:,None,:] - 3.5
    norm = np.linalg.norm(ranking,axis=2)*np.linalg.norm(base,axis=2)
    rank = np.divide((ranking*base).sum(axis=2), norm, out=np.full(size,np.nan), where=norm>0)
    return {
        "assignment_loss": (~eligible | flip).mean(axis=1),
        "explanation_loss": explanation_loss.mean(axis=1),
        "ineligible": (~eligible).mean(axis=1),
        "flip": (eligible & flip).mean(axis=1),
        "alternative": (eligible & alt).mean(axis=1),
        "top_same": (agree & top).sum(axis=1) / np.maximum(1,agree.sum(axis=1)),
        "sign": (signs*agree).sum(axis=1) / np.maximum(1, agree.sum(axis=1)),
        "rank": np.nansum(rank*agree,axis=1) / np.maximum(1,agree.sum(axis=1)),
    }


def indicators(features, n, clean, internal, artifacts, cfg):
    pivot = features.copy()
    pivot[:, 5] = cfg["source_turn_reference"]
    shifted = score(pivot, artifacts, cfg)
    turn_dominant = clean.terms[:,5] > np.maximum(0, clean.terms[:,:4].max(axis=1))
    risky = ((features[:,5] >= cfg["source_turn_floor"]) &
             ((turn_dominant & (shifted.cluster != clean.cluster)) |
              ((clean.cluster == 3) & np.isclose(features[:,3],0))))
    normalized = clean.margin/np.maximum(clean.alternative_distance + clean.assigned_distance,1e-12)
    sufficiency = np.minimum(n, 12)/12
    simple = .6*normalized+.4*sufficiency
    assignment = 1-internal["assignment_loss"]
    explanation = 1-internal["explanation_loss"]
    two = .65*assignment + .10*(1-internal["alternative"]) + .25*simple
    three = .45*two + .45*explanation + .10*internal["sign"]
    return {
        "normalized":normalized, "source":risky,
        "R0_a":np.ones(len(n)), "R0_x":np.ones(len(n)),
        "count_a":n, "count_x":n, "margin_a":clean.margin, "margin_x":clean.margin,
        "R1_a":simple,"R1_x":simple,
        "R2_a":two,"R2_x":two,"R3_a":two,"R3_x":three,
        "R4_a":two,"R4_x":three,
    }
