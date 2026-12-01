"""Research-only representations, weighted fitting and exact distance decomposition."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.linalg import helmert
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from component4_profiling_xai.src import emotional_pattern as f1

FEATURES = f1.FEATURES
ARMS = {
    "M1": ("six", "whole"), "M2": ("six", "window"),
    "M3": ("no_turns", "whole"), "M4": ("no_flag", "whole"),
    "M5": ("shares", "whole"), "M6": ("ilr", "whole"),
    "M7": ("balanced", "whole"),
}
ARMS.update({f"{name}W": (rep, "window") for name, (rep, unit) in tuple(ARMS.items())
             if name in {"M3", "M4", "M5", "M6", "M7"}})
COLUMNS = {
    "six": FEATURES, "balanced": FEATURES,
    "no_turns": FEATURES[:5], "no_flag": FEATURES[:4] + FEATURES[5:],
    "shares": FEATURES[:4], "ilr": ["balance_1", "balance_2", "balance_3"],
}


def represent(frame, rep, smoothing):
    if rep == "ilr":
        counts = np.rint(frame[FEATURES[:4]].to_numpy() * frame.n.to_numpy()[:, None])
        values = np.log(counts + smoothing) @ helmert(4).T
    else:
        values = frame[COLUMNS[rep]].to_numpy()
    return values


@dataclass
class Candidate:
    rep: str
    unit: str
    scaler: object
    model: object
    weights: np.ndarray
    smoothing: float
    alignment: np.ndarray
    fit_seconds: float = 0.0

    def transform(self, frame):
        values = (frame[FEATURES] if self.unit == "frozen"
                  else represent(frame, self.rep, self.smoothing))
        return self.scaler.transform(values) * self.weights

    def score(self, frame):
        z = self.transform(frame)
        assigned = self.model.predict(z)
        terms = (z[:, None, :] - self.model.cluster_centers_[None, :, :]) ** 2
        distances = terms.sum(axis=2)
        i = np.arange(len(z))
        nearest = distances.copy()
        nearest[i, assigned] = np.inf
        alternative = nearest.argmin(axis=1)
        contribution = terms[i, alternative] - terms[i, assigned]
        margin = distances[i, alternative] - distances[i, assigned]
        residual = abs(contribution.sum(axis=1) - margin)
        if np.max(residual, initial=0) > 1e-12:
            raise AssertionError("Contribution reconstruction failed")
        return assigned, alternative, margin, contribution, residual


def child_weights(frame):
    counts = frame.groupby("child_id").child_id.transform("size")
    return (1 / counts).to_numpy()


def fit(frame, rep, unit, seed, smoothing):
    start = perf_counter()
    columns = COLUMNS[rep]
    weights = np.sqrt([0.75] * 4 + [1.5] * 2) if rep == "balanced" else np.ones(len(columns))
    x = represent(frame, rep, smoothing)
    sample = child_weights(frame) if unit == "window" else None
    scaler = StandardScaler().fit(x, sample_weight=sample)
    model = KMeans(n_clusters=4, init="k-means++", n_init=10, max_iter=300,
                   tol=1e-4, random_state=seed).fit(scaler.transform(x) * weights, sample_weight=sample)
    return Candidate(rep, unit, scaler, model, weights, smoothing, np.arange(4), perf_counter()-start)


def align(candidate, anchor, reference_labels):
    own = candidate.score(anchor)[0]
    counts = np.zeros((4, 4), dtype=int)
    np.add.at(counts, (own, reference_labels), 1)
    i, j = linear_sum_assignment(counts, maximize=True)
    candidate.alignment[i] = j
    return {"mapping": candidate.alignment.tolist(), "contingency": counts.tolist(),
            "agreement": float(counts[i, j].sum() / len(anchor))}

