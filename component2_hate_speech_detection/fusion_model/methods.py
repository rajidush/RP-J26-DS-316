"""The learned methods: logistic regression, and a small gated network, over C2's recorded signals.

Both give three probabilities (bullying or threat, self-harm, grooming) from the same record of signals.

    logistic   one weight per signal, the same for every message
    gated      a gate first gives every signal a weight between 0 and 1 for this one message, from all the
               signals, which of them are missing, and (when given) how clearly the message was read;
               then one layer of 32 units gives the three scores

A missing signal enters as 0 with its "missing" flag set, so it can never be mistaken for a low score.
In training, whole models are hidden at random, so the network also learns to work without one.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..src.engine.signals import SIGNAL_NAMES
from .data import HARMS

HIDDEN, LEARNING_RATE, WEIGHT_DECAY, BATCH, MAX_EPOCHS, HIDE = 32, 3e-3, 1e-2, 128, 60, 0.1

QUALITY = tuple(n for n in SIGNAL_NAMES if n == "read_confidence" or n.startswith("source."))
TARGET_WORDS = tuple(n for n in SIGNAL_NAMES if n.startswith("target_words."))
# Never used: asking the model who would be hurt is too slow for rule R5, so the fusion reads it from the words.
# The messages here have no picture. The meme score joins the picked text fusion in memes.py.
LEFT_OUT = tuple(n for n in SIGNAL_NAMES if n.startswith("target_model.") or n == "meme_model")
BASE = tuple(n for n in SIGNAL_NAMES if n not in QUALITY + TARGET_WORDS + LEFT_OUT)
MODELS = ("hate_model", "toxic_model", "self_harm_model", "grooming_model")

EDGE = 1e-3
SCALE = float(np.log((1 - EDGE) / EDGE))


def matrix(records: Sequence[Dict[str, float]], names: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    """(values, missing flags). Probabilities go to the log-odds scale, -1 to 1, so all models share one scale."""
    raw = np.array([[np.nan if r[n] is None else r[n] for n in names] for r in records], dtype=np.float64).reshape(len(records), len(names))
    missing = np.isnan(raw)
    p = np.clip(np.where(missing, 0.5, raw), EDGE, 1 - EDGE)
    values = np.log(p / (1 - p)) / SCALE
    flags = np.array([n.startswith(("context.", "target_words.", "source.")) for n in names])
    values = np.where(flags, np.where(missing, 0.0, raw), values)
    return values.astype(np.float32), missing.astype(np.float32)


@dataclass
class Data:
    records: List[Dict[str, float]]
    y: np.ndarray       # n x 3; nan where the source does not label that kind of harm
    groups: np.ndarray  # message id: all copies of one message stay on the same side of a split
    weight: Optional[np.ndarray] = None  # how much each copy counts; the same for all if not given

    def __post_init__(self) -> None:
        if self.weight is None:
            self.weight = np.ones(len(self.records))

    def part(self, index: np.ndarray) -> "Data":
        return Data([self.records[i] for i in index], self.y[index], self.groups[index], self.weight[index])


class Logistic:
    def __init__(self, names: Sequence[str], seed: int = 0) -> None:
        self.names, self.models = tuple(names), []

    def _x(self, records) -> np.ndarray:
        return np.hstack(matrix(records, self.names))

    def fit(self, data: Data, epochs: int = 0) -> "Logistic":
        from sklearn.linear_model import LogisticRegression

        x = self._x(data.records)
        for k in range(len(HARMS)):
            known = ~np.isnan(data.y[:, k])
            model = LogisticRegression(C=1.0, max_iter=2000)
            self.models.append(model.fit(x[known], data.y[known, k].astype(int), sample_weight=data.weight[known]))
        return self

    def predict(self, records) -> np.ndarray:
        x = self._x(records)
        return np.column_stack([m.predict_proba(x)[:, 1] for m in self.models])

    @property
    def parameters(self) -> int:
        return sum(m.coef_.size + 1 for m in self.models)

    def frozen(self) -> "Frozen":
        return Frozen(self.names, np.vstack([m.coef_[0] for m in self.models]), np.array([m.intercept_[0] for m in self.models]))


@dataclass
class Frozen:
    """A fitted Logistic as plain numbers. Fitting it again can stop a little earlier or later on another number of threads."""
    names: Tuple[str, ...]
    weights: np.ndarray  # one row for each kind of harm: the signals, then their missing flags
    bias: np.ndarray

    def predict(self, records) -> np.ndarray:
        return _sigmoid(np.hstack(matrix(records, self.names)) @ self.weights.T + self.bias)

    @property
    def parameters(self) -> int:
        return self.weights.size + self.bias.size


class Gated:
    """`names` are the signals that are weighted; `quality` only informs the gate."""

    def __init__(self, names: Sequence[str], quality: Sequence[str] = (), seed: int = 0) -> None:
        self.names, self.quality, self.seed = tuple(names), tuple(quality), seed
        self.weights: Dict[str, np.ndarray] = {}
        self.curve: List[float] = []

    def _inputs(self, records) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x, m = matrix(records, self.names)
        q = np.hstack(matrix(records, self.quality)) if self.quality else np.zeros((len(records), 0), np.float32)
        return x, m, q

    def fit(self, data: Data, epochs: int = MAX_EPOCHS, watch: Data = None) -> "Gated":
        import torch

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        x, m, q = (torch.from_numpy(a) for a in self._inputs(data.records))
        counts = torch.from_numpy((~np.isnan(data.y) * data.weight[:, None]).astype(np.float32))  # 0 where the label is unknown
        y = torch.from_numpy(np.nan_to_num(data.y).astype(np.float32))
        n = len(self.names)
        gate = torch.nn.Linear(2 * n + q.shape[1], n)
        hidden, out = torch.nn.Linear(n, HIDDEN), torch.nn.Linear(HIDDEN, len(HARMS))
        params = [p for layer in (gate, hidden, out) for p in layer.parameters()]
        optimiser = torch.optim.AdamW(params, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        columns = [[i for i, name in enumerate(self.names) if name.startswith(model)] for model in MODELS]
        for _ in range(epochs):
            order = rng.permutation(len(x))
            for start in range(0, len(order), BATCH):
                b = torch.from_numpy(order[start:start + BATCH])
                xb, mb = x[b].clone(), m[b].clone()
                for cols in columns:
                    if cols:
                        hide = torch.from_numpy((rng.random(len(b)) < HIDE).astype(np.float32))[:, None]
                        xb[:, cols] *= 1 - hide
                        mb[:, cols] = torch.maximum(mb[:, cols], hide)
                g = torch.sigmoid(gate(torch.cat([xb, mb, q[b]], 1)))
                z = out(torch.relu(hidden(g * xb)))
                loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y[b], reduction="none")
                loss = (loss * counts[b]).sum() / counts[b].sum()
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
            if watch is not None:
                self._take(gate, hidden, out)
                self.curve.append(log_loss(self.predict(watch.records), watch.y, watch.weight))
        self._take(gate, hidden, out)
        return self

    def _take(self, gate, hidden, out) -> None:
        for name, layer in (("gate", gate), ("hidden", hidden), ("out", out)):
            self.weights[name] = layer.weight.detach().numpy().astype(np.float64).copy()
            self.weights[f"{name}_bias"] = layer.bias.detach().numpy().astype(np.float64).copy()

    def gates(self, records) -> np.ndarray:
        """The weight each signal got for each message: what the demo shows."""
        x, m, q = self._inputs(records)
        return _sigmoid(np.hstack([x, m, q]) @ self.weights["gate"].T + self.weights["gate_bias"])

    def predict(self, records) -> np.ndarray:
        x, _, _ = self._inputs(records)
        w = self.weights
        h = np.maximum(0.0, (self.gates(records) * x) @ w["hidden"].T + w["hidden_bias"])
        return _sigmoid(h @ w["out"].T + w["out_bias"])

    @property
    def parameters(self) -> int:
        return sum(w.size for w in self.weights.values())


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def log_loss(p: np.ndarray, y: np.ndarray, weight: np.ndarray) -> float:
    known = ~np.isnan(y)
    q = np.clip(p[known], 1e-6, 1 - 1e-6)
    t = y[known]
    return float(-np.average(t * np.log(q) + (1 - t) * np.log(1 - q), weights=np.repeat(weight[:, None], y.shape[1], 1)[known]))
