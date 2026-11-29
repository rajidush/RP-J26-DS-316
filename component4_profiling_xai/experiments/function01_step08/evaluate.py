"""Evaluate vectorized aggregation and bounded request-local artifact reuse."""
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import lru_cache
import json
import random
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from threadpoolctl import threadpool_limits

from . import benchmark as b

CONFIG = json.loads((b.HERE / "protocol.json").read_text())


def grouped_features(sessions):
    """Aggregate normalized emotion indicators with the original group denominators."""
    indicators = pd.DataFrame(
        {f"p_{emotion}": sessions["emotional_state"].eq(emotion) for emotion in b.f1.EMOTIONS},
        index=sessions.index,
    )
    shares = indicators.groupby(sessions["child_id"]).mean()
    original_groups = sessions.groupby("child_id")
    shares["selfreg_rate"] = original_groups["self_regulation_shown"].mean().astype(float)
    shares["mean_turns"] = original_groups["dialogue_turns"].mean()
    return shares[b.f1.FEATURES]


@contextmanager
def active(arm):
    """Research harness only. Patches are sequential and scoped to this process."""
    with ExitStack() as stack:
        if arm in ("O2", "O7"):
            stack.enter_context(patch.object(b.f1, "build_features", grouped_features))
        if arm in ("O1", "O7"):
            loader = lru_cache(maxsize=1)(b.BASE_LOADER)
            def load(directory=b.f1.ARTIFACT_DIR):
                return loader(b.Path(directory).resolve())
            stack.enter_context(patch.object(b.f1, "load_artifacts", load))
        yield


def run_report(arm, rows, child=b.CHILD, cutoff=None):
    with active(arm):
        return b.BASE_REPORT(rows, child, cutoff=cutoff)


def result(arm, frame, child=b.CHILD, cutoff=None):
    try:
        return run_report(arm, frame, child, cutoff)
    except (ValueError, TypeError) as error:
        return type(error).__name__, str(error)


def verify_pair(arm, frame, name):
    expected = result("O0", frame)
    actual = result(arm, frame)
    if actual != expected:
        raise AssertionError(f"{name}: complete report mismatch")
    if isinstance(expected[0], str):
        return {"error": expected[0], "fidelity_residual": None}
    clean = b.f1.clean_sessions(frame)
    reference_vectors = b.BASE_FEATURES(clean)
    with active(arm):
        assert_frame_equal(b.f1.build_features(clean), reference_vectors, check_exact=True)
    xai = expected[0]["xai"]["pattern"]
    residual = None
    if xai:
        residual = abs(sum(row["contribution"] for row in xai["feature_contributions"])
                       - xai["distance_margin"])
        if name != "extreme-turn" and residual > CONFIG["numeric_atol"]:
            raise AssertionError(f"{name}: XAI residual {residual}")
    return {"error": None, "fidelity_residual": residual,
            "windows": len(expected[3]), "reason": expected[1]["reason"]}


def calls(arm, rows):
    counts = Counter()

    def tracked(key, fn):
        def call(*args, **kwargs):
            counts[key] += 1
            return fn(*args, **kwargs)
        return call

    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    original_loader = b.BASE_LOADER
    with patch.object(b, "BASE_LOADER", tracked("disk_loads", original_loader)), \
         patch.object(b.f1, "load_artifacts", tracked("disk_loads", original_loader)), \
         patch.object(b.f1, "clean_sessions", tracked("clean", b.f1.clean_sessions)), \
         patch.object(KMeans, "predict", tracked("predict", KMeans.predict)), \
         patch.object(StandardScaler, "transform", tracked("transform", StandardScaler.transform)):
        with active(arm):
            with patch.object(b.f1, "build_features", tracked("aggregate", b.f1.build_features)):
                b.BASE_REPORT(rows, b.CHILD)
    return dict(counts)


def compare(arms, rows, pairs, seed):
    block_rng = random.Random(seed)
    for _ in range(CONFIG["warmups_per_arm"]):
        for arm in arms:
            run_report(arm, rows)
    times = {arm: [] for arm in arms}
    for _ in range(pairs):
        order = list(arms)
        block_rng.shuffle(order)
        for arm in order:
            _, duration = b.elapsed(lambda: run_report(arm, rows))
            times[arm].append(duration)
    return times


def estimates(control, challenger):
    baseline, candidate = np.asarray(control), np.asarray(challenger)
    blocks = np.arange(len(baseline)).reshape(-1, CONFIG["block_size"])
    rng = np.random.default_rng(CONFIG["bootstrap_seed"])
    resample = blocks[rng.integers(len(blocks), size=(CONFIG["bootstrap_draws"], len(blocks)))].reshape(
        CONFIG["bootstrap_draws"], -1)
    reductions = 1 - np.median(candidate[resample], axis=1) / np.median(baseline[resample], axis=1)
    return {
        "median_reduction": 1 - float(np.median(candidate) / np.median(baseline)),
        "median_saving_ms": float(np.median(baseline) - np.median(candidate)),
        "speedup": float(np.median(baseline) / np.median(candidate)),
        "reduction_ci95": np.percentile(reductions, [2.5, 97.5]).tolist(),
    }


def fingerprints():
    paths = [b.HERE / name for name in ("protocol.json", "benchmark.py", "evaluate.py")]
    paths.extend(map(b.Path, (b.f1.__file__, b.evidence.__file__, b.services.__file__)))
    return {str(path.relative_to(b.Path.cwd()).as_posix()): b.hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths}


def development():
    rows = dict(b.workloads(CONFIG["development_seed"]))
    arms = ("O0", "O1", "O2", "O7")
    measurements = {}
    for name in ("dense-4", "dense-100", CONFIG["primary"]):
        frame = rows[name]
        for arm in arms[1:]:
            verify_pair(arm, frame, name)
        raw = compare(arms, frame, CONFIG["development_pairs"], CONFIG["development_seed"])
        measurements[name] = {"raw_ms": raw, "summary": {k: b.summary(v) for k, v in raw.items()},
                              "calls": {arm: calls(arm, frame) for arm in arms}}
    target_calls = measurements[CONFIG["primary"]]["calls"]
    assert target_calls["O0"]["disk_loads"] > 1
    assert target_calls["O1"]["disk_loads"] == target_calls["O7"]["disk_loads"] == 1
    target = measurements[CONFIG["primary"]]["summary"]
    # Prefer the single mechanism when it reaches the practical target in development.
    selected = next((arm for arm in arms[1:] if
                     1 - target[arm]["median"] / target["O0"]["median"]
                     >= CONFIG["minimum_median_reduction"]), None)
    if selected is None:
        selected = min(arms[1:], key=lambda arm: target[arm]["median"])
    b.save("development", measurements)
    b.save("lock", {"selected": selected, "config": CONFIG, "source_sha256": fingerprints()})


def confirm():
    lock = json.loads((b.OUT / "lock.json").read_text())
    assert lock["source_sha256"] == fingerprints() and lock["config"] == CONFIG
    candidate = lock["selected"]
    rows = dict(b.workloads(CONFIG["confirmatory_seed"]))
    equivalence = {name: verify_pair(candidate, frame, name) for name, frame in rows.items()}
    joined = pd.concat([rows["dense-4"], rows["dense-12"].assign(child_id="other")])
    assert result(candidate, joined) == result("O0", rows["dense-4"])
    cutoff = pd.Timestamp("2027-01-01", tz="UTC")
    assert result(candidate, rows["gap"], cutoff=cutoff) == result("O0", rows["gap"], cutoff=cutoff)
    assert b.offline(lambda: run_report(candidate, rows["dense-100"])) == result("O0", rows["dense-100"])
    measured = {}
    for name in (*b.REPRESENTATIVE, "dense-250", "dense-500", "dense-1000", "duration-500", "gap"):
        frame = rows[name]
        pairs = CONFIG["confirmatory_pairs"] if name in b.REPRESENTATIVE else CONFIG["stress_pairs"]
        raw = compare(("O0", candidate), frame, pairs, CONFIG["confirmatory_seed"])
        measured[name] = {
            "raw_ms": raw, "summary": {arm: b.summary(v) for arm, v in raw.items()},
            "paired": estimates(raw["O0"], raw[candidate]),
            "memory": {arm: b.memory(lambda: run_report(arm, frame)) for arm in raw},
            "calls": {arm: calls(arm, frame) for arm in raw},
        }
        b.save("measurements", measured)
    primary = measured[CONFIG["primary"]]["paired"]
    gates = {
        "median_gain": primary["median_reduction"] >= CONFIG["minimum_median_reduction"],
        "paired_ci": primary["reduction_ci95"][0] > CONFIG["minimum_ci_reduction"],
        "p95": all(row["summary"][candidate]["p95"] <= min(CONFIG["p95_limit_ms"],
                    row["summary"]["O0"]["p95"] + max(CONFIG["p95_noise_allowance_ms"],
                    row["summary"]["O0"]["p95"] * CONFIG["p95_max_increase_fraction"]))
                   for key, row in measured.items() if key in b.REPRESENTATIVE),
        "memory": all(row["memory"][candidate]["traced_peak_bytes"] -
                      row["memory"]["O0"]["traced_peak_bytes"] <= CONFIG["max_traced_memory_increase_bytes"]
                      for key, row in measured.items() if key in b.REPRESENTATIVE),
        "equivalence": True, "network_guard": True,
    }
    b.save("results", {"selected": candidate, "equivalence": equivalence, "gates": gates})
    print(candidate, gates, primary, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        {"development": development, "confirm": confirm}[sys.argv[1]]()
