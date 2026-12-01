"""Research-only descriptive temporal rules evaluated on completed observation windows."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from component4_profiling_xai.src import emotional_pattern as f1


@dataclass(frozen=True)
class Policy:
    kind: str
    measure: str = "tv"
    threshold: float = .35
    recovery: float = .20
    cosine: float = .50
    reference: str = "frozen"
    persistence: int = 2
    anchor: str = "calendar"


def distance(left, right, measure):
    if measure == "tv":
        return float(np.abs(right - left).sum() / 2)
    if measure == "max_share":
        return float(np.abs(right - left).max())
    midpoint = (left + right) / 2
    total = 0.
    for values in (left, right):
        keep = values > 0
        total += float(np.sum(values[keep] * np.log2(values[keep] / midpoint[keep])))
    return float(np.sqrt(max(0., total / 2)))


def visible(rows, cutoff):
    return rows.loc[(rows.timestamp < cutoff) & (rows.arrival < cutoff)]


def counts(rows, cutoff, origin, window_days, anchor):
    if anchor == "first" and len(rows):
        origin = rows.timestamp.min().normalize()
    total = max(0, (cutoff - origin).days // window_days)
    result = np.zeros((total, len(f1.EMOTIONS)), dtype=int)
    slot = (rows.timestamp - origin).dt.days.to_numpy() // window_days
    emotion = pd.Categorical(rows.emotional_state, categories=f1.EMOTIONS).codes
    valid = (slot >= 0) & (slot < total)
    np.add.at(result, (slot[valid], emotion[valid]), 1)
    return result


def describe(previous, current, minimum):
    previous_total, current_total = int(previous.sum()), int(current.sum())
    if not previous_total or current_total < minimum:
        return None
    before, after = previous / previous_total, current / current_total
    return {"reference_counts": previous.tolist(), "recent_counts": current.tolist(),
            "reference_n": previous_total, "recent_n": current_total,
            "delta": (after-before).tolist(), "labels": list(f1.EMOTIONS)}


def explanation(status, evidence):
    if evidence is None:
        return "There are too few recorded sessions in comparable periods."
    label = int(np.argmax(np.abs(evidence["delta"])))
    first = evidence["reference_counts"][label]
    second = evidence["recent_counts"][label]
    observation = (f"{evidence['labels'][label].capitalize()} was recorded in "
                   f"{first} of {evidence['reference_n']} earlier sessions and "
                   f"{second} of {evidence['recent_n']} recent sessions.")
    summary = {
        "recent": "The recent difference needs more observations to establish persistence.",
        "sustained": "The difference met the repeated-evidence requirement.",
        "temporary": "The observations returned toward the earlier distribution after a provisional change.",
        "recovered": "The observations returned toward the earlier distribution after a sustained difference.",
        "ambiguous": "The available comparisons do not establish a consistent recent difference.",
        "no_clear_change": "The recent difference did not reach the comparison threshold.",
    }
    return f"{observation} {summary[status]}"


def assess(table, policy, minimum=3):
    """Replay the available completed windows; freeze the reference while a shift is pending."""
    good = table.sum(axis=1) >= minimum
    state, evidence = "insufficient", None
    reference = first = None
    reference_windows = []
    streak = recovery = 0
    confirmed = False
    for i, current in enumerate(table):
        if not good[i]:
            state, evidence = "insufficient", None
            if policy.kind == "T3":
                streak = recovery = 0
            continue
        past = np.flatnonzero(good[:i])
        lookback = past[past >= i - 3]
        if policy.reference == "adjacent":
            indices = past[-1:] if len(past) and past[-1] == i-1 else []
        elif policy.reference == "fixed":
            indices = past[:2] if len(past) >= 2 else []
        else:
            indices = lookback[-2:] if len(lookback) >= 2 else []
        if reference is None and not len(indices):
            state, evidence = "insufficient", None
            continue
        chosen = reference if reference is not None else table[indices].sum(axis=0)
        evidence = describe(chosen, current, minimum)
        delta = np.asarray(evidence["delta"])
        change = distance(chosen/chosen.sum(), current/current.sum(), policy.measure)
        evidence.update(distance=change, measure=policy.measure, recent_window=i,
                        reference_windows=reference_windows if reference is not None else list(map(int, indices)))
        if policy.kind == "T1":
            state = "recent" if change >= policy.threshold else "no_clear_change"
            continue
        recovery_limit = policy.recovery
        if policy.measure == "max_share":
            recovery_limit *= .8
        if reference is not None and change <= recovery_limit:
            recovery += 1
            streak = 0
            if recovery < 2:
                state = "ambiguous"
                continue
            state = "recovered" if confirmed else "temporary"
            reference = first = None
            reference_windows = []
            streak = recovery = 0
            confirmed = False
            continue
        recovery = 0
        if change < policy.threshold:
            state = "ambiguous" if reference is not None else "no_clear_change"
            if policy.kind == "T3":
                streak = 0
            continue
        if first is None or reference is None:
            first = delta
            if policy.reference in {"frozen", "fixed"}:
                reference = chosen
                reference_windows = list(map(int, indices))
        consistent = first is None or float(first @ delta / (np.linalg.norm(first) * np.linalg.norm(delta))) >= policy.cosine
        if policy.kind == "T3" and not consistent:
            state, streak = "ambiguous", 0
            continue
        streak += 1
        confirmed = confirmed or streak >= policy.persistence
        state = "sustained" if streak >= policy.persistence else "recent"
        evidence["confirming_windows"] = streak
    return state, evidence
