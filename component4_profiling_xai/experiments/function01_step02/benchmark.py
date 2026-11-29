"""Synthetic observed sessions and separate descriptive reference records."""

import numpy as np
import pandas as pd

from component4_profiling_xai.src import emotional_pattern as f1

START = pd.Timestamp("2027-01-01", tz="UTC")
SCENARIOS = ("stable", "gradual", "abrupt", "temporary", "recurrent")
FIELDS = f1.REQUIRED_COLUMNS + ["arrival"]
LABELS = np.asarray(f1.EMOTIONS)
CONFUSIONS = ((1, 3), (0, 2, 3), (1, 3), (0, 1, 2))


def trajectory(day, scenario, onset, duration):
    age = day - onset
    if age < 0 or scenario == "stable":
        return 0.0
    if scenario == "gradual":
        return min((age + 1) / duration, 1.0)
    if scenario == "temporary":
        return float(age < duration)
    if scenario == "recurrent":
        return float(age % (2 * duration) < duration)
    return 1.0


def stochastic(rng, days, scenario, onset, duration, gap, start):
    frequency = rng.uniform(0.25, 1.15)
    base = rng.dirichlet([3, 3, 3, 3])
    destination = rng.dirichlet([1.7, 1.7, 1.7, 1.7])
    flag_rate = rng.uniform(0.03, 0.24)
    for day in range(start, days):
        weight = trajectory(day, scenario, onset, duration)
        missing = gap <= day < gap + 10 or rng.random() < 0.08 + 0.08 * weight
        if missing:
            continue
        composition = (1 - weight) * base + weight * destination
        for _ in range(rng.poisson(frequency)):
            label = rng.choice(4, p=composition)
            flag = rng.random() < flag_rate + 0.14 * (label == 0)
            turns = 2 + rng.poisson(0.45 + 0.65 * (label == 3))
            yield day, label, flag, min(turns, 8)


def scheduled(rng, days, scenario, onset, duration, gap, start):
    # Appointments and shifting blocks of expression cues, independent of A's process.
    weekdays = rng.choice(7, size=rng.integers(2, 6), replace=False)
    dominant, alternate = rng.choice(4, size=2, replace=False)
    base_deck = np.array([dominant] * 4 + [alternate] * 2 + list(range(4)))
    shifted_deck = np.array([alternate] * 4 + [dominant] * 2 + list(range(4)))
    flag_rate = rng.uniform(0.02, 0.38)
    appointment_shift = rng.integers(14, 98)
    short_unclear = rng.random() < 0.7
    for day in range(start, days):
        weekday = (day + int(day >= appointment_shift)) % 7
        if weekday not in weekdays or gap <= day < gap + 14 or rng.random() < 0.12:
            continue
        deck = shifted_deck if rng.random() < trajectory(day, scenario, onset, duration) else base_deck
        for _ in range(1 + int(rng.random() < 0.18)):
            label = rng.choice(deck)
            flag = rng.random() < flag_rate
            turns = rng.integers(2, 4) if label == 3 and short_unclear else rng.integers(2, 7)
            yield day, label, flag, turns


def generate(partition, n, seed, config):
    if n % 10:
        raise ValueError("Each partition must balance ten generator-by-scenario cells")
    rng = np.random.default_rng(seed)
    sessions, references = [], []
    for i in range(n):
        generator = "AB"[i % 2]
        scenario = SCENARIOS[(i // 2) % len(SCENARIOS)]
        child = f"F1-{partition}-{rng.bytes(8).hex()}"
        onset = int(rng.choice([27, 28, 29, 41, 42, 43, 55, 56, 57]))
        duration = int(rng.integers(7, 23) if scenario == "temporary" else rng.integers(12, 28))
        start = int(rng.integers(14, 57)) if rng.random() < 0.13 else 0
        gap = int(rng.integers(15, 95)) if rng.random() < 0.42 else -30
        mechanism = stochastic if generator == "A" else scheduled
        references.append((child, partition, generator, scenario, onset, duration, start, gap))
        for j, (day, label, flag, turns) in enumerate(mechanism(
            rng, config["days"], scenario, onset, duration, gap, start
        )):
            if rng.random() < config["noise_rates"][generator]:
                label = rng.choice(CONFUSIONS[label])
            event = START + pd.Timedelta(days=day, minutes=int(rng.integers(480, 1320)))
            delay = int(rng.integers(1, 11)) if rng.random() < 0.10 else 0
            arrival = event + pd.Timedelta(days=delay, minutes=5)
            sessions.append((child, f"{child}-{j}", event, LABELS[label], bool(flag), int(turns), arrival))
    return (
        pd.DataFrame(sessions, columns=FIELDS),
        pd.DataFrame(references, columns=[
            "child_id", "partition", "generator", "scenario", "onset_day",
            "duration_days", "observation_start_day", "gap_start_day",
        ]),
    )


def model_input(observed):
    return observed.loc[:, f1.REQUIRED_COLUMNS]


def available(observed, cutoff):
    return observed.loc[(observed.timestamp < cutoff) & (observed.arrival < cutoff)]


def validate(observed, references, partition, config):
    if list(observed) != FIELDS:
        raise ValueError("Unexpected observed fields")
    ids = references.child_id
    if (ids.isna().any() or ids.duplicated().any()
            or not ids.str.fullmatch(rf"F1-{partition}-[a-f0-9]{{16}}").all()
            or not observed.child_id.isin(ids).all()
            or not references.partition.eq(partition).all()):
        raise ValueError("Invalid child membership")
    if observed.session_id.isna().any() or observed.session_id.duplicated().any():
        raise ValueError("Invalid session IDs")
    if (observed.isna().any().any() or not observed.self_regulation_shown.map(type).eq(bool).all()
            or (observed.arrival < observed.timestamp).any()
            or (observed.timestamp < START).any()
            or (observed.timestamp >= START + pd.Timedelta(days=config["days"])).any()):
        raise ValueError("Invalid observation schema or timestamps")
    counts = references.groupby(["generator", "scenario"]).size()
    if len(counts) != 10 or counts.nunique() != 1:
        raise ValueError("Unbalanced benchmark cells")
    cleaned = f1.clean_sessions(model_input(observed))
    if len(cleaned) != len(observed):
        raise ValueError("Duplicate observations")
    return cleaned
