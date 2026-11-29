"""Measure active Step 07B reports using deterministic, in-memory workloads."""
import cProfile
import ctypes
from ctypes import wintypes
import hashlib
import json
import os
from pathlib import Path
import pstats
import random
import socket
import subprocess
import sys
from time import perf_counter
import tracemalloc
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits, threadpool_info

from ui import emotional_evidence as evidence, services

f1 = services._f1_module()

HERE = Path(__file__).resolve().parent
OUT = HERE / "generated"
COUNTS = (3, 4, 12, 32, 64, 100, 250, 500, 1000)
REPRESENTATIVE = tuple(f"dense-{n}" for n in COUNTS[:6]) + ("duration-100",)
BASE_REPORT = evidence.parent_report
BASE_FEATURES = f1.build_features
BASE_LOADER = f1.load_artifacts
CHILD = "step08-fictional"


def workloads(seed):
    rng = random.Random(seed)
    start = pd.Timestamp("2026-01-01", tz="UTC")
    for name, count, span in (
        *((f"dense-{n}", n, min(98, 2 * n)) for n in COUNTS),
        ("duration-100", 100, 364), ("duration-500", 500, 728),
        ("gap", 12, 250), ("fallback", 4, 56), ("empty", 0, 1),
        ("specific", 5, 5), ("source", 4, 5), ("sparse", 2, 28),
        ("duplicate", 8, 14), ("bad-turn", 5, 7), ("bad-time", 5, 7),
        ("bad-flag", 5, 7), ("bad-label", 5, 7), ("conflict", 5, 7),
        ("extreme-turn", 5, 7),
    ):
        rows = []
        for i in range(count):
            day = i * span // max(count, 1)
            if name == "gap":
                day = i if i < 6 else 240 + i
            label = "calm" if name in ("specific", "source") else rng.choice(f1.EMOTIONS)
            turns = 5 if name == "source" else (2 if name == "specific" else rng.randint(1, 7))
            rows.append([CHILD, f"{name}-{i}", start + pd.Timedelta(days=day, seconds=i),
                         label, False if name in ("specific", "source") else rng.random() < .3, turns])
        frame = pd.DataFrame(rows, columns=f1.REQUIRED_COLUMNS)
        if name == "duplicate":
            frame = pd.concat([frame, frame.iloc[:1]], ignore_index=True)
        if name == "conflict":
            frame.loc[1, "session_id"] = frame.loc[0, "session_id"]
        if name == "bad-turn":
            frame.loc[0, "dialogue_turns"] = 0
        if name == "bad-time":
            frame.loc[0, "timestamp"] = pd.NaT
        if name == "bad-flag":
            frame["self_regulation_shown"] = frame["self_regulation_shown"].astype(object)
            frame.loc[0, "self_regulation_shown"] = None
        if name == "bad-label":
            frame.loc[0, "emotional_state"] = "invalid"
        if name == "extreme-turn":
            frame.loc[0, "dialogue_turns"] = 10**15
        yield name, frame


def save(name, value):
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(value, indent=2), encoding="utf-8")


def summary(values):
    return dict(median=float(np.median(values)), p95=float(np.percentile(values, 95)),
                maximum=max(values), mad=float(np.median(abs(values - np.median(values)))))


def elapsed(action):
    before = perf_counter()
    return action(), (perf_counter() - before) * 1000


def process_memory():
    class Counters(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                "peak", "rss", "peak_paged", "paged", "peak_nonpaged",
                "nonpaged", "pagefile", "peak_pagefile")]
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    query = ctypes.WinDLL("psapi").GetProcessMemoryInfo
    query.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    info = Counters()
    info.size = ctypes.sizeof(info)
    if not query(kernel.GetCurrentProcess(), ctypes.byref(info), info.size):
        raise ctypes.WinError()
    return {"rss_bytes": info.rss, "lifetime_peak_rss_bytes": info.peak}


def memory(action):
    before = process_memory()
    tracemalloc.start()
    try:
        action()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return {"before": before, "after": process_memory(), "traced_peak_bytes": peak}


def offline(action):
    with patch.object(socket.socket, "connect", side_effect=RuntimeError("network disabled")), \
         patch.object(socket.socket, "connect_ex", side_effect=RuntimeError("network disabled")), \
         patch.object(socket, "getaddrinfo", side_effect=RuntimeError("network disabled")):
        return action()


def profile():
    rows = dict(workloads(8101))["duration-100"]
    clean = f1.clean_sessions(rows)
    model, scaler, metadata = BASE_LOADER()
    features = BASE_FEATURES(clean)[metadata["features"]]
    vector = scaler.transform(features)
    report, view, scope, history = BASE_REPORT(rows, CHILD)
    actions = {
        "load_artifacts": BASE_LOADER, "cleaning": lambda: f1.clean_sessions(rows),
        "aggregate": lambda: BASE_FEATURES(clean), "scale": lambda: scaler.transform(features),
        "predict": lambda: model.predict(vector), "windows_and_T0": lambda: f1.build_emotion_trend(clean),
        "T0_explanation": lambda: f1.explain_emotion_trend(
            {"trend": report["trend"], "severity_change": report["severity_change"],
             "windows": report["xai"]["trend"]["earlier_windows"]}, metadata),
        "centroid_XAI_including_loading": lambda: f1.explain_pattern(clean),
        "E3M_validation": lambda: evidence.validated_view({
            "report": report, "counts": history[-1]["counts"], "scope": scope,
            "earlier": None, "stale": False}),
        "history_counts_only": lambda: [
            evidence._counts(services._window_sessions(clean, item["date"], 14)) for item in history],
        "guidance_readout": lambda: (view["guidance"], view["question"]),
        "backend_report": lambda: BASE_REPORT(rows, CHILD),
    }
    stages = {}
    for name, action in actions.items():
        action()
        stages[name] = summary([elapsed(action)[1] for _ in range(20)])
    profiler = cProfile.Profile()
    profiler.runcall(BASE_REPORT, rows, CHILD)
    stats = pstats.Stats(profiler).strip_dirs().sort_stats("cumulative")
    top = [{"function": str(item), "calls": stats.stats[item][1],
            "cumulative_ms": stats.stats[item][3] * 1000} for item in stats.fcn_list[:40]]
    save("profile", {"stages_ms": stages, "profile": top, "threads": threadpool_info()})


def cold():
    source = """
import json, time, os
a=time.perf_counter()
from component4_profiling_xai.experiments.function01_step08 import benchmark as b
from threadpoolctl import threadpool_limits
after_import=time.perf_counter()
with threadpool_limits(limits=1):
 rows=dict(b.workloads(8301))["duration-100"]
 ready=time.perf_counter()
 load_times=[]
 def tracked_load(path):
  artifacts, duration=b.elapsed(lambda: b.BASE_LOADER(path))
  load_times.append(duration)
  return artifacts
 with b.patch.object(b.f1, "load_artifacts", tracked_load):
  b.offline(lambda: b.BASE_REPORT(rows,b.CHILD))
 end=time.perf_counter()
 print(json.dumps(dict(import_ms=(after_import-a)*1000, prep_ms=(ready-after_import)*1000,
  first_report_ms=(end-ready)*1000, first_load_ms=load_times[0], total_load_ms=sum(load_times), load_calls=len(load_times),
  process=b.process_memory())))
"""
    observations = []
    for _ in range(10):
        result, wall = elapsed(lambda: subprocess.check_output([sys.executable, "-c", source], text=True))
        observations.append({**json.loads(result), "launch_to_exit_ms": wall})
    save("cold", {"runs": observations,
                  "milliseconds": {k: summary([row[k] for row in observations])
                                   for k in observations[0] if k.endswith("_ms")}})


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        {"profile": profile, "cold": cold}[sys.argv[1]]()
