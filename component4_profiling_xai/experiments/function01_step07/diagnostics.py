"""Supplementary full-history timing and record-level reporting checks."""

import json
from time import perf_counter
import tracemalloc

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import run
from .evidence import Rule, validate
from component4_profiling_xai.src import emotional_pattern as f1
from ui import services
from ui.overview_summary import emotional_summary
from ui.parent_guidance_view import parent_guidance_view, parent_xai_view


def measured(action):
    action()
    elapsed=[]
    for _ in range(20):
        start=perf_counter()
        action()
        elapsed.append((perf_counter()-start)*1000)
    tracemalloc.start()
    try:
        action()
        peak=tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return {"median_p95_ms":np.percentile(elapsed,[50,95]).tolist(),"peak_python_bytes":peak}


def main():
    p=run.OUT
    lock=json.loads((p/"selection_lock.json").read_text())
    r=json.loads((p/"results.json").read_text())
    assert all(run.io.digest(p/k)==v for k,v in r["outputs_sha256"].items())
    rule=Rule(**lock["selected"])
    observed,refs=run.prior.replay.read_partition(p,"fresh")
    identifier=observed.groupby("child_id").size().idxmax()
    history=observed[observed.child_id.eq(identifier)].sort_values("timestamp")
    timings={}
    for n in (12,32,64,100):
        rows=f1.clean_sessions(run.data.model_input(history.iloc[:n]))
        if len(rows)<n:
            continue
        snap=run.snapshot(rows,identifier)
        report=snap["report"]
        view=validate(snap,rule)
        timings[n]={
            "production_report":measured(lambda:services.emotional_pattern_report(rows,identifier,f1.ARTIFACT_DIR)),
            "report_plus_candidate":measured(lambda:validate(run.snapshot(rows,identifier),rule)),
            "validation_and_preparation":measured(lambda:validate(snap,rule)),
            "production_explanation_preparation":measured(lambda:parent_xai_view(report)),
            "production_guidance_preparation":measured(lambda:parent_guidance_view(report)),
            "candidate_explanation_projection":measured(lambda:(view["label"],view["observation"])),
            "candidate_guidance_projection":measured(lambda:(view["guidance"],view["question"])),
        }
    checks=[]
    for child in refs.groupby(["generator","scenario"]).head(1).child_id:
        rows=f1.clean_sessions(run.data.model_input(observed[observed.child_id.eq(child)]))
        snap=run.snapshot(rows,child)
        display=validate(snap,Rule("E0"))
        overview=emotional_summary(rows,child)
        checks.append(overview.message==display["label"])
    run.io.write_json(p/"diagnostics.json",{"lock_sha256":run.io.digest(p/"selection_lock.json"),
        "full_history_timing":timings,"existing_overview_detail_pattern_checks":len(checks),
        "existing_overview_detail_pattern_mismatches":checks.count(False),
        "research_candidate_additional_model_scoring_calls":0,
        "diagnostic_source_sha256":run.io.digest(run.HERE/"diagnostics.py")})


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
