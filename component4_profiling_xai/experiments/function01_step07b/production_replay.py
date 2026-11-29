"""Replay fresh evidence through the actual shared production reporting adapter."""

import json
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from ui import emotional_evidence, overview_summary, theme
from component4_profiling_xai.src import emotional_pattern as f1
from . import run


def integrated_timing(observed, rule):
    child = observed.groupby("child_id").size().idxmax()
    history = observed[observed.child_id.eq(child)].sort_values("timestamp")
    measurements = {}
    with threadpool_limits(limits=1):
        for count in (3, 4, 12, 32, 64, 100):
            rows = f1.clean_sessions(run.old.data.model_input(history.iloc[:count]))
            if len(rows) < count:
                continue
            snapshot = run.old.snapshot(rows, child)
            measurements[count] = {
                "E0_report": run.measure(lambda: run.services.emotional_pattern_report(rows, child)),
                "E3_report": run.measure(lambda: run.view(run.old.snapshot(rows, child), "E3", rule)),
                "E3-M_report": run.measure(lambda: run.view(run.old.snapshot(rows, child), "E3-M", rule)),
                "integrated_report": run.measure(lambda: emotional_evidence.parent_report(rows, child)),
                "integrated_validation": run.measure(lambda: emotional_evidence.validated_view(snapshot)),
            }
    return measurements


def main():
    lock=json.loads((run.OUT/"selection_lock.json").read_text())
    rule=run.old.Rule(**lock["E3"])
    observed,refs=run.old.prior.replay.read_partition(run.OUT,"fresh")
    sample=run.old.prior.replay.split(refs,5,7208)
    indexed=dict(iter(observed[observed.child_id.isin(sample.child_id)].groupby("child_id")))
    checks=0
    mismatches=[]
    with threadpool_limits(limits=1):
        for child,_,day,snap in run.old.make_cases(observed,sample):
            cutoff=run.old.data.START+pd.Timedelta(days=day)
            rows=indexed[child]
            rows=rows[rows.timestamp.lt(cutoff)&rows.arrival.lt(cutoff)]
            rows=f1.clean_sessions(run.old.data.model_input(rows))
            report,actual,period,history=emotional_evidence.parent_report(rows,child,cutoff=cutoff)
            expected=run.view(snap,lock["selected"],rule)
            checks+=1
            for field in ("current_pattern","overall_pattern","trend","severity_change","xai","timeline"):
                if report.get(field)!=snap["report"].get(field):
                    mismatches.append([child,day,field])
            if actual!=expected or period!=snap["scope"]:
                mismatches.append([child,day,"validated_view"])
            for row in history:
                window=rows[rows.timestamp.ge(pd.Timestamp(row["date"],tz="UTC")) &
                    rows.timestamp.lt(pd.Timestamp(row["date"],tz="UTC")+pd.Timedelta(days=14))]
                if row["counts"]!=run.old.count_rows(window):
                    mismatches.append([child,day,"history"])
    cross=0
    for child in sample.groupby(["generator","scenario"]).head(1).child_id:
        rows=f1.clean_sessions(run.old.data.model_input(indexed[child]))
        _,detail,_,history=emotional_evidence.parent_report(rows,child)
        overview=overview_summary.emotional_summary(rows,child)
        cross+=1
        if (overview.message,overview.change,overview.related)!=(detail["label"],detail["temporal"],detail["guidance"]):
            mismatches.append([child,"full","overview"])
        if history and any("cluster" in trace.name.lower() for trace in theme.recorded_emotion_history_figure(history).data):
            mismatches.append([child,"full","history_labels"])
    timings = integrated_timing(observed, rule)
    desktop_limit = json.loads((run.HERE / "protocol.json").read_text())["desktop_report_p95_ms"]
    within_desktop_limit = all(row["integrated_report"]["median_p95_ms"][1] <= desktop_limit
                               for row in timings.values())
    run.old.io.write_json(run.OUT/"production_replay.json",{
        "lock_sha256":run.old.io.digest(run.OUT/"selection_lock.json"),
        "fresh_children":len(sample),"report_checks":checks,"overview_detail_checks":cross,
        "mismatches":mismatches,"added_model_scoring_calls":0,
        "desktop_runtime": timings, "within_desktop_limit": within_desktop_limit,
        "added_model_artifact_bytes": 0,
        "reporting_adapter_source_bytes": Path(emotional_evidence.__file__).stat().st_size,
    })
    assert not mismatches and within_desktop_limit, mismatches


if __name__=="__main__":
    main()
