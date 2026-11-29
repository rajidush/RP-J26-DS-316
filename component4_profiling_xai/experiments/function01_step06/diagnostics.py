"""Reproduce locked comparison outputs and summarize historical support and update behavior."""

import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import run
from .personal import Policy


def main():
    p=run.OUT
    lock=json.loads((p/"selection_lock.json").read_text())
    result=json.loads((p/"results.json").read_text())
    cfg=lock["config"]
    observed,refs=run.replay.read_partition(p,"fresh")
    table=run.design_table(observed,refs,cfg,production=False)
    selected=Policy(**lock["selected"])
    trace=run.trace(table,selected,cfg)
    saved=pd.read_csv(p/"fresh_selected_trace.csv.gz")
    for col in ("child_id","day","status","signal","covered","update","freeze_age"):
        pd.testing.assert_series_equal(trace[col],saved[col])
    duplicate=pd.concat([observed,observed.iloc[:1]],ignore_index=True)
    # A single child is enough to exercise the replay's actual deduplication path.
    child=observed.child_id.iloc[0]
    one=refs[refs.child_id.eq(child)]
    added=run.design_table(duplicate[duplicate.child_id.eq(child)],one,cfg,production=False)
    expected=trace[trace.child_id.eq(child)].reset_index(drop=True)
    current=run.trace(added,selected,cfg).reset_index(drop=True)
    assert expected.to_dict("records")==current.to_dict("records")

    eligible=table.calendar.map(lambda x:int((x[:-1].sum(axis=1)>=3).sum()))
    report=trace.assign(history_band=pd.cut(eligible,[-1,0,1,2,3,10],
                          labels=["0","1","2","3","4+"]))
    bands={str(name):{"cutoffs":len(part),"covered":int(part.covered.sum()),
                       "coverage":float(part.covered.mean()),"signals":int(part.signal.sum())}
           for name,part in report.groupby("history_band",observed=True)}
    development=json.loads((p/"development.json").read_text())
    examples={}
    for scenario in ("legitimate_gradual","persistent_concerning","temporary","archived_recovery"):
        examples[scenario]={}
        for name,records in development["controlled"][scenario].items():
            tail=records[4:]
            examples[scenario][name]={
                "comparison_states":[r["state"] for r in tail],
                "updates":[r["update"] for r in tail],
                "reference_distressed_share":[r["evidence"]["q"][2] if r["evidence"] else None for r in tail],
            }
    guard=pd.read_csv(p/"fresh_guarded_secondary_trace.csv.gz").merge(refs,on="child_id")
    rolling=pd.read_csv(p/"fresh_P2_trace.csv.gz").merge(refs,on="child_id")
    phases={}
    for name,frame in (("P2",rolling),("P4",guard)):
        sustained=frame[frame.scenario.isin(["abrupt","gradual"])].copy()
        sustained["phase"]=np.select([sustained.day<=sustained.onset_day,
                                     sustained.day<sustained.onset_day+28],
                                    ["before","early_after"],default="later_after")
        phases[name]={phase:{"cutoffs":len(part),"coverage":float(part.covered.mean()),
                            "new_observation_admissions":int(part["update"].isin(
                                ["admit","readmit_after_recovery"]).sum()),
                            "held_or_archived":int(part["update"].isin(["freeze","hold","archive"]).sum())}
                      for phase,part in sustained.groupby("phase")}
    run.io.write_json(p/"diagnostics.json",{
        "lock_sha256":run.io.digest(p/"selection_lock.json"),
        "replayed_trace_matches":True,"duplicate_replay_invariant":True,
        "historical_count_subgroups":bands,"controlled_adaptation_and_recovery":examples,
        "sustained_phase_updates":phases,
        "current_source_sha256":{name:run.io.digest(run.HERE/name)
                                 for name in ("run.py","personal.py","diagnostics.py")},
    })


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
