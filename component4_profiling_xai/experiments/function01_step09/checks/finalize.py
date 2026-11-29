"""Summarize locked diagnostic outputs and verify the final protected state."""
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from component4_profiling_xai.experiments.function01_step09 import evaluate as e
from ui import emotional_evidence


def step07b_controls():
    definitions = {
        "three_unanimous": (["calm"] * 3, 2, [0, 1, 2]),
        "three_mixed": (["calm", "distressed", "unclear"], 2, [0, 1, 2]),
        "three_long_turns": (["calm"] * 3, 5, [0, 1, 2]),
        "three_opposing": (["calm", "calm", "defensive"], 4, [0, 1, 2]),
        "four_long_turns": (["calm"] * 4, 5, [0, 1, 2, 3]),
        "history_vs_sparse": (["calm"] * 5 + ["distressed"], 2, [0, 1, 2, 3, 4, 18]),
        "empty": ([], 2, []),
    }
    artifacts = e.f1.load_artifacts()
    saved = json.loads((e.prior.OUT / "controlled.json").read_text())["added_controls"]
    outcomes = {}
    for name, (labels, turns, days) in definitions.items():
        n = len(labels)
        rows = pd.DataFrame({"child_id": pd.Series(["fixture"] * n, dtype=str),
             "session_id": pd.Series([str(i) for i in range(n)], dtype=str),
             "timestamp": pd.to_datetime([e.data.START + pd.Timedelta(days=d) for d in days], utc=True),
             "emotional_state": pd.Series(labels, dtype=str), "self_regulation_shown": pd.Series([False] * n, dtype=bool),
             "dialogue_turns": pd.Series([turns] * n, dtype=int)})
        report, view, _, _ = emotional_evidence.parent_report(rows, "fixture")
        snap = e.independent_snapshot(report, e.f1.clean_sessions(rows), e.data.START + pd.Timedelta(days=max(days, default=0) + 1))
        oracle = e.old.reference_judgment(snap, artifacts)
        outcomes[name] = {
            "matches_locked_view": json.loads(json.dumps(view)) == saved[name]["E3-M"]["view"],
            "correct_rubric": not (e.old.audit(snap, view, oracle)["unsupported"]
                                     or e.prior.extended_audit(snap, view, oracle, artifacts)["wrong_interaction"]),
        }
    return outcomes


def main():
    e.load_lock()
    initial=e.audit.verify()
    out=e.OUT
    observations,_=e.temporal.read_partition(out,"fresh")
    ordinary=e.f1.clean_sessions(e.data.model_input(observations))
    windows={k:v for k,v in e.base.window_groups(ordinary,14).items() if len(v)>=3}
    artifacts=e.f1.load_artifacts()
    scores=e.base.score(windows,artifacts)
    residuals=scores.residual
    explanation={"ordinary_windows":len(residuals),"pass":int((residuals<=1e-12).sum()),
        "fail":int((residuals>1e-12).sum()),"median":float(residuals.median()),
        "p95":float(residuals.quantile(.95)),"maximum":float(residuals.max())}
    deployed=pd.read_csv(out/"M3_audit.csv.gz")
    comparison=pd.read_csv(out/"M2_audit.csv.gz")
    held=deployed[deployed.supported_available & ~deployed.supported_explanation]
    counts=held.groupby("reason").size().to_dict()
    rng=np.random.default_rng(e.CFG["bootstrap_seed"])
    summaries={}
    deployed=deployed.assign(count_band=pd.cut(deployed.n,[-1,2,3,4,7,np.inf],
        labels=["0-2","3","4","5-7","8+"]))
    for key in e.CFG["subgroups"]:
        summaries[key]={}
        for name,group in deployed.groupby(key,observed=True,dropna=False):
            data=group.groupby("child_id")[["supported_explanation","supported_available"]].sum().to_numpy()
            values=data[rng.integers(len(data),size=(5000,len(data)))].sum(axis=1)
            eligible=values[:,1]>0
            ci=np.quantile(values[eligible,0]/values[eligible,1],[.025,.975]).tolist() if eligible.any() else None
            summaries[key][str(name)]={"retention_ci95":ci}
    e.audit.save("supplement",{"window_reconstruction":explanation,"withheld_reasons":counts,
        "subgroup_intervals":summaries,"snapshot_explanation_n":int(deployed.cluster.notna().sum()),
        "M3_temporal_direction_claims":int(deployed.unsupported_temporal.sum()),
        "M2_specific_explanations":int(comparison.explanation.sum())})
    timings=json.loads((out/"runtime.json").read_text())
    runtime_gate=all(timings[key]["summary"]["M3"]["p95"]<=e.CFG["representative_p95_ms"]
                     for key in e.runtime.REPRESENTATIVE)
    controls=json.loads((out/"controls.json").read_text())
    original_controls=step07b_controls()
    controls["failures"] += [key for key, values in original_controls.items() if not all(values.values())]
    e.audit.save("historical_control_replay", original_controls)
    e.audit.save("final_manifest",{"head":initial["head"],"branch":initial["branch"],"protected_count":len(initial["protected"]),
         "protected_changes":[],"critical_failures":controls["failures"],"runtime_gate":runtime_gate,
         "lock_sha256":e.audit.digest(e.HERE/"selection_lock.json"),
         "generated_sha256":{f.name:e.audit.digest(f) for f in sorted(out.iterdir())
             if f.is_file() and f.name!="final_manifest.json"},
         "status":e.audit.git("status","--short","--branch","--untracked-files=all").decode().splitlines()})


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
