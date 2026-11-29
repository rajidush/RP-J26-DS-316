"""Reproduce archived summaries from the preserved traces without replacing evidence."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json

import pandas as pd

from component4_profiling_xai.experiments.function01_step09 import audit, evaluate as e


def scan():
    initial=json.loads((audit.OUT/"initial_integrity.json").read_text())
    wanted={issue["expected"] for row in initial["manifests"].values() for issue in row["mismatches"]}
    lines=audit.git("fsck","--full","--no-reflogs","--unreachable").decode().splitlines()
    blobs=[line.split()[2] for line in lines if line.startswith("unreachable blob ")]
    def fingerprints(oid):
        raw=audit.git("cat-file","blob",oid)
        lf=raw.replace(b"\r\n",b"\n")
        candidates={"raw":raw,"lf":lf,"crlf":lf.replace(b"\n",b"\r\n")}
        return {digest:{"blob":oid,"line_ending":label} for label,value in candidates.items()
                if (digest:=sha256(value).hexdigest()) in wanted}
    with ThreadPoolExecutor(max_workers=4) as pool:
        matches={k:v for result in pool.map(fingerprints,blobs) for k,v in result.items()}
    return {"scanned":len(blobs),"fsck_exit":0,"matches":matches}


def reproduce():
    step=e.HERE.parent/"function01_step02"/"generated"
    evidence=json.loads((step/"results.json").read_text())
    trace=pd.read_csv(step/"perturbations.csv.gz")
    computed={}
    for label,part in trace.groupby("kind"):
        retained=part.loc[part.eligible,"flip"].astype(float)
        computed[label]={"eligible":len(retained),"flip":float(retained.mean()),
                         "reported":evidence["perturbations"][label]["flip"]}
    assert all(abs(v["flip"]-v["reported"])<=1e-15 for v in computed.values())
    records = {"step02":computed,"refresh":evidence["perturbation_summary_refresh"]}
    for step, arms in (("04", ("T0", "T1", "challenger")),
                       ("06", ("P0", "previous", "P1", "P2", "P3", "selected", "guarded_secondary"))):
        folder=e.HERE.parent / f"function01_step{step}"
        data=folder / "generated"
        reference=pd.read_csv(data/"fresh_reference.csv")
        config=json.loads((folder/"protocol.json").read_text())
        result=json.loads((data/"results.json").read_text())
        records["step"+step]={}
        for arm in arms:
            trace=pd.read_csv(data/f"fresh_{arm}_trace.csv.gz")
            episodes=e.temporal.cases(trace,reference,config)
            metrics=e.temporal.metrics(trace,episodes,config)
            archived=result["methods"][arm].get("all",result["methods"][arm])
            fields=("timely_recall","episode_precision","episode_f1","temporary_rate","coverage")
            subset={k:metrics[k] for k in fields}
            assert all(abs(subset[k]-archived[k])<=1e-15 for k in fields)
            records["step"+step][arm]=subset
    return records


if __name__=="__main__":
    import sys
    if sys.argv[1]=="objects":
        if (audit.OUT/"historical_objects.json").exists():
            raise FileExistsError("Preserve the recorded pre-lock object search.")
        audit.save("historical_objects",scan())
    else:
        audit.save("historical_reproduction",reproduce())
