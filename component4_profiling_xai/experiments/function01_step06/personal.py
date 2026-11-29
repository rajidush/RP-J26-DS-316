"""Past-only comparison of recorded label distributions, isolated from production."""

from dataclasses import dataclass

import numpy as np

from component4_profiling_xai.src.emotional_pattern import EMOTIONS


@dataclass(frozen=True)
class Policy:
    kind: str
    length: int
    weighting: str = "sessions"
    history_windows: int = 3
    history_sessions: int = 12
    threshold: float = .35


def reference(rows, weighting):
    if np.any(rows < 0) or not np.isfinite(rows).all() or np.any(rows.sum(axis=1) == 0):
        raise ValueError("Reference windows must contain finite nonnegative counts")
    shares = rows / rows.sum(axis=1, keepdims=True)
    if weighting == "sessions":
        q = rows.sum(axis=0)
    elif weighting == "equal":
        q = shares.mean(axis=0)
    else:
        q = np.median(shares, axis=0)
        # A coordinate-wise median can be all zero for mutually disjoint label support.
        if q.sum() == 0:
            q = shares.mean(axis=0)
    return q / q.sum()


def comparison(current, earlier):
    p = current / current.sum()
    delta = p-earlier
    return p, delta, float(abs(delta).sum()/2)


def assess(table, policy, cfg):
    """Reconstruct a child's reference from only the eligible prefix available at one cutoff."""
    minimum = cfg["minimum_sessions"]
    history = []
    frozen = None
    started = None
    recovery = 0
    pending = False
    output = {"state":"no_history","evidence":None,"update":"none","freeze_age":0}
    for i, current in enumerate(table):
        output = {"state":"current_insufficient","evidence":None,"update":"none",
                  "freeze_age":0 if started is None else i-started+1}
        if current.sum() < minimum:
            recovery = 0
            continue
        past = history[-policy.length:]
        if not past:
            output["state"]="no_history"
        elif len(past)<policy.history_windows or table[past].sum()<policy.history_sessions:
            output["state"]="insufficient_history"
        elif frozen is None and i-past[-1]>cfg["maximum_history_gap"]:
            output["state"]="stale_history"
        else:
            use = frozen if frozen is not None else past
            q = reference(table[use],policy.weighting)
            p, delta, tv = comparison(current,q)
            state = "difference" if tv>=policy.threshold else "no_clear_difference"
            action = "admit"
            age = 0 if started is None else i-started+1
            if policy.kind == "P4":
                if frozen is None and tv>=cfg["guard_threshold"]:
                    frozen,started = list(use),i
                    age,recovery = 1,0
                    action = "freeze"
                elif frozen is not None:
                    action = "hold"
                    recovery = recovery+1 if tv<=cfg["recovery_threshold"] else 0
                    if recovery>=cfg["recovery_windows"]:
                        frozen,started = None,None
                        action,state = "readmit_after_recovery","recovered"
                        recovery=0
                    elif age>cfg["maximum_freeze_windows"]:
                        # Keep the archived comparison anchor for a return check only.
                        # No emotional report or admission of persistently shifted evidence.
                        output={"state":"expired_reference","evidence":None,
                                "update":"archive","freeze_age":age}
                        continue
                elif tv>=cfg["recovery_threshold"]:
                    action="hold"
            else:
                recovery = recovery+1 if pending and tv<=cfg["recovery_threshold"] else 0
                if recovery>=cfg["recovery_windows"]:
                    state="recovered"
                    pending=False
                    recovery=0
                elif state=="difference":
                    pending=True
            if action in {"admit","readmit_after_recovery"}:
                history.append(i)
                history=history[-policy.length:]
            output={"state":state,"update":action,"freeze_age":age,"evidence":{
                "current_window":i,"reference_windows":list(use),"current_n":int(current.sum()),
                "historical_n":int(table[use].sum()),"current_counts":current.tolist(),
                "reference_counts":table[use].tolist(),"p":p.tolist(),"q":q.tolist(),
                "delta":delta.tolist(),"tv":tv}}
            continue
        # Initial/stale reference rebuilding admits valid observations for subsequent windows.
        history.append(i)
        history=history[-policy.length:]
        output["update"]="collect_history"
    return output


def wording(result):
    evidence=result["evidence"]
    if evidence is None:
        return "There are not enough recent and earlier recorded observations for a personal comparison."
    label=int(np.argmax(np.abs(evidence["delta"])))
    if result["state"]=="no_clear_difference":
        return "Recent recorded emotion labels were broadly similar to the available earlier observations."
    if result["state"]=="recovered":
        return "Recent recorded labels returned closer to the earlier comparison period."
    p,q=evidence["p"][label],evidence["q"][label]
    direction="higher" if p>q else "lower"
    return (f"The share recorded as {EMOTIONS[label]} was {direction} in recent conversations "
            f"({p:.0%}) than in the earlier comparison ({q:.0%}).")
