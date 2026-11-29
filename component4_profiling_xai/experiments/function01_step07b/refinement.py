"""Research-only separation of factual attribution and emotional interpretation."""

import math

from component4_profiling_xai.src import emotional_pattern as f1

TARGETS=(2,0,1,3)
DISPLAY=("calm","guarded","showing distress","unclear")
ORDINARY_TOLERANCE=1e-12


def refine(snap, arm, original):
    """Refine a copy of the frozen E3 view while leaving its guidance gates intact."""
    view=dict(original)
    view["interaction_feature"]=None
    view["attribution_kind"]="emotion" if view["specific_explanation"] else None
    if arm not in {"E3-S","E3-M","E3-R"}:
        return view
    report=snap["report"]
    counts=snap["counts"]
    n=sum(counts)
    explanation=(report.get("xai") or {}).get("pattern") or {}
    contributions=explanation.get("feature_contributions",[])
    terms=[row.get("contribution",float("nan")) for row in contributions]
    margin=explanation.get("distance_margin",float("nan"))
    cluster=explanation.get("assigned_cluster")
    if (n<3 or not report["enough_data"] or snap["stale"] or view["specific_explanation"]
            or cluster not in range(4) or explanation.get("equal_distance")
            or [row.get("feature") for row in contributions]!=list(f1.FEATURES)
            or not math.isfinite(margin) or not all(math.isfinite(v) for v in terms)
            or abs(sum(terms)-margin)>ORDINARY_TOLERANCE):
        return view
    target=TARGETS[cluster]
    strongest=max(range(len(terms)),key=terms.__getitem__)
    narrow=(counts[target]>=2 and counts[target]==max(counts)
            and counts.count(counts[target])==1 and terms[target]>ORDINARY_TOLERANCE)
    sparse=(arm in {"E3-S","E3-R"} and n==3 and narrow
            and counts[target]==3 and strongest==target)
    semantic=(arm in {"E3-M","E3-R"} and n>=4 and narrow)
    if sparse or semantic:
        sentence=(f"Of {n} recorded sessions, {counts[target]} were recorded as {DISPLAY[target]}. "
                  "That recorded share contributed to this model match.")
        if sparse:
            sentence+=" This comparison draws on three sessions."
        view["observation"]+=" "+sentence
        view.update(specific_explanation=True,model_feature=target,attribution_kind="emotion",
                    reason="sparse_specific_attribution" if sparse else "narrow_specific_attribution")
    elif arm in {"E3-M","E3-R"} and n>=4 and strongest>=4 and terms[strongest]>ORDINARY_TOLERANCE:
        if strongest==5:
            fact=f"Conversations averaged {contributions[5]['observed_value']:.1f} turns"
        else:
            observed=round(contributions[4]["observed_value"]*n)
            fact=f"{observed} of {n} sessions included the recorded language flag"
        view["observation"]=original["observation"].split(" Conversation length helped drive")[0].split(
            " A language flag helped drive")[0]+(
            f" {fact}. This observation supported the model match. "
            "The recorded emotion labels provide limited evidence for a specific emotional interpretation.")
        view.update(interaction_feature=strongest,attribution_kind="interaction",
                    reason="interaction_specific_attribution")
    return view
