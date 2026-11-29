"""Research-only semantic interpretation of an unchanged Function 01 report."""

from dataclasses import dataclass
import math
import re

from component4_profiling_xai.src import emotional_pattern as f1
from ui.parent_guidance_view import emotional_change_view, parent_guidance_view, parent_xai_view

EMOTIONS=tuple(f1.EMOTIONS)
LABELS=("calm","guarded","showing distress","unclear")
CLUSTERS={0:2,1:0,2:1,3:3}
NEUTRAL="Choose a quiet moment and listen at your child's pace."
QUESTION="How have things felt online lately?"


@dataclass(frozen=True)
class Rule:
    arm: str
    minimum: int=4
    share: float=.50


def legacy(report):
    guidance=parent_guidance_view(report)
    change=emotional_change_view(report,guidance)
    xai=parent_xai_view(report)
    return {"label":guidance["pattern"],"observation":xai["explanation"],
            "temporal":" ".join(filter(None,(change["change"],change["trend_summary"]))),
            "guidance":" ".join(filter(None,(guidance["timing"],guidance["recommendation"]))),
            "question":guidance["question"],"specific_guidance":bool(guidance["timing"]),
            "specific_pattern":bool(report["enough_data"]),"specific_explanation":bool(xai["observation"]),
            "model_feature":None,"facts":[],"temporal_fact":None,
            "direction_claim":report.get("trend") in {"improving","worsening"},
            "reason":"existing"}


def validate(snapshot, rule):
    report=snapshot["report"]
    if rule.arm=="E0":
        return legacy(report)
    observed=snapshot["counts"]
    n=sum(observed)
    x=(report.get("xai") or {}).get("pattern") or {}
    terms=x.get("feature_contributions",[])
    expected=list(f1.FEATURES)
    values=[r.get("contribution",float("nan")) for r in terms]
    ordered=[r.get("feature") for r in terms]==expected
    margin=x.get("distance_margin",float("nan"))
    finite=(ordered and math.isfinite(margin) and all(math.isfinite(v) for v in values))
    valid=finite and abs(sum(values)-margin)<=1e-12
    cluster=x.get("assigned_cluster")
    target=CLUSTERS.get(cluster)
    start,end=snapshot["scope"]
    facts=[(i,k,n,start,end) for i,k in enumerate(observed)] if n else []
    count_text=", ".join(f"{k} {label}" for k,label in zip(observed,LABELS))
    output={
        "label":"Recorded emotional observations" if n else "Not enough information yet",
        "observation":f"From {start} to {end}, recorded sessions included {count_text}." if n else
                      "There are too few recorded sessions for a specific interpretation.",
        "temporal":"There is not enough comparable recorded evidence to describe a change.",
        "guidance":NEUTRAL,"question":QUESTION,"specific_guidance":False,"specific_pattern":False,
        "specific_explanation":False,"model_feature":None,"facts":facts,"temporal_fact":None,
        "direction_claim":False,"reason":"observation_only",
    }
    if rule.arm=="E1":
        return output
    reason="supported"
    if n<3 or target is None:
        reason="insufficient_observations"
    elif not valid:
        reason="invalid_numerics"
    elif x.get("equal_distance"):
        reason="tied_match"
    elif snapshot["stale"]:
        reason="limited_recent_evidence"
    elif n<rule.minimum:
        reason="limited_sample"
    elif max(values[4:])>max(values[:4]) and (observed[target]==0 or values[target]<=0):
        reason="interaction_driven"
    elif observed[target]/n<rule.share or observed.count(max(observed))!=1 or observed[target]!=max(observed) or values[target]<=0:
        reason="mixed_or_opposing"
    output["reason"]=reason
    if reason=="supported":
        output.update(label=f"Model match supported by recorded {LABELS[target]} responses",
                      observation=output["observation"]+
                          f" {observed[target]} of {n} sessions were recorded as {LABELS[target]}, and this share supported the model match.",
                      specific_pattern=True,specific_explanation=True,model_feature=target)
    elif reason=="interaction_driven":
        feature="Conversation length" if values[5]>=values[4] else "A language flag"
        output["observation"]+=f" {feature} helped drive the model match. The emotion labels give limited support for a specific interpretation."
    if snapshot["stale"]:
        output["observation"]+=" This is an earlier qualifying period. There are too few observations to describe a more recent pattern."
    if rule.arm=="E2":
        old=legacy(report)
        for key in ("temporal","guidance","question","specific_guidance","direction_claim"):
            output[key]=old[key]
        return output
    previous=snapshot["earlier"]
    if previous and n>=rule.minimum and not snapshot["stale"]:
        before, ps,pe=previous
        total=sum(before)
        changes=[b/n-a/total for a,b in zip(before,observed)]
        largest=max(range(4),key=lambda index:abs(changes[index]))
        if abs(changes[largest])>=.20:
            output["temporal_fact"]=(largest,before[largest],total,observed[largest],n,ps,pe,start,end)
            output["temporal"]=(f"From {ps} to {pe}, {before[largest]} of {total} sessions were recorded as "
                f"{LABELS[largest]}. From {start} to {end}, it was {observed[largest]} of {n}.")
        else:
            output["temporal"]="The recorded label shares showed no clear difference between these periods."
    if output["specific_pattern"]:
        output["question"]="Would you like to talk about anything from those conversations?"
        output["specific_guidance"]=True
    return output


def text_stats(view):
    text=" ".join(view[k] for k in ("label","observation","temporal","guidance","question"))
    words=re.findall(r"[A-Za-z]+",text.lower())
    sentences=len(re.findall(r"[.!?](?: |$)",text))
    return {"words":len(words),"sentences":sentences,
            "jargon":sum(x in {"centroid","silhouette","scaler","coefficient","margin","kmeans"} for x in words),
            "clinical_terms":sum(x in {"diagnose","diagnosis","disorder","clinical","depression"} for x in words),
            "repeated_sentences":len([x for x in re.split(r"[.!?]",text) if x.strip()])-
                      len({x.strip().lower() for x in re.split(r"[.!?]",text) if x.strip()})}
