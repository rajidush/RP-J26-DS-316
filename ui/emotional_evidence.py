"""Shared Function 01 parent reporting, preserving the original model report."""

from collections import Counter
import math

import pandas as pd

from component4_profiling_xai.src import emotional_pattern as f1
from ui import emotional_guidance, services

EMOTIONS = ("calm", "defensive", "distressed", "unclear")
LABELS = ("calm", "guarded", "showing distress", "unclear")
DISPLAY = LABELS
TARGETS = (2, 0, 1, 3)
CLUSTERS = dict(enumerate(TARGETS))
ORDINARY_TOLERANCE = 1e-12
NEUTRAL = "Choose a quiet moment and listen at your child's pace."
QUESTION = "How have things felt online lately?"
RESPONSE_PHRASES = ("calm responses", "guarded responses", "responses showing distress", "unclear responses")
# Parent wording for the fixed change messages. Changes with recorded facts keep their own text.
TEMPORAL_WORDING = {
    "There is not enough comparable recorded evidence to describe a change.":
        "There are not enough comparable recorded sessions to tell whether anything has changed.",
    "The recorded label shares showed no clear difference between these periods.":
        "The mix of recorded responses showed no clear difference between the earlier and later periods.",
}


def _original_validation(snapshot):
    report=snapshot["report"]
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
    reason="supported"
    if n<3 or target is None:
        reason="insufficient_observations"
    elif not valid:
        reason="invalid_numerics"
    elif x.get("equal_distance"):
        reason="tied_match"
    elif snapshot["stale"]:
        reason="limited_recent_evidence"
    elif n<4:
        reason="limited_sample"
    elif max(values[4:])>max(values[:4]) and (observed[target]==0 or values[target]<=0):
        reason="interaction_driven"
    elif observed[target]/n<.50 or observed.count(max(observed))!=1 or observed[target]!=max(observed) or values[target]<=0:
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
    previous=snapshot["earlier"]
    if previous and n>=4 and not snapshot["stale"]:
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


def _refine(snap, original):
    """Refine a copy of the frozen E3 view while leaving its guidance gates intact."""
    view=dict(original)
    view["interaction_feature"]=None
    view["attribution_kind"]="emotion" if view["specific_explanation"] else None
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
    if n>=4 and narrow:
        sentence=(f"Of {n} recorded sessions, {counts[target]} were recorded as {DISPLAY[target]}. "
                  "That recorded share contributed to this model match.")
        view["observation"]+=" "+sentence
        view.update(specific_explanation=True,model_feature=target,attribution_kind="emotion",
                    reason="narrow_specific_attribution")
    elif n>=4 and strongest>=4 and terms[strongest]>ORDINARY_TOLERANCE:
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


def _parent_observation(snapshot, view):
    """Word the validated result for parents. The gates have already set ``reason``."""
    counts = snapshot["counts"]
    n = sum(counts)
    if not n:
        return "There are no recorded sessions yet, so there is not enough information to describe a pattern."
    start, end = snapshot["scope"]
    recorded = ", ".join(f"{count} {label}" for count, label in zip(counts, LABELS))
    text = f"From {start} to {end}, {n} {'session was' if n == 1 else 'sessions were'} recorded: {recorded}."
    reason, target = view["reason"], view["model_feature"]
    if reason == "supported":
        text += (f" {counts[target]} of {n} sessions were recorded as {LABELS[target]}. "
                 "This explanation is shown because that share supported the AI’s pattern match.")
    elif reason == "narrow_specific_attribution":
        text += (f" {counts[target]} of {n} sessions were recorded as {LABELS[target]}. "
                 "This was the most common recorded response, and it contributed to the AI’s pattern match.")
    elif reason == "interaction_specific_attribution":
        feature = view["interaction_feature"]
        value = snapshot["report"]["xai"]["pattern"]["feature_contributions"][feature]["observed_value"]
        fact = (f"Conversations averaged {value:.1f} turns" if feature == 5 else
                f"{round(value * n)} of {n} sessions included words that can suggest thinking about what to do differently")
        text += (f" {fact}. This explanation is shown because that detail supported the AI’s pattern match. "
                 "The recorded responses give only limited evidence for a specific emotional interpretation.")
    elif reason == "interaction_driven":
        text += (" Conversation details other than the recorded responses helped drive the AI’s pattern match. "
                 "The recorded responses give only limited evidence for a specific emotional interpretation.")
    elif reason == "insufficient_observations":
        text += (" This is too few sessions to describe a pattern, so only the recorded counts are shown." if n < 3 else
                 " An explanation of the AI’s pattern match is not available, so only the recorded counts are shown.")
    elif reason != "limited_recent_evidence":
        # The page adds the specific limitation for these reasons after this text.
        text += " Only the recorded counts are shown, without a specific explanation."
    # For ``limited_recent_evidence`` the page itself explains the earlier period.
    if snapshot["stale"] and reason != "limited_recent_evidence":
        text += " These sessions are from an earlier period. There are too few recent sessions to describe a newer pattern."
    return text


def validated_view(snapshot):
    """Return the locked semantic-only refinement on a scoped record snapshot.

    The evidence gates above are unchanged. Their result is then worded for parents,
    and the guidance text is chosen from predefined templates by ``emotional_guidance.select``.
    """
    view = _refine(snapshot, _original_validation(snapshot))
    view["observation"] = _parent_observation(snapshot, view)
    view["temporal"] = TEMPORAL_WORDING.get(view["temporal"], view["temporal"])
    if view["specific_pattern"]:
        # Read the headline as a phrase: "...recorded responses showing distress".
        view["label"] = f"Model match supported by recorded {RESPONSE_PHRASES[view['model_feature']]}"
    advice, question, tier = emotional_guidance.select(view, snapshot["report"])
    view.update(guidance=advice, question=question, guidance_tier=tier,
                specific_guidance=tier != emotional_guidance.NEUTRAL)
    return view


def assessment_period(scope):
    """Describe the assessed dates in the same words on every page."""
    start, end = scope
    if not start:
        return ""
    if not end:
        return f"Assessment period started: {start}"
    return f"Assessment date: {start}" if start == end else f"Assessment period: {start} to {end}"


def _counts(rows):
    counted = Counter(rows["emotional_state"])
    return [counted[label] for label in EMOTIONS]


def parent_report(sessions, child, *, cutoff=None):
    """Build both dashboard views from the same existing assessment and recorded facts."""
    report = services.emotional_pattern_report(sessions, child)
    rows = sessions.loc[sessions["child_id"].astype(str).eq(child)]
    rows = services._f1_module().clean_sessions(
        rows[[c for c in services.F1_COLUMNS if c in rows.columns]]
    )
    explanation = (report.get("xai") or {}).get("pattern") or {}
    period = explanation.get("analysis_period") or {}
    window_start = report.get("current_since")
    if window_start:
        start = pd.Timestamp(window_start, tz="UTC")
        end = start + pd.Timedelta(days=14)
        selected = services._window_sessions(rows, window_start, 14)
        stale = bool(rows.timestamp.ge(end).any() or
                     (cutoff is not None and cutoff >= end + pd.Timedelta(days=14)))
        scope = start.date().isoformat(), (end - pd.Timedelta(days=1)).date().isoformat()
    elif len(rows):
        selected, stale = rows, False
        scope = rows.timestamp.min().date().isoformat(), rows.timestamp.max().date().isoformat()
    else:
        selected, stale, scope = rows, False, ("", "")
    scope = (period["start"], period["end"]) if period else scope
    history = []
    for window in report.get("timeline", []):
        stamp = window["date"]
        counts = _counts(services._window_sessions(rows, stamp, 14))
        history.append({"date": stamp, "counts": counts})
    earlier = None
    if len(history) >= 2:
        first = history[0]
        end = (pd.Timestamp(first["date"]) + pd.Timedelta(days=13)).date().isoformat()
        earlier = first["counts"], first["date"], end
    view = validated_view({"report": report, "counts": _counts(selected), "scope": scope,
                           "stale": stale, "earlier": earlier})
    return report, view, scope, history
