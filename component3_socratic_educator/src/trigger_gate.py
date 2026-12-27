"""
Component 3's trigger gate (ticket 28, ADR 0009): every trigger from Component 1 (screen) or Component 2 (speech)
comes here first, and the gate decides whether it starts a conversation now, waits, or merges into another one.

- A screen detection starts a conversation at once.
- A speech detection starts one on the third within config.SPEECH_COUNT_WINDOW_MINUTES; self-harm and grooming
  language start one at once. The count restarts when a conversation starts.
- Detections within config.MERGE_WINDOW_SECONDS of a session's start are one conversation: one arriving after the
  start merges into the session, a waiting one from before it joins it. Confidences combine as independent
  evidence, 1 - (1 - c1)(1 - c2), and the session takes the more severe category (config.CATEGORY_SEVERITY).

The controller is unchanged: the gate hands it one TriggerPayload per session (GateDecision.trigger). A detection
that merges while the session runs updates that same object, so EVALUATE, which reads the confidence once the
child has answered, sees the combined value (owner, 24 Dec 2026). The gate counts from the session history
(src/session_history.py), so the count survives a restart; a running session lives only in this gate's memory, so
a merge from another process is recorded but cannot raise it. Times are when the gate received each detection
(its clock), not the detectors' own timestamps. `escalation_rise` measures, from the history, how much combining
raised risk and escalations, for the report (ADR 0009).
"""
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable

from db.base import utcnow
from db.comp3 import TriggerAction

from . import config, session_history
from .fsm_controller import risk_level_for
from .schemas import EvaluateOutput, RiskCategory, RiskLevel, TriggerPayload

SCREEN = "component1_screen_monitoring"


@dataclass(frozen=True)
class Detection:
    """One detection's labels, enough to rebuild a valid trigger of its own contract."""
    source_component: str
    content_type: str
    risk_category: RiskCategory
    confidence_score: float
    context_metadata: dict = field(default_factory=dict, compare=False)

    @staticmethod
    def of(trigger: TriggerPayload) -> "Detection":
        return Detection(trigger.source_component, trigger.content_type, trigger.risk_category,
                         trigger.confidence_score, dict(trigger.context_metadata))

    @staticmethod
    def from_history(row: dict) -> "Detection":
        # The history keeps labels only, so no context_metadata (optional in both contracts).
        return Detection(row["source_component"], row["content_type"], RiskCategory(row["risk_category"]),
                         row["confidence_score"])


def severity_rank(category: RiskCategory) -> int:
    """0 is the most severe."""
    return config.CATEGORY_SEVERITY.index(category.value)


def combine(detections: list[Detection], session_id: str, timestamp: str) -> TriggerPayload:
    """One trigger for a session's detections. It names its source by the most severe detection (the first of
    equals): that detection's source, content type, category and context, so it validates against that
    detection's own contract. The confidence is 1 - the product of (1 - c)."""
    base = min(detections, key=lambda d: severity_rank(d.risk_category))
    doubt = 1.0
    for d in detections:
        doubt *= 1 - d.confidence_score
    return TriggerPayload(session_id=session_id, source_component=base.source_component,
                          content_type=base.content_type, risk_category=base.risk_category,
                          confidence_score=round(1 - doubt, 6), timestamp=timestamp,
                          context_metadata=dict(base.context_metadata))


@dataclass
class GateDecision:
    action: TriggerAction             # "started", "waited" or "merged"
    session_id: str | None            # the session it started or joined; None when it waited
    trigger: TriggerPayload | None    # for "started": the one trigger to hand the controller


def _source_name(source_component: str) -> str:
    return "screen" if source_component == SCREEN else "speech"


def combined_summary(detections: list[Detection], confidence: float) -> str:
    """What a combined session's dialogue_summary adds: its detections' labels (never their content)."""
    labels = ", ".join(f"{_source_name(d.source_component)} {d.risk_category.value} {d.confidence_score:.2f}"
                       for d in detections)
    return f"; combined {len(detections)} detections: {labels} -> confidence {confidence:.2f}"


def screen_detectors_summary(detections: list[Detection]) -> str:
    """What a session's dialogue_summary adds for its screen detections (ticket 33): Component 1's detectors by
    name (its context_metadata.category: violence, adult_content, weapon), once each, in arrival order. Component 1
    sends a gun as risk_category violence, so without this the parent cannot tell a gun from a fight. A detector's
    name, never the content."""
    names = [d.context_metadata.get("category") for d in detections if d.source_component == SCREEN]
    names = list(dict.fromkeys(n for n in names if n))
    return f"; screen: {', '.join(names)}" if names else ""


@dataclass
class _OpenSession:
    child_id: str
    trigger: TriggerPayload           # the object handed to the controller; merges update it in place
    detections: list[Detection]       # the starting detection first


class TriggerGate:
    def __init__(self, clock: Callable[[], datetime] = utcnow):
        self.clock = clock
        self._open: dict[str, _OpenSession] = {}

    def receive(self, trigger: TriggerPayload, child_id: str) -> GateDecision:
        """Decide what this detection does, and record it in the session history. A trigger that breaks its
        inbound contract raises here and is not recorded."""
        trigger.validate()
        now = self.clock()
        recent = session_history.triggers_since(child_id, now - timedelta(minutes=config.SPEECH_COUNT_WINDOW_MINUTES))
        merge_from = now - timedelta(seconds=config.MERGE_WINDOW_SECONDS)
        in_merge_window = [r for r in recent if datetime.fromisoformat(r["received_at"]) >= merge_from]

        started = [r for r in in_merge_window if r["action"] == "started"]
        if started:
            session_id = started[-1]["session_id"]
            session_history.record_trigger(trigger, child_id, "merged", session_id, now)
            self._merge(session_id, Detection.of(trigger))
            return GateDecision("merged", session_id, None)

        if not self._starts_now(trigger, recent):
            session_history.record_trigger(trigger, child_id, "waited", None, now)
            return GateDecision("waited", None, None)

        joiners = [r for r in in_merge_window if r["action"] == "waited"]
        session_history.record_trigger(trigger, child_id, "started", trigger.session_id, now,
                                       joining=[r["id"] for r in joiners])
        detections = [Detection.from_history(r) for r in joiners] + [Detection.of(trigger)]
        # The starting detection is the first of equals, so a tie keeps its source.
        detections = detections[-1:] + detections[:-1]
        combined = combine(detections, trigger.session_id, trigger.timestamp)
        self._open[trigger.session_id] = _OpenSession(child_id, combined, detections)
        return GateDecision("started", trigger.session_id, combined)

    def finish(self, session_id: str, evaluate_output: EvaluateOutput) -> None:
        """The session this gate started is over: a combined session's record names the detections it combined,
        and any session's names Component 1's detectors (ticket 33), in dialogue_summary (the Component 4 contract
        is unchanged); the record goes to the session history. A detection arriving later in the merge window is
        recorded as merged but changes nothing."""
        session = self._open[session_id]        # a KeyError: this gate did not start the session
        if len(session.detections) > 1:
            evaluate_output.dialogue_summary += combined_summary(session.detections,
                                                                 session.trigger.confidence_score)
        evaluate_output.dialogue_summary += screen_detectors_summary(session.detections)
        evaluate_output.validate()
        session_history.record_finished(evaluate_output, session.child_id, received_at=self.clock())
        del self._open[session_id]

    def _merge(self, session_id: str, detection: Detection) -> None:
        session = self._open.get(session_id)
        if session is None:      # finished, or started by another process: recorded only
            return
        combined = combine([*session.detections, detection], session_id, session.trigger.timestamp)
        combined.validate()                      # the running session's trigger stays a valid one
        session.detections.append(detection)
        live = session.trigger
        live.source_component, live.content_type = combined.source_component, combined.content_type
        live.risk_category, live.context_metadata = combined.risk_category, combined.context_metadata
        live.confidence_score = combined.confidence_score

    @staticmethod
    def _starts_now(trigger: TriggerPayload, recent: list[dict]) -> bool:
        if trigger.source_component == SCREEN or trigger.risk_category.value in config.IMMEDIATE_SPEECH_CATEGORIES:
            return True
        # The count restarts when a conversation starts: only waits after the latest start count.
        waiting = 0
        for row in recent:
            waiting = 0 if row["action"] == "started" else waiting + (row["action"] == "waited")
        return waiting + 1 >= config.SPEECH_DETECTIONS_TO_START


def escalation_rise(child_id: str | None = None) -> dict:
    """For the report (ADR 0009): how much combining detections raised risk and escalations, from the session
    history, over the finished sessions of one child or of every child. A session's detections are those the
    gate received before it stored the session's record; one merging later changed nothing and is left out.
    - combined: sessions with two or more detections;
    - risk_level_raised: combined sessions whose risk level is above their strongest single detection's;
    - escalated_at_high_only_by_combining: combined sessions escalated at a risk level that escalates
      (config.ESCALATION_RISK_LEVELS) that no single detection reached, whose emotional state does not escalate
      by itself (config.ESCALATION_EMOTIONAL_STATES). Disengagement at moderate risk also escalates (ADR 0008)
      and is not visible in the history, so this is an upper bound."""
    sessions = session_history.finished_sessions(child_id)
    stored_at = {s["session_id"]: datetime.fromisoformat(s["received_at"]) for s in sessions}
    confidences: dict[str, list[float]] = {}
    for row in session_history.triggers_in_sessions(child_id):
        sid = row["session_id"]
        if sid in stored_at and datetime.fromisoformat(row["received_at"]) <= stored_at[sid]:
            confidences.setdefault(sid, []).append(row["confidence_score"])
    order = list(RiskLevel)
    counts = {"finished_sessions": len(sessions), "escalated": 0, "combined": 0, "risk_level_raised": 0,
              "escalated_at_high_only_by_combining": 0}
    for s in sessions:
        counts["escalated"] += s["escalation_flag"]
        detected = confidences.get(s["session_id"], [])
        if len(detected) < 2:
            continue
        counts["combined"] += 1
        alone = risk_level_for(max(detected))
        counts["risk_level_raised"] += order.index(RiskLevel(s["risk_level"])) > order.index(alone)
        counts["escalated_at_high_only_by_combining"] += (
            s["escalation_flag"] and s["risk_level"] in config.ESCALATION_RISK_LEVELS
            and alone.value not in config.ESCALATION_RISK_LEVELS
            and s["emotional_state"] not in config.ESCALATION_EMOTIONAL_STATES)
    return counts
