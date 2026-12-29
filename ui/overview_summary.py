"""Parent-facing summaries of the existing fictional assessment reports."""

from dataclasses import dataclass

from ui import child_selection, emotional_evidence


@dataclass(frozen=True)
class Summary:
    message: str
    period: str = ""
    change: str = ""
    related: str = ""


def emotional_summary(sessions, child):
    _, view, period, _ = emotional_evidence.parent_report(sessions, child)
    return Summary(
        view["label"],
        emotional_evidence.assessment_period(period),
        view["temporal"],
        view["guidance"],
    )


def behavioral_summary(source, child):
    safety = child_selection.safety_demo_summary(source, child)
    latest = safety.latest_unusual
    message = safety.behavioral_message
    if latest is not None:
        message = ("The latest recorded day was flagged for unusual activity." if latest else
                   "The latest recorded day was not flagged for unusual activity.")
    return Summary(
        message,
        f"Assessment date: {safety.end}" if safety.end else "",
        related=" ".join(filter(None, (safety.urgent_message, safety.period, safety.coverage))),
    )
