"""A linked device's escalated Component 3 sessions, in parent words (ticket 36).

Pure: session records in (db.comp3.get_sessions_for_child()), display text out. Nothing here reads the database
or draws a page.

Component 3 says why a session escalated only in `dialogue_summary`, free text built in this order (ADR 0005):
`{N} turns; risk_category={category}[; no reply]` (fsm_controller._evaluate), `; escalated: {reason}` (the CONTRACT
state), then `; combined {k} detections: ... -> confidence {c}` and `; screen: {names}` (trigger_gate.finish). The
parts this module knows become parent words; any other part is shown as stored. A format check in
integration/integration_tests/test_session_alerts_format.py runs real Component 3 summaries through it, so a change
to that format fails a test instead of reaching a parent as machine text.

Every text this module writes follows Component 4's wording rule (tests/test_parent_guidance_templates.py,
BANNED). A part shown as stored is Component 3's text, unchanged (owner's decision 4), so it may not: until the
format check is fixed, a new part can reach the parent with words such as "risk".
"""
import re
from dataclasses import dataclass
from datetime import date, datetime


@dataclass(frozen=True)
class Helpline:
    number: str
    name: str
    checked: date       # when the number, its cost and its hours were last checked


# Ticket 31's helplines (sources there), the two agreed for the parent's flag: the counsellor's calibration call on
# 18 Dec 2026 and the owner's decisions on 21 Dec. First checked 16 Dec (1926) and 21 Dec (1333); checked again on
# 29 Dec 2026, before ticket 36's PR:
# - 1926: nimh.health.gov.lk lists "National Mental Health Helpline: 1926" but gives no cost or hours; the
#   helpline-verified findahelpline.com listing says free, 24/7.
# - 1333: 1333.lk says "24/7 confidential crisis support, free from any phone across Sri Lanka".
# Check both again before a release. When ticket 31 puts them in Component 3's config.py, a test checks both agree.
HELPLINES = (
    Helpline("1926", "National Mental Health Helpline", date(2026, 12, 29)),
    Helpline("1333", "CCCLine crisis support line", date(2026, 12, 29)),
)
HELPLINE_LINE = ("**Talk to someone:** You can call "
                 + " or ".join(f"{line.number} ({line.name})" for line in HELPLINES)
                 + ". Both are free and open 24 hours.")

URGENT_REASONS = {
    "self_harm": "Words about hurting themselves",
    "harm_to_others": "Words about hurting someone else",
    "acute_distress": "Signs of strong distress",
}
FLAGGED = "Flagged for review"
UNKNOWN_URGENCY = "Urgency was not recorded for this session."
RECORDED_SESSIONS = "Recorded sessions from this device"
NONE_FLAGGED = "No sessions were flagged for your attention."
NONE_RECORDED = "No monitoring sessions have been recorded yet."   # not "none flagged" (Component 4's review of #101)
LOAD_FAILED = "Recorded sessions could not be loaded."

# Parent Guidance: Component 4's lines for an urgent daily record (ui/dashboard_pages/safety_notifications.py),
# with the latest urgent session's time, then the helplines; for flagged sessions only, a review and a check-in.
URGENT_GUIDANCE = (
    "**Review:** Review the recorded urgent safety information from {time}.",
    "**Check in:** Choose a calm moment for a supportive, open-ended conversation and invite your child to share "
    "their perspective.",
    "**Seek support:** Seek appropriate human support if the recorded information raises concern.",
    HELPLINE_LINE,
)
REVIEW_GUIDANCE = (
    "**Review:** Review the sessions flagged for review.",
    "**Check in:** At a calm moment, ask an open-ended question about how things have felt online.",
)

# Component 3's escalation reasons (fsm_controller._escalation_reason).
ESCALATION_REASONS = {
    "risk_level=high": "the content was rated high concern.",
    "emotional_state=distressed": "your child's replies showed distress.",
}
DISENGAGEMENT = {   # ADR 0008 and ticket 33: "{kind} at risk_level={level}"
    "refusal": "your child did not want to talk about it.",
    "no_reply": "your child stopped replying.",
    "dont_know_to_both_forms": 'your child said "I don\'t know" twice.',
}
CATEGORIES = {      # the risk categories of Component 1's and Component 2's contracts
    "explicit_visual": "explicit images",
    "violence": "violence",
    "self_harm_imagery": "images of self-harm",
    "hate_speech": "hateful language",
    "cyberbullying": "bullying",
    "grooming_language": "possible grooming messages",
    "self_harm_language": "words about self-harm",
    "unknown_flagged": "content the monitor flagged",
}
SCREEN_DETECTORS = {"weapon": "a weapon", "adult_content": "adult content", "violence": "violence"}  # Component 1
CONCERN_LEVELS = ("low", "moderate", "high")    # the record's risk_level, shown as "Concern level"

# Technical parts, never shown: the number of turns, "no reply" (the escalation reason says it) and how detections
# combined (the categories say what was detected).
_HIDDEN = re.compile(r"\d+ turns?|no reply|combined \d+ detections: .+ -> confidence \d+\.\d+")
_DISENGAGED = re.compile(rf"({'|'.join(DISENGAGEMENT)}) at risk_level=({'|'.join(CONCERN_LEVELS)})")


def plural(count, word):
    return f"{count} {word if count == 1 else word + 's'}"


@dataclass(frozen=True)
class SessionAlert:
    moment: datetime          # when the session was recorded, on the parent's clock
    time: str                 # the same, as the parent reads it: "28 Dec 2026, 22:50"
    title: str
    urgent: bool
    details: tuple[str, ...] = ()   # why it was flagged, what was detected or on screen, the concern level
    stored: tuple[str, ...] = ()    # parts of dialogue_summary this module does not know, as stored
    note: str | None = None


@dataclass(frozen=True)
class SessionAlerts:
    total: int = 0                            # every session, flagged or not
    urgent: tuple[SessionAlert, ...] = ()     # newest first
    flagged: tuple[SessionAlert, ...] = ()    # every other escalated session, newest first

    @property
    def flagged_count(self):
        return len(self.urgent) + len(self.flagged)

    @property
    def latest_time(self):
        """When the latest flagged session was recorded, as the parent reads it, or None."""
        newest = [group[0] for group in (self.urgent, self.flagged) if group]
        return max(newest, key=lambda alert: alert.moment).time if newest else None

    @property
    def caption(self):
        caption = f"{RECORDED_SESSIONS} · {plural(self.total, 'session')}"
        if self.latest_time is None:
            return caption
        return f"{caption} · {self.flagged_count} flagged · latest flagged {self.latest_time}"

    @property
    def none_flagged(self):
        """With no flagged session, what the Safety pages say: that none was recorded, or that none was flagged.
        None while a session is flagged."""
        if self.latest_time is not None:
            return None
        return NONE_FLAGGED if self.total else NONE_RECORDED

    @property
    def overview(self):
        """The Overview's Safety Alerts line."""
        if self.latest_time is None:
            return self.none_flagged
        line = f"{plural(self.flagged_count, 'session')} flagged for your attention"
        if self.urgent:
            line += ", and it is urgent" if self.flagged_count == 1 else f", {len(self.urgent)} of them urgent"
        return f"{line}. Latest: {self.latest_time}."

    @property
    def urgent_banner(self):
        if not self.urgent:
            return ""
        one = len(self.urgent) == 1
        return (f"{plural(len(self.urgent), 'recorded session')} {'was' if one else 'were'} marked urgent. "
                f"Review {'it' if one else 'them'} below and seek appropriate human support.")

    @property
    def guidance(self):
        """Parent Guidance lines (Markdown), after Component 4's "A recorded flag does not by itself confirm ..."."""
        if self.urgent:
            return (URGENT_GUIDANCE[0].format(time=self.urgent[0].time), *URGENT_GUIDANCE[1:])
        return REVIEW_GUIDANCE if self.flagged else ()


def local_time(moment):
    """A moment as the parent reads it: '28 Dec 2026, 22:50'."""
    return f"{moment.day} {moment:%b %Y, %H:%M}"


def _reason(text):
    if text in ESCALATION_REASONS:
        return ESCALATION_REASONS[text]
    disengaged = _DISENGAGED.fullmatch(text)
    return DISENGAGEMENT[disengaged.group(1)] if disengaged else None


def _screen(text):
    names = text.split(", ")
    return ", ".join(SCREEN_DETECTORS[name] for name in names) if all(n in SCREEN_DETECTORS for n in names) else None


def describe(record):
    """(details, stored) for one session: its summary's known parts in parent words, then its concern level."""
    why = detected = screen = None
    stored = []
    for part in (record.get("dialogue_summary") or "").split("; "):
        part = part.strip()
        if not part or _HIDDEN.fullmatch(part):
            continue
        # "risk_category=violence", "escalated: risk_level=high", "screen: weapon"
        separator = "=" if part.startswith("risk_category=") else ": "
        key, _, value = part.partition(separator)
        if key == "risk_category" and value in CATEGORIES:
            detected = f"Detected: {CATEGORIES[value]}."
        elif key == "escalated" and (reason := _reason(value)):
            why = f"Why it was flagged: {reason}"
        elif key == "screen" and (names := _screen(value)):
            screen = f"On screen: {names}."
        else:
            stored.append(part)
    seen = " ".join(line for line in (detected, screen) if line) or None
    level = record.get("risk_level")
    concern = f"Concern level: {level}" if level in CONCERN_LEVELS else None
    return tuple(line for line in (why, seen, concern) if line), tuple(stored)


def summarize(records, tz=None):
    """Session records (db.comp3.get_sessions_for_child()) -> the escalated ones in two groups. Times are on the
    parent's clock: `tz`, by default this computer's (Component 3 stores UTC)."""
    moments = {id(r): datetime.fromisoformat(r["timestamp"]).astimezone(tz) for r in records}
    # Newest first; of two sessions with the same time, the one stored later.
    ordered = sorted(reversed(records), key=lambda r: moments[id(r)], reverse=True)
    urgent, flagged = [], []
    for record in ordered:
        if record.get("escalation_flag") is not True:
            continue
        moment = moments[id(record)]
        when = local_time(moment)
        details, stored = describe(record)
        # A missing urgent_reason is unknown urgency (ticket 35): never urgent, and not "none" either.
        reason = record.get("urgent_reason")
        if reason in URGENT_REASONS:
            urgent.append(SessionAlert(moment, when, f"{when} · {URGENT_REASONS[reason]}", True, details, stored))
        else:
            flagged.append(SessionAlert(moment, when, f"{when} · {FLAGGED}", False, details, stored,
                                        UNKNOWN_URGENCY if reason is None else None))
    return SessionAlerts(len(records), tuple(urgent), tuple(flagged))
