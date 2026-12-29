"""
Component 3 (Socratic Educator) storage.

Contract: docs/interface-contracts/comp3_to_comp4.schema.json
(EvaluateOutput, Socratic Educator -> Profiling/XAI). One row per dialogue
session. Only the contract's fields are stored -- never raw conversation
content. Unknown keys in incoming data are dropped, not saved.

urgent_reason (ticket 35) is optional in the contract: why a session needs a
parent at once (none, self_harm, harm_to_others, acute_distress). A record
without it, such as every record stored before it, reads back as None:
unknown, not "none".

child_id is an optional extra, NOT part of the contract: Component 3's data
harness adds it to its exported rows (component3_socratic_educator/out/,
see DATASET_CARD.md) so sessions can be grouped per child. Records with and
without it are both accepted until the contract decides.

Session history (ticket 29): comp3_triggers keeps every trigger the educator
receives, per child, with what was done with it (started, waited or merged,
the last two from ticket 28's gate) and the session it started or joined.
Labels only (source, category, content type, confidence, when it was
received): never the trigger's text or context_metadata, and never a line
of the dialogue. With comp3_sessions it is the history the gate counts from,
the repeat check reads, and Component 4 can read.
"""
from datetime import datetime
from typing import Literal, Optional, get_args

from pydantic import (AwareDatetime, BaseModel, ConfigDict, Field, StrictBool,
                      StrictFloat, StrictInt, StrictStr, ValidationError)
from sqlalchemy import (Boolean, CheckConstraint, DateTime, Float, Integer, String,
                        Text, case, exists, func, inspect, select, text)
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Mapped, mapped_column

from db.base import (Base, DuplicateRecordError, InvalidRecordError, as_utc,
                     session_scope, utcnow)

RiskLevel = Literal["low", "moderate", "high"]
EmotionalState = Literal["calm", "defensive", "distressed", "unclear"]
UrgentReason = Literal["none", "self_harm", "harm_to_others", "acute_distress"]
RISK_LEVELS = get_args(RiskLevel)
EMOTIONAL_STATES = get_args(EmotionalState)
URGENT_REASONS = get_args(UrgentReason)
# The two inbound contracts (docs/interface-contracts/comp1_to_comp3 and comp2_to_comp3).
SourceComponent = Literal["component1_screen_monitoring", "component2_hate_speech_detection"]
RiskCategory = Literal["explicit_visual", "violence", "self_harm_imagery", "unknown_flagged",
                       "hate_speech", "cyberbullying", "grooming_language", "self_harm_language"]
ContentType = Literal["image", "video_frame", "on_screen_text", "text_message", "voice_transcript"]
# What the educator did with a trigger: started a session, waited (ticket 28: a first or second speech
# detection), or merged it into another trigger's session.
TriggerAction = Literal["started", "waited", "merged"]
SOURCE_COMPONENTS = get_args(SourceComponent)
RISK_CATEGORIES = get_args(RiskCategory)
CONTENT_TYPES = get_args(ContentType)
TRIGGER_ACTIONS = get_args(TriggerAction)
# Actions that put the trigger in a session.
_IN_A_SESSION = ("started", "merged")


def _sql_in(column, values):
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


# --- Pydantic schema (validates before anything touches the DB) ---------------

class Comp3Output(BaseModel):
    # Strict scalar types so e.g. "true" or 1.0 aren't silently coerced; the
    # JSON contract says boolean / integer. Extra keys are ignored (and so
    # never stored) because the contract doesn't forbid additional properties.
    model_config = ConfigDict(extra="ignore")

    session_id: StrictStr
    timestamp: AwareDatetime  # JSON Schema "date-time" requires an offset, e.g. ...Z
    risk_level: RiskLevel
    emotional_state: EmotionalState
    self_regulation_shown: StrictBool
    escalation_flag: StrictBool
    dialogue_turns: StrictInt = Field(ge=1)
    dialogue_summary: Optional[StrictStr] = None
    # Optional in the contract (ticket 35); missing is unknown, so it stays None, never "none".
    urgent_reason: Optional[UrgentReason] = None
    # Not in the contract; from Component 3's data harness (see module docstring).
    child_id: Optional[StrictStr] = Field(default=None, min_length=1, max_length=64)
    # When the record was stored; the trigger gate passes its own clock (ticket 28), else now.
    received_at: Optional[AwareDatetime] = None


class Comp3TriggerRecord(BaseModel):
    """One trigger's labels. Everything else in a TriggerPayload (content_type,
    context_metadata, any text) is ignored, so it is never stored."""
    model_config = ConfigDict(extra="ignore")

    child_id: StrictStr = Field(min_length=1, max_length=64)
    session_id: Optional[StrictStr] = Field(default=None, min_length=1, max_length=128)
    timestamp: AwareDatetime
    source_component: SourceComponent
    risk_category: RiskCategory
    # A label from the contracts' enum; the gate rebuilds a combined trigger from it (ticket 28).
    content_type: Optional[ContentType] = None
    confidence_score: StrictFloat | StrictInt = Field(ge=0, le=1)
    action: TriggerAction
    # When Component 3 received it (the gate's clock, ticket 28); now if not given.
    received_at: Optional[AwareDatetime] = None


# --- Table ---------------------------------------------------------------------

class Comp3Session(Base):
    __tablename__ = "comp3_sessions"
    __table_args__ = (
        # Defence in depth: the DB rejects bad rows even if Pydantic is bypassed.
        CheckConstraint(_sql_in("risk_level", RISK_LEVELS), name="ck_comp3_risk_level"),
        CheckConstraint(_sql_in("emotional_state", EMOTIONAL_STATES),
                        name="ck_comp3_emotional_state"),
        CheckConstraint("dialogue_turns >= 1", name="ck_comp3_dialogue_turns"),
        # NULL passes: an unknown urgency (ticket 35).
        CheckConstraint(_sql_in("urgent_reason", URGENT_REASONS), name="ck_comp3_urgent_reason"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    # Shared key across component tables (see db/__init__.py).
    session_id: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    risk_level: Mapped[str] = mapped_column(String(16), index=True)
    emotional_state: Mapped[str] = mapped_column(String(16))
    self_regulation_shown: Mapped[bool] = mapped_column(Boolean)
    escalation_flag: Mapped[bool] = mapped_column(Boolean, index=True)
    dialogue_turns: Mapped[int] = mapped_column(Integer)
    dialogue_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # Null for rows stored before ticket 35, and for records sent without it.
    urgent_reason: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    child_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    def to_dict(self):
        """Contract-shaped dict (timestamp as ISO 8601) plus id and received_at."""
        out = {
            "id": self.id,
            "session_id": self.session_id,
            "timestamp": as_utc(self.timestamp).isoformat(),
            "risk_level": self.risk_level,
            "emotional_state": self.emotional_state,
            "self_regulation_shown": self.self_regulation_shown,
            "escalation_flag": self.escalation_flag,
            "dialogue_turns": self.dialogue_turns,
            # Always present, None when unknown (ticket 35, decision 4), so a reader never
            # takes a missing key for "none".
            "urgent_reason": self.urgent_reason,
            "received_at": as_utc(self.received_at).isoformat(),
        }
        # Optional in the contract and typed as string, so omit rather than emit null.
        if self.dialogue_summary is not None:
            out["dialogue_summary"] = self.dialogue_summary
        if self.child_id is not None:
            out["child_id"] = self.child_id
        return out


class Comp3Trigger(Base):
    """One row per trigger received (ticket 29). session_id is null for a trigger
    that waited and never joined a session."""
    __tablename__ = "comp3_triggers"
    __table_args__ = (
        CheckConstraint(_sql_in("source_component", SOURCE_COMPONENTS), name="ck_comp3_trigger_source"),
        CheckConstraint(_sql_in("risk_category", RISK_CATEGORIES), name="ck_comp3_trigger_category"),
        CheckConstraint(_sql_in("content_type", CONTENT_TYPES), name="ck_comp3_trigger_content_type"),
        CheckConstraint(_sql_in("action", TRIGGER_ACTIONS), name="ck_comp3_trigger_action"),
        CheckConstraint("confidence_score >= 0 AND confidence_score <= 1", name="ck_comp3_trigger_confidence"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    child_id: Mapped[str] = mapped_column(String(64), index=True)
    session_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, index=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    source_component: Mapped[str] = mapped_column(String(64))
    risk_category: Mapped[str] = mapped_column(String(32), index=True)
    # Null for rows stored before ticket 28.
    content_type: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    confidence_score: Mapped[float] = mapped_column(Float)
    action: Mapped[str] = mapped_column(String(16))
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    def to_dict(self):
        return {
            "id": self.id,
            "child_id": self.child_id,
            "session_id": self.session_id,
            "timestamp": as_utc(self.timestamp).isoformat(),
            "source_component": self.source_component,
            "risk_category": self.risk_category,
            "content_type": self.content_type,
            "confidence_score": self.confidence_score,
            "action": self.action,
            "received_at": as_utc(self.received_at).isoformat(),
        }


def upgrade_schema(engine):
    """Bring existing comp3_sessions and comp3_triggers tables up to date
    (create_all() only creates missing tables, never missing columns).
    Idempotent; plain SQL that works on SQLite and PostgreSQL."""
    columns = {c["name"] for c in inspect(engine).get_columns(Comp3Session.__tablename__)}
    if "child_id" not in columns:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE comp3_sessions ADD COLUMN child_id VARCHAR(64)"))
            index = next(i for i in Comp3Session.__table__.indexes
                         if [c.name for c in i.columns] == ["child_id"])
            index.create(conn, checkfirst=True)
    # ticket 35: a comp3_sessions table made before urgent_reason; its rows read None (unknown).
    if "urgent_reason" not in columns:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE comp3_sessions ADD COLUMN urgent_reason VARCHAR(16)"))
    # ticket 28: a comp3_triggers table made by ticket 29 has no content_type.
    columns = {c["name"] for c in inspect(engine).get_columns(Comp3Trigger.__tablename__)}
    if "content_type" not in columns:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE comp3_triggers ADD COLUMN content_type VARCHAR(32)"))


# --- Save / query ----------------------------------------------------------------

def save_comp3_output(data: dict) -> int:
    """Validate a Component 3 EvaluateOutput record and insert it.

    Returns the new row id. Raises InvalidRecordError if the data breaks the
    contract, DuplicateRecordError if the session_id is already stored.
    """
    try:
        record = Comp3Output.model_validate(data)
    except ValidationError as exc:
        raise InvalidRecordError(f"Invalid Component 3 output: {exc}") from exc

    fields = record.model_dump()
    fields["timestamp"] = as_utc(fields["timestamp"])
    fields["received_at"] = as_utc(fields["received_at"]) if fields["received_at"] else utcnow()
    try:
        with session_scope() as session:
            row = Comp3Session(**fields)
            session.add(row)
            session.flush()
            return row.id
    except IntegrityError as exc:
        if get_session(record.session_id) is not None:
            raise DuplicateRecordError(
                f"Component 3 session_id {record.session_id!r} is already stored"
            ) from exc
        raise


def save_comp3_trigger(data: dict, joining: tuple[int, ...] | list[int] = ()) -> int:
    """Validate one trigger's labels and insert them (ticket 29). Returns the row id.
    Raises InvalidRecordError, writing nothing, if a label is outside the contracts.
    `joining` (ticket 28): ids of waiting triggers that join the session this trigger starts. In
    the same transaction they become merged and take its session_id; only waiting rows change."""
    try:
        record = Comp3TriggerRecord.model_validate(data)
    except ValidationError as exc:
        raise InvalidRecordError(f"Invalid Component 3 trigger: {exc}") from exc
    fields = record.model_dump()
    fields["timestamp"] = as_utc(fields["timestamp"])
    fields["confidence_score"] = float(fields["confidence_score"])
    fields["received_at"] = as_utc(fields["received_at"]) if fields["received_at"] else utcnow()
    with session_scope() as session:
        row = Comp3Trigger(**fields)
        session.add(row)
        if joining:
            for waiting in session.scalars(select(Comp3Trigger).where(Comp3Trigger.id.in_(list(joining)),
                                                                      Comp3Trigger.action == "waited")):
                waiting.action, waiting.session_id = "merged", record.session_id
        session.flush()
        return row.id


def get_triggers_for_child(child_id: str) -> list[dict]:
    """Every trigger for one child, oldest first."""
    with session_scope() as session:
        rows = session.scalars(
            select(Comp3Trigger).where(Comp3Trigger.child_id == child_id)
            .order_by(Comp3Trigger.timestamp, Comp3Trigger.id)
        )
        return [row.to_dict() for row in rows]


def get_triggers_received_since(child_id: str, since: datetime) -> list[dict]:
    """One child's triggers received at or after `since`, in the order they arrived: what the gate counts and
    merges from (ticket 28)."""
    with session_scope() as session:
        rows = session.scalars(
            select(Comp3Trigger).where(Comp3Trigger.child_id == child_id,
                                       Comp3Trigger.received_at >= as_utc(since))
            .order_by(Comp3Trigger.received_at, Comp3Trigger.id)
        )
        return [row.to_dict() for row in rows]


def get_triggers_in_sessions(child_id: Optional[str] = None) -> list[dict]:
    """Every trigger that started or joined a session (one child's, or every child's), in arrival order (ticket
    28). A trigger received after its session's record was stored merged too late to change the session."""
    query = select(Comp3Trigger).where(Comp3Trigger.action.in_(_IN_A_SESSION))
    if child_id is not None:
        query = query.where(Comp3Trigger.child_id == child_id)
    with session_scope() as session:
        rows = session.scalars(query.order_by(Comp3Trigger.received_at, Comp3Trigger.id))
        return [row.to_dict() for row in rows]


def had_finished_session_in_category(child_id: str, risk_category: str, since: datetime, until: datetime) -> bool:
    """Whether the child had a finished session (a comp3_sessions record) in this risk
    category, timestamped from `since` (inclusive) to `until` (exclusive): the repeat
    check (ticket 29). A trigger whose session never finished does not count."""
    query = select(exists().where(
        Comp3Trigger.child_id == child_id,
        Comp3Trigger.risk_category == risk_category,
        Comp3Trigger.action.in_(_IN_A_SESSION),
        Comp3Trigger.session_id == Comp3Session.session_id,
        Comp3Session.timestamp >= as_utc(since),
        Comp3Session.timestamp < as_utc(until),
    ))
    with session_scope() as session:
        return bool(session.scalar(query))


def get_session(session_id: str) -> dict | None:
    with session_scope() as session:
        row = session.scalar(select(Comp3Session).where(Comp3Session.session_id == session_id))
        return row.to_dict() if row else None


def list_child_ids() -> list[str]:
    """Distinct non-null child_ids, sorted."""
    with session_scope() as session:
        return list(session.scalars(
            select(Comp3Session.child_id).where(Comp3Session.child_id.is_not(None))
            .distinct().order_by(Comp3Session.child_id)
        ))


def get_sessions_for_child(child_id: str) -> list[dict]:
    """All sessions for one child, oldest first (chronological history)."""
    with session_scope() as session:
        rows = session.scalars(
            select(Comp3Session).where(Comp3Session.child_id == child_id)
            .order_by(Comp3Session.timestamp, Comp3Session.id)
        )
        return [row.to_dict() for row in rows]


def get_escalated_sessions() -> list[dict]:
    """Sessions flagged for parent review, newest (by session timestamp) first."""
    with session_scope() as session:
        rows = session.scalars(
            select(Comp3Session)
            .where(Comp3Session.escalation_flag.is_(True))
            .order_by(Comp3Session.timestamp.desc(), Comp3Session.id.desc())
        )
        return [row.to_dict() for row in rows]


def risk_summary() -> dict:
    """Count of sessions per risk_level, every level present (0 if none)."""
    with session_scope() as session:
        counts = dict(session.execute(
            select(Comp3Session.risk_level, func.count()).group_by(Comp3Session.risk_level)
        ).all())
    return {level: counts.get(level, 0) for level in RISK_LEVELS}


def list_sessions(risk_levels=None, emotional_states=None, escalation_flag=None,
                  start=None, end=None) -> list[dict]:
    """All sessions matching the filters, newest (by session timestamp) first.

    risk_levels / emotional_states: iterables of allowed values (None = any).
    escalation_flag: True / False / None (any).
    start / end: datetimes on the session timestamp, start inclusive, end
    exclusive; naive values are taken as UTC.
    """
    query = select(Comp3Session)
    if risk_levels is not None:
        query = query.where(Comp3Session.risk_level.in_(list(risk_levels)))
    if emotional_states is not None:
        query = query.where(Comp3Session.emotional_state.in_(list(emotional_states)))
    if escalation_flag is not None:
        query = query.where(Comp3Session.escalation_flag.is_(bool(escalation_flag)))
    if start is not None:
        query = query.where(Comp3Session.timestamp >= as_utc(start))
    if end is not None:
        query = query.where(Comp3Session.timestamp < as_utc(end))
    query = query.order_by(Comp3Session.timestamp.desc(), Comp3Session.id.desc())
    with session_scope() as session:
        return [row.to_dict() for row in session.scalars(query)]


def emotional_state_summary() -> dict:
    """Count of sessions per emotional_state, every state present (0 if none)."""
    with session_scope() as session:
        counts = dict(session.execute(
            select(Comp3Session.emotional_state, func.count())
            .group_by(Comp3Session.emotional_state)
        ).all())
    return {state: counts.get(state, 0) for state in EMOTIONAL_STATES}


def session_stats() -> dict:
    """Headline counts for the dashboard: total, escalated, high_risk and
    self_regulation (sessions where self_regulation_shown is True)."""
    def count_if(condition):
        return func.coalesce(func.sum(case((condition, 1), else_=0)), 0)

    with session_scope() as session:
        total, escalated, high_risk, self_regulation = session.execute(select(
            func.count(),
            count_if(Comp3Session.escalation_flag.is_(True)),
            count_if(Comp3Session.risk_level == "high"),
            count_if(Comp3Session.self_regulation_shown.is_(True)),
        ).select_from(Comp3Session)).one()
    return {"total": total, "escalated": escalated, "high_risk": high_risk,
            "self_regulation": self_regulation}
