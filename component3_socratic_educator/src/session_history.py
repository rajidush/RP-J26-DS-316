"""
Component 3's session history (ticket 29): labels only, per child, in the shared database (db/comp3.py).

The trigger gate (src/trigger_gate.py, ticket 28) records every trigger with what it did (started, waited,
merged), counts and merges from these records, and records each finished session's record. The live pipeline
asks `is_repeat` before a session. No line of the dialogue is ever stored, and nothing read here goes into a
model prompt (ADR 0004): a repeat changes only which opener INTERCEPT may use (grammar_decoder.REPEAT_OPENER).
"""
from datetime import datetime, timedelta

from db import comp3 as store

from . import config
from .schemas import EvaluateOutput, TriggerPayload


def is_repeat(trigger: TriggerPayload, child_id: str) -> bool:
    """The child had a finished session in this trigger's risk category within config.REPEAT_WINDOW_DAYS
    before the trigger. A finished session is timed by its record (when EVALUATE ran), the trigger by its
    own timestamp; triggers seconds apart are ticket 28's merge, not a repeat."""
    at = datetime.fromisoformat(trigger.timestamp)
    return store.had_finished_session_in_category(
        child_id, trigger.risk_category.value, since=at - timedelta(days=config.REPEAT_WINDOW_DAYS), until=at)


def record_trigger(trigger: TriggerPayload, child_id: str, action: str, session_id: str | None,
                   received_at: datetime, joining: list[int] = ()) -> None:
    """The labels of a trigger the gate received, what it did with it (started, waited, merged) and the
    session it started or joined (None when it waited). `joining`: history ids of waiting triggers that join
    the session this one starts, written in the same transaction. A trigger that breaks its inbound contract
    raises here and is not recorded, as the controller would refuse it."""
    trigger.validate()
    store.save_comp3_trigger({**trigger.to_dict(), "child_id": child_id, "action": action,
                              "session_id": session_id, "received_at": received_at.isoformat()}, joining=joining)


def triggers_since(child_id: str, since: datetime) -> list[dict]:
    """The child's triggers received at or after `since`, in arrival order."""
    return store.get_triggers_received_since(child_id, since)


def finished_sessions(child_id: str | None = None) -> list[dict]:
    """The finished sessions' records, of one child or of every child."""
    return store.get_sessions_for_child(child_id) if child_id is not None else store.list_sessions()


def triggers_in_sessions(child_id: str | None = None) -> list[dict]:
    """Every trigger that started or joined a session, of one child or of every child, in arrival order."""
    return store.get_triggers_in_sessions(child_id)


def record_finished(evaluate_output: EvaluateOutput, child_id: str, received_at: datetime | None = None) -> None:
    """The finished session's record, the one Component 4 receives, with the child it belongs to and when it
    was stored (the gate's clock; now if not given)."""
    store.save_comp3_output({**evaluate_output.to_dict(), "child_id": child_id,
                             "received_at": received_at.isoformat() if received_at else None})
