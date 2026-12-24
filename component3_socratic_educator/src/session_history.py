"""
Component 3's session history (ticket 29): labels only, per child, in the shared database (db/comp3.py).

The live pipeline asks `is_repeat` before a session, records the trigger that starts it, and records the
finished session's record after it. No line of the dialogue is ever stored, and nothing read here goes into a
model prompt (ADR 0004): a repeat changes only which opener INTERCEPT may use (grammar_decoder.REPEAT_OPENER).
Ticket 28's gate will also record triggers that wait or merge.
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


def record_started(trigger: TriggerPayload, child_id: str) -> None:
    """The labels of the trigger that starts a session. A trigger that breaks its inbound contract raises
    here and is not recorded, as the controller would refuse it."""
    trigger.validate()
    store.save_comp3_trigger({**trigger.to_dict(), "child_id": child_id, "action": "started"})


def record_finished(evaluate_output: EvaluateOutput, child_id: str) -> None:
    """The finished session's record, the one Component 4 receives, with the child it belongs to."""
    store.save_comp3_output({**evaluate_output.to_dict(), "child_id": child_id})
