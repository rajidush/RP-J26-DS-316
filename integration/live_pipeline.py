"""
Component 1's live monitor connected to Component 3 (ticket 33). One process, like end_to_end_pipeline.py.

Run from the project root:
    python integration/live_pipeline.py                      # the live screen, the in-process model, band 8-10
    python integration/live_pipeline.py --age-band 11-13     # stands in for the device launcher setting
    python integration/live_pipeline.py --mock               # Component 1's mock script: no detector models
    python integration/live_pipeline.py --backend offline    # no model: INTERCEPT uses its fallback line
    python integration/live_pipeline.py --no-adult           # other arguments go to Component 1's run_monitor.py

Component 1's monitor runs as it does on its own (run_monitor.py --live --respond): it blurs or blocks flagged
frames. It also hands each flagged payload to this module (its on_payload hook):

- LiveBridge: only the first payload of each Component 1 incident reaches Component 3's trigger gate; none while a
  conversation is open; none for config.LIVE_COOLDOWN_SECONDS after one. Component 1 keeps protecting the screen
  meanwhile.
- converse(): the session runs on a worker thread, through the gate (handle_triggers, the path
  end_to_end_pipeline.py takes), in a dialogue card on Component 1's overlay. The card shows "…" at once, then each
  line with a reply box, then the closing line and "Done"; every card before the closing one has an "I don't want
  to talk" button. No reply within config.REPLY_TIMEOUT_SECONDS ends the session as "no reply" (counted like a
  refusal, ADR 0008) and closes the card at once.
- The record goes to the session history in the shared database (DATABASE_URL, default sqlite:///project.db), as
  the device's child, so Component 4's dashboard shows it.

Component 1 never imports Component 3: it calls only the hooks given to it.
"""
import argparse
import logging
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import db                                                                             # noqa: E402
from component3_socratic_educator.src import config                                   # noqa: E402
from component3_socratic_educator.src.schemas import TriggerPayload                   # noqa: E402
from component3_socratic_educator.src.trigger_gate import TriggerGate                # noqa: E402
from integration.comp3_to_comp4 import DEVICE_CHILD_ID                                # noqa: E402
from integration.end_to_end_pipeline import as_trigger, handle_triggers, offline_model  # noqa: E402

log = logging.getLogger("live_pipeline")

#: The card's text while the model writes INTERCEPT.
WAITING_TEXT = "…"
#: The refusal button's label. Pressing it sends this text as the child's reply, so the record shows exactly what
#: they chose, and the controller's refusal path closes kindly.
REFUSAL_REPLY = "I don't want to talk"
DONE_LABEL = "Done"

class LiveBridge:
    """Decides which of Component 1's payloads start a conversation. Component 1 emits a payload for every flagged
    frame, and the frames of one incident share a session_id: sent as they are, the gate would merge each one and
    raise the combined confidence, and after its merge window start a second session under the same ID.

    `start(trigger)` must return at once (it starts the conversation on its own thread); the conversation calls
    conversation_ended() when it is over. Called on Component 1's monitoring thread."""

    def __init__(self, start: Callable[[TriggerPayload], None], clock: Callable[[], float] = time.monotonic,
                 cooldown_s: float = config.LIVE_COOLDOWN_SECONDS):
        self._start, self._clock, self._cooldown_s = start, clock, cooldown_s
        self._lock = threading.Lock()
        self._seen: set[str] = set()             # every incident a payload arrived for, started or not
        self._ended_at: Optional[float] = None
        self.in_conversation = False

    def on_payload(self, payload: dict) -> str:
        """One flagged frame's payload. Returns what it did: "started"; "in_conversation" (nothing reaches the gate
        while a conversation is open); "same_incident" (a later frame of an incident already seen, so an incident
        that began during a conversation or the cooldown never starts one); "cooling_down"."""
        with self._lock:
            incident = payload["session_id"]
            first = incident not in self._seen
            self._seen.add(incident)
            if self.in_conversation:
                return "in_conversation"
            if not first:
                return "same_incident"
            if self._ended_at is not None and self._clock() - self._ended_at < self._cooldown_s:
                return "cooling_down"
            trigger = as_trigger(payload)
            self.in_conversation = True
        try:
            self._start(trigger)
        except Exception:
            with self._lock:
                self.in_conversation = False
            raise
        return "started"

    def conversation_ended(self) -> None:
        with self._lock:
            self.in_conversation = False
            self._ended_at = self._clock()


class CardResponder:
    """The controller's `respond`, answered on the card. The session runs on a worker thread and calls it with each
    line; the card (Tk's thread) calls send() or refuse(). Returns the reply, or None when none came within
    timeout_s: the controller then ends the session as "no reply" (ticket 33), and timed_out is True."""

    def __init__(self, show_line: Callable[[str], None], timeout_s: float = config.REPLY_TIMEOUT_SECONDS):
        self._show_line, self.timeout_s = show_line, timeout_s
        self._replies: queue.Queue[str] = queue.Queue()
        self._refused = threading.Event()
        self._done = threading.Event()
        self.timed_out = False

    def __call__(self, line: str) -> Optional[str]:
        if self._refused.is_set():               # pressed before this line (on the "…" card): it is not put to them
            return REFUSAL_REPLY
        while True:                              # a reply from before this line (a double click) is not its answer
            try:
                self._replies.get_nowait()
            except queue.Empty:
                break
        self._show_line(line)
        try:
            return self._replies.get(timeout=self.timeout_s)
        except queue.Empty:
            self.timed_out = True
            return None

    def send(self, text: str) -> None:
        """The card's Send: a blank reply is ignored."""
        text = (text or "").strip()
        if text:
            self._replies.put(text)

    def refuse(self) -> None:
        """The refusal button, on a line's card or on the "…" card before the first line."""
        self._refused.set()
        self._replies.put(REFUSAL_REPLY)

    def done(self) -> None:
        self._done.set()

    def wait_done(self) -> bool:
        """Wait for the closing card's Done, at most timeout_s. False: nobody pressed it."""
        pressed = self._done.wait(self.timeout_s)
        self._done.clear()
        return pressed


def converse(trigger: TriggerPayload, card, gate: TriggerGate, bridge: LiveBridge, age_band: Optional[str] = None,
             model_call=None, timeout_s: float = config.REPLY_TIMEOUT_SECONDS,
             child_id: str = DEVICE_CHILD_ID) -> dict:
    """One conversation on the card, through the gate. `card` has show_card(text, on_send=None, actions=()) and
    hide_card(), as Component 1's overlay does. Returns handle_triggers' outcome for the trigger. The card closes and
    the bridge's cooldown starts whatever happens. After no reply, the card closes at once: no closing line waits
    for a child who has gone."""
    refusal = [(REFUSAL_REPLY, lambda: responder.refuse())]
    responder = CardResponder(lambda line: card.show_card(line, on_send=responder.send, actions=refusal), timeout_s)
    try:
        card.show_card(WAITING_TEXT, actions=refusal)    # at once, while the model writes INTERCEPT
        [outcome] = handle_triggers([trigger], responder, gate, model_call=model_call, child_id=child_id,
                                    age_band=age_band)
        session = outcome["session"]
        if session is not None and not responder.timed_out:
            card.show_card(session["turns"][-1]["system_text"], actions=[(DONE_LABEL, responder.done)])
            responder.wait_done()
        return outcome
    finally:
        card.hide_card()
        bridge.conversation_ended()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Component 1's live monitor connected to Component 3 (ticket 33). "
                                             "Other arguments go to Component 1's run_monitor.py.")
    ap.add_argument("--age-band", choices=config.AGE_BANDS, default=config.DEFAULT_AGE_BAND,
                    help="the child's age band; stands in for the device launcher setting")
    ap.add_argument("--backend", choices=(*config.MODEL_BACKENDS, "offline"), default="in_process",
                    help="INTERCEPT's model: in-process (the PP2 demo), LM Studio, or none (the fallback line)")
    ap.add_argument("--mock", action="store_true",
                    help="Component 1's mock script instead of the screen: no detector models needed")
    ap.add_argument("--respond", choices=("auto", "blur", "block"), default="auto",
                    help="Component 1's overlay mode (run_monitor.py --respond)")
    args, c1_args = ap.parse_known_args(argv)

    if args.backend != "offline":
        os.environ["C3_MODEL_BACKEND"] = args.backend
    model_call = offline_model if args.backend == "offline" else None
    db.init_db()
    gate = TriggerGate()
    shown_on = {}                                    # "overlay": Component 1's overlay, where the card goes

    def run(trigger: TriggerPayload) -> None:
        try:
            outcome = converse(trigger, shown_on["overlay"], gate, bridge, age_band=args.age_band,
                               model_call=model_call)
            session = outcome["session"]
            log.info("gate: %s (session %s)", outcome["action"], (outcome["session_id"] or "-")[:8])
            if session is not None:
                log.info("record for Component 4: %s", session["record"])
        except Exception:
            log.exception("the conversation failed; the card is closed")
            bridge.conversation_ended()              # also when it failed before converse() began

    bridge = LiveBridge(lambda trigger: threading.Thread(target=run, args=(trigger,), daemon=True,
                                                         name="c3-conversation").start())

    def on_payload(payload: dict) -> None:
        action = bridge.on_payload(payload)
        if action == "started":
            log.info("Component 1 incident %s (%s %.2f) -> conversation", payload["session_id"][:8],
                     payload["context_metadata"].get("category", payload["risk_category"]),
                     payload["confidence_score"])

    from component1_screen_monitoring.src import run_monitor
    c1_argv = ["--mock" if args.mock else "--live", "--respond", args.respond, *c1_args]
    # Printed: Component 1's run_monitor sets up logging only when it starts.
    print(f"live pipeline: Component 1 {' '.join(c1_argv)}; age band {args.age_band}; INTERCEPT backend "
          f"{args.backend}; cooldown {config.LIVE_COOLDOWN_SECONDS}s; reply limit {config.REPLY_TIMEOUT_SECONDS}s; "
          f"records to {os.environ.get('DATABASE_URL', 'sqlite:///project.db')}", flush=True)
    # stay_open: when the mock script or the loop ends, a conversation still open keeps the overlay up.
    run_monitor.main(c1_argv, on_payload=on_payload, on_overlay=lambda o: shown_on.__setitem__("overlay", o),
                     stay_open=lambda: bridge.in_conversation)


if __name__ == "__main__":
    main()
