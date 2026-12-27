"""
End-to-end integration pipeline.

This is what "the whole system running on a consumer laptop" actually is:
one Python process that imports each component's real module (or, right
now, its stub) and calls them in sequence. No servers, no containers, no
network calls between components -- everything is in-process function
calls passing dicts that match the shared JSON Schemas.

Run from the project root:
    python integration/end_to_end_pipeline.py
    python integration/end_to_end_pipeline.py --source component2
    python integration/end_to_end_pipeline.py --source component2 --text "nobody likes you, just leave the group" --age 10
    python integration/end_to_end_pipeline.py --source both # the screen and audio of one video: one session
    python integration/end_to_end_pipeline.py --offline     # no model: INTERCEPT uses its fallback line

Every trigger goes to Component 3's trigger gate (ticket 28, ADR 0009;
component3_socratic_educator/src/trigger_gate.py), never straight to the
controller: a screen detection starts a session at once, a speech detection on
the third within 10 minutes (self-harm and grooming at once), and detections
within 30 seconds are one session. The gate keeps Component 3's session history
(ticket 29) in the shared database (DATABASE_URL, default sqlite:///project.db):
every trigger and what the gate did with it, and every finished session's
record, labels only. A repeat session opens with the repeat line. --no-history
skips the gate and the history: the trigger starts a session at once.

As each component owner finishes their real implementation, they replace
their stub import below with their real module -- nobody else's code
needs to change, because everyone was built against the same schemas.
"""
import argparse
import sys
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Optional

# One sys.path entry is all that's needed: every component is imported by
# its unique top-level package name (component1_screen_monitoring, etc.),
# never by the generic "src" name alone -- that's what avoids the module
# name collisions you'd get if two components' "src" packages were both
# added to sys.path directly.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from component1_screen_monitoring.src.component1 import simulate_screen_capture as comp1_capture  # noqa: E402
from component2_hate_speech_detection.src.component2 import analyze_text as comp2_analyze          # noqa: E402
from component4_profiling_xai.src.component4 import generate_report as comp4_report                # noqa: E402
from component3_socratic_educator.src.fsm_controller import DialogueState, FSMController           # noqa: E402
from component3_socratic_educator.src.grammar_decoder import GrammarConstrainedGenerator           # noqa: E402
from component3_socratic_educator.src.schemas import RiskCategory, TriggerPayload                   # noqa: E402
from component3_socratic_educator.src import config, session_history                              # noqa: E402
from component3_socratic_educator.src.trigger_gate import TriggerGate                             # noqa: E402
from integration.comp3_to_comp4 import DEVICE_CHILD_ID, to_emotional_pattern_row                   # noqa: E402
import db                                                                                          # noqa: E402

_TRIGGER_FIELDS = {f.name for f in fields(TriggerPayload)}


def cli_respond(prompt: str) -> str:
    print(f"\n[Socratic Educator]: {prompt}")
    return input("[Child]: ")


def offline_model(*_args, **_kwargs):
    """A model call that always fails, so INTERCEPT takes its fallback line."""
    raise ConnectionError("offline run: no model called")


def as_trigger(payload: dict) -> TriggerPayload:
    """A Component 1 or 2 payload (a dict of its contract) as Component 3's TriggerPayload. The contracts allow
    fields beyond these; they are left out."""
    data = {k: v for k, v in payload.items() if k in _TRIGGER_FIELDS}
    return TriggerPayload(**{**data, "risk_category": RiskCategory(data["risk_category"])})


def build_trigger_from(source: str, text: Optional[str] = None, age: int = 10) -> Optional[TriggerPayload]:
    """C1's simulated capture, C2's mock fixture, or -- given `text` -- C2's real engine for a
    child of `age`. None means C2 checked the text and found nothing that should wake C3."""
    if source == "component1":
        raw = comp1_capture()
    else:
        raw = comp2_analyze(text, age=age) if text is not None else comp2_analyze()
        if raw is None:
            return None
    return as_trigger(raw)


@dataclass
class RecordingGenerator(GrammarConstrainedGenerator):
    """Keeps every generated line as (state, line, INQUIRE's move arguments), with
    what the model produced when its line was blocked (the transcript records only
    the delivered text), for the run log and the demo page's unfinished sessions."""
    lines: list = field(default_factory=list)

    def generate_with_source(self, state, risk_category, attempt=0, upstream_context=None, **inquire):
        line = super().generate_with_source(state, risk_category, attempt, upstream_context, **inquire)
        self.lines.append((state, line, inquire))
        return line


def run_session(trigger: TriggerPayload, respond, model_call=None, child_id: str = DEVICE_CHILD_ID,
                repeat: bool = False, gate: Optional[TriggerGate] = None, age_band: Optional[str] = None) -> dict:
    """One session through the whole chain: trigger -> FSM (constrained INTERCEPT,
    template INQUIRE) -> schema-validated record -> Component 4 input row and report.
    model_call=None uses the live model; pass offline_model for a run without one.
    `repeat` opens with the repeat line. `gate`: the gate that started this session
    (handle_triggers) adds the combined detections to the record and stores it in the
    session history. Without one nothing is stored, so tests and evidence runs never
    touch the database. `age_band`: the child's band (one of config.AGE_BANDS); None words every line for
    config.DEFAULT_AGE_BAND."""
    generator = RecordingGenerator(model_call=model_call)
    evaluate_output, transcript = FSMController(generator=generator, age_band=age_band).run(trigger, respond,
                                                                                           repeat=repeat)
    if gate is not None:
        gate.finish(trigger.session_id, evaluate_output)
    record = evaluate_output.to_dict()

    lines = iter(generator.lines)   # one per INTERCEPT / INQUIRE turn, in order
    turns = []
    for t in transcript.turns:
        line = None
        if t.state in (DialogueState.INTERCEPT, DialogueState.INQUIRE):
            state, line, _ = next(lines)
            if state != t.state.name:   # fail loudly rather than label a turn with another line's source
                raise RuntimeError(f"generator line for {state} paired with a {t.state.name} turn")
        turns.append({"state": t.state.name, "system_text": t.system_text, "child_response": t.child_response,
                      "move": t.move, "easier": t.easier, "age_band": t.age_band,
                      "source": line.source if line else None, "reason": line.reason if line else None,
                      "model_output": line.model_output if line else None})
    return {"trigger": trigger.to_dict(), "repeat": repeat, "turns": turns, "record": record,
            "component4_row": to_emotional_pattern_row(evaluate_output, child_id),
            "report": comp4_report(record)}


def handle_triggers(triggers: list[TriggerPayload], respond, gate: TriggerGate, model_call=None,
                    child_id: str = DEVICE_CHILD_ID, age_band: Optional[str] = None) -> list[dict]:
    """The live pipeline (ticket 28): every trigger goes to Component 3's gate, never straight to the
    controller. The gate records each one in the session history and decides: start a session now,
    wait (a first or second speech detection), or merge into another detection's session. Triggers
    given together all reach the gate before any session runs, as when the screen and the audio of
    one video are flagged together, so a merge reaches its session before EVALUATE. One outcome per
    trigger, in order: its action, the session it started or joined, and for "started" the session's
    log (run_session; a repeat opens with the repeat line)."""
    decisions = [gate.receive(t, child_id) for t in triggers]
    outcomes = []
    for t, decision in zip(triggers, decisions):
        log = None
        if decision.action == "started":
            log = run_session(decision.trigger, respond, model_call=model_call, child_id=child_id,
                              repeat=session_history.is_repeat(decision.trigger, child_id), gate=gate,
                              age_band=age_band)
        outcomes.append({"trigger": t.to_dict(), "action": decision.action, "session_id": decision.session_id,
                         "session": log})
    return outcomes


def main():
    parser = argparse.ArgumentParser(description="Run the full 4-component pipeline once, end to end.")
    parser.add_argument("--source", choices=["component1", "component2", "both"], default="component1",
                         help="Which upstream detector triggers this run; both: the screen and the audio of one "
                              "video, flagged together")
    parser.add_argument("--offline", action="store_true", help="Run without the model (fallback INTERCEPT line)")
    parser.add_argument("--text", help="Component 2 only: a message to check with the real C2 engine "
                                       "(without it, C2's mock fixture is used)")
    parser.add_argument("--age", type=int, default=10, help="Component 2 only: the child's age, 8-15")
    parser.add_argument("--no-history", action="store_true",
                        help="Skip Component 3's gate and session history: the trigger starts a session at once "
                             "and nothing is read or written in the shared database")
    args = parser.parse_args()
    if args.no_history and args.source == "both":
        parser.error("--source both needs the gate to combine the two triggers; drop --no-history")
    model_call = offline_model if args.offline else None

    print(f"--- Step 1/4: {args.source} detects a risk and emits a trigger ---")
    sources = ["component1", "component2"] if args.source == "both" else [args.source]
    triggers = [t for t in (build_trigger_from(s, text=args.text, age=args.age) for s in sources) if t]
    if not triggers:
        print("Component 2 checked the text and found nothing that should start a conversation. No session.")
        return
    for t in triggers:
        print(f"Trigger: {t.source_component}, risk_category={t.risk_category.value}, "
              f"confidence={t.confidence_score}")

    if args.no_history:
        print("\n--- Step 2/4: Component 3 runs the Socratic dialogue (no gate, no history) ---")
        [trigger] = triggers
        logs = [run_session(trigger, respond=cli_respond, model_call=model_call)]
    else:
        db.init_db()
        print("\n--- Step 2/4: Component 3's gate decides; a started session runs the Socratic dialogue ---")
        outcomes = handle_triggers(triggers, cli_respond, TriggerGate(), model_call=model_call)
        print()
        for o in outcomes:
            print(f"Gate: {o['trigger']['source_component']} -> {o['action']}"
                  f"{' (session ' + o['session_id'] + ')' if o['session_id'] else ''}")
        if any(o["action"] == "waited" for o in outcomes):
            print(f"(Speech detections start a conversation when {config.SPEECH_DETECTIONS_TO_START} arrive within "
                  f"{config.SPEECH_COUNT_WINDOW_MINUTES} minutes; the gate counts from the session history.)")
        logs = [o["session"] for o in outcomes if o["session"]]
        if not logs:
            print("No conversation now.")
            return
    log = logs[0]
    intercept = log["turns"][0]
    print(f"\n(INTERCEPT line source: {intercept['source']}"
          f"{', ' + intercept['reason'] if intercept['reason'] else ''})")

    print("\n--- Step 3/4: Component 3 hands a validated structured record to Component 4 ---")
    print(f"EvaluateOutput: {log['record']}")
    print(f"Component 4 input row: {log['component4_row']}")

    print("\n--- Step 4/4: Component 4 generates the parent-facing report ---")
    print("\n" + log["report"])


if __name__ == "__main__":
    main()
