# Integration

This folder is where the 4 components stop being independent and become
one running system. Keep it empty of real logic — it should only ever
*import and call* each component's `src/`, never contain detection or
dialogue logic itself.

## What "integrated" means here

There is no server, no message queue, no separate processes per
component. `end_to_end_pipeline.py` is a single Python script that:

1. Imports each component's module directly (currently the stubs; swap
   for real implementations as each owner finishes)
2. Calls them in sequence, passing plain dicts shaped by the shared
   schemas in `docs/interface-contracts/`
3. Prints the result

That's the entire "deployment" for a laptop demo — `python
integration/end_to_end_pipeline.py` *is* the running software.

## Run it

```bash
pip install -r component3_socratic_educator/requirements.txt
python integration/end_to_end_pipeline.py
```

Component 2 can trigger the session with its real engine on a message
(without `--text` it sends its mock fixture):

```bash
python integration/end_to_end_pipeline.py --source component2 --text "nobody likes you, just leave the group" --age 10
```

The pipeline hands every trigger to **Component 3's trigger gate**
(`handle_triggers()`; `component3_socratic_educator/src/trigger_gate.py`,
ticket 28, ADR 0009), never straight to the controller. The gate decides
whether the trigger starts a conversation now, waits, or merges into another
one:

- a screen detection (Component 1) starts one at once;
- a speech detection (Component 2) starts one on the third within 10 minutes,
  and self-harm and grooming language start one at once. The count restarts
  when a conversation starts. So a single `--source component2` run usually
  waits, and the third run within 10 minutes starts the conversation;
- detections within 30 seconds of a session's start are one conversation. The
  confidences combine as 1 − (1 − c₁)(1 − c₂), the session takes the more
  severe category, and the record's `dialogue_summary` names the detections it
  combined. `--source both` sends the screen and the audio of one video
  together, so they give one session.

The thresholds are named constants in `component3_socratic_educator/src/config.py`.
The controller and the Component 3 → 4 contract are unchanged: the gate hands
the controller one `TriggerPayload` per session.

The gate keeps Component 3's **session history** in the shared database
(`DATABASE_URL`, default `sqlite:///project.db`; `db/comp3.py`): every
trigger's labels and what the gate did with it (started, waited, merged), and
each finished session's record
(`component3_socratic_educator/src/session_history.py`). No line of the
dialogue is stored. A second session for the same child in the same risk
category within `config.REPEAT_WINDOW_DAYS` opens with
`grammar_decoder.REPEAT_OPENER`. Add `--no-history` to skip the gate and the
history: the trigger then starts a session at once, and nothing is read or
written.

`run_session()` runs one session without the gate and stores nothing, so tests
and evidence runs never touch the database.

## Run the automated (non-interactive) version

```bash
pytest integration/integration_tests -v
```

## When to touch this folder

Only once at least two real (non-stub) components exist. Until then, keep
building and testing each component in isolation against its own
`mock_inputs/` — that's the whole point of the interface-contract
approach.
