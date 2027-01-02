"""
output_study.py

The output study's dialogues (ticket pp2-validation/22; spec stories 11, 39-41): the PP2 draw's 24
output-study scenarios, in every INQUIRE arm (template, control, adapted), in two sets:

    scripted_replay  each scenario's child replies are written once, then replayed unchanged to every arm,
                     so the arms can be compared line by line
    adaptive         a simulated child answers each arm freely; the outcome comes from this set

The arms differ only in INQUIRE's wording (story 11): every arm and both sets open with the scenario's one
opening line, and the controller (move order, end rules, assessor, closing lines) is the same.

    plan      the scenarios (all 24, or --categories), each with its written context, archetype, interest,
              risk level and child model, from the scenario draw and a recorded seed
    openings  the INTERCEPT model writes each scenario's opening line once
    scripts   the child model writes each scenario's replies: it answers the opening line, then a description
              of each Socratic move that every arm shares (the move's guidance in the model arms' prompt), never
              an arm's wording. The real controller asks the moves, so a script has exactly the replies its path
              uses; resumable after a quota stop
    run       one set and arm: each planned dialogue through the real controller, every line kept with what
              the model wrote, its fallback reason and the child's wait, and the session's plan; resumable
    finish    checks that every planned dialogue is there, that every arm and set opened with the scenario's
              line, that each scripted dialogue used its script's replies and that one assessor ran throughout;
              then writes dialogues.jsonl (dialogue-sheets' input) and a manifest with the fallback rate and the
              waits per set and arm

The educator's model runs in-process (C3_MODEL_BACKEND=in_process, ADR 0011), as the PP2 demo runs it; a run
on LM Studio, or with a GGUF missing, is refused, never recorded as template lines. Run from
component3_socratic_educator/:

    python output_study.py plan --draw <scenario_draw.json> --contexts <contexts.json> [--categories a,b]
                                [--arms template,control,adapted] [--trial] [--seed N] [--tag x] [--out <dir>]
    python output_study.py openings --plan <dir>/plan.json
    python output_study.py scripts --plan <dir>/plan.json --generator gemini|gemma --model <id>
                                   --backend colab|aistudio|hf|local [--base-url <url>] [--fold-system] [--limit N]
    python output_study.py run --plan <dir>/plan.json --set scripted_replay --arm template|control|adapted [--limit N]
    python output_study.py run --plan <dir>/plan.json --set adaptive --arm template|control|adapted
                               --generator gemini|gemma --model <id> --backend ... [--fold-system] [--limit N]
    python output_study.py finish --dir <dir>
    python inquire_finetune.py dialogue-sheets --dialogues <dir>/dialogues.jsonl --set scripted_replay|adaptive

Nothing a rater must not see reaches the sheets: dialogue-sheets reads only the turns, so each line's model output
and the session's plan stay in the dialogue records.
"""
import argparse
import dataclasses
import hashlib
import json
import platform
import random
import statistics
import sys
import time
from collections import Counter
from datetime import date, datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Optional

from chat_client import BACKENDS, LOCAL_BASE_URL, base_url_of, runtime
from evidence.run_info import code_state, hardware
from generate_educator_dataset import ARCHETYPES, SCHEMA_FILE, load_templates, make_trigger, session_record
from simulate_children import (BAND_VOICE, CHILD_MAX_TOKENS, CHILD_SEED, CHILD_TEMPERATURE, GENERATORS, REPLY_RULES,
                               SITUATIONS, ChildFailed, ModelError, _append, _finished_sessions, _load_draw,
                               _raw_reply_in, _refuse, _sha256, _spread_gemma, _write, balanced_archetypes,
                               child_responder, draw_session, fold_system, make_ask, record_run, transcript_turns)
from src import config, in_process_runtime
from src import grammar_decoder as gd
from src.fsm_controller import FSMController
from src.model_client import call_local_model
from src.schemas import RiskCategory, _validate_against_schema

HERE = Path(__file__).resolve().parent
PLAN_SEED = 20261230
SETS = ("scripted_replay", "adaptive")
OUTPUT_STUDY_ROLE = "output_study"
CHILD_PREFIX = "OS"


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _load_plan(path):
    """(plan, its folder)."""
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")), path.parent


def _load_contexts(path, scenario_ids, command):
    contexts = json.loads(Path(path).read_text(encoding="utf-8"))
    if contexts.get("dataset") != "inquire-pp2" or "contexts" not in contexts:
        _refuse(f"{Path(path).name} is not a PP2 contexts file", ["pass the drafts' contexts.json"], command)
    missing = [sid for sid in scenario_ids if not (contexts["contexts"].get(sid) or "").strip()]
    if missing:
        _refuse("scenarios without a written context", missing, command)
    return contexts["contexts"]


def _choice_list(text, allowed, label):
    """A comma-separated list of names from `allowed`, in `allowed`'s order; an unknown name is refused."""
    names = [n.strip() for n in text.split(",") if n.strip()]
    unknown = [n for n in names if n not in allowed]
    if unknown:
        _refuse(f"unknown {label}", [f"{n}: not one of {', '.join(allowed)}" for n in unknown], "plan")
    return [a for a in allowed if a in names]


# ---------------------------------------------------------------- plan
def plan_children(draw, contexts, categories, rng):
    """One child per output-study scenario in `categories`: archetypes balanced within each band, Gemma about
    1 in 5 per band, and the interest, risk level, confidence and time drawn as for ticket 06's children."""
    start = datetime(2026, 12, 1, tzinfo=timezone.utc)
    children, number = [], 0
    for band in config.AGE_BANDS:
        scenarios = sorted((s for s in draw["scenarios"] if s["role"] == OUTPUT_STUDY_ROLE
                            and s["age_band"] == band and s["risk_category"] in categories),
                           key=lambda s: s["scenario_id"])
        group = []
        for scenario, archetype in zip(scenarios, balanced_archetypes(len(scenarios), rng)):
            number += 1
            group.append({"child_id": f"{CHILD_PREFIX}{number:03d}", "scenario_id": scenario["scenario_id"],
                          "age_band": band, "risk_category": scenario["risk_category"],
                          "context": contexts[scenario["scenario_id"]], "archetype": archetype,
                          **draw_session(rng, start)})
        _spread_gemma(group, rng)
        children += group
    return children


def cmd_plan(args):
    name = f"output_study_{date.today().isoformat()}" + (f"_{args.tag}" if args.tag else "")
    out = Path(args.out or HERE / "evidence" / "inquire" / name)
    if (out / "plan.json").exists():
        _refuse(f"{out} already holds a plan", ["pass --tag or a new --out; a recorded plan is never redrawn"], "plan")
    draw = _load_draw(args.draw, "plan")
    known = sorted({s["risk_category"] for s in draw["scenarios"]})
    categories = _choice_list(args.categories, known, "risk category") if args.categories else known
    arms = _choice_list(args.arms, config.INQUIRE_ARMS, "arm") if args.arms else list(config.INQUIRE_ARMS)
    held_out = [s["scenario_id"] for s in draw["scenarios"] if s["role"] == OUTPUT_STUDY_ROLE]
    contexts = _load_contexts(args.contexts, held_out, "plan")
    children = plan_children(draw, contexts, categories, random.Random(args.seed))
    plan = {
        "dataset": "pp2-output-study",
        "evidence": not args.trial,
        "seed": args.seed,
        "draw": {"file": Path(args.draw).name, "sha256": _sha256(args.draw), "seed": draw["seed"]},
        "contexts": {"file": Path(args.contexts).name, "sha256": _sha256(args.contexts)},
        "categories": sorted(categories),
        "arms": arms,
        "sets": list(SETS),
        "rule": "one child per output-study scenario, the same child in both sets and every arm; archetypes balanced "
                "within each band; about 1 in 5 children per band to Gemma, taken in turn from each archetype; "
                "drawn before any opening line, script or dialogue exists",
        "children": children,
    }
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "plan.json", json.dumps(plan, ensure_ascii=False, indent=2) + "\n")
    print(f"wrote {out / 'plan.json'}: {len(children)} scenarios x {len(SETS)} sets x {len(plan['arms'])} arms, "
          f"seed {args.seed}")


# ---------------------------------------------------------------- the educator's model
class ModelCall:
    """The educator's model call, keeping its last error. The generator turns any error into a fallback line, so
    without this an unreachable model would look like a run of template lines."""

    def __init__(self, call=None):
        self.call, self.error = call or call_local_model, None

    def __call__(self, prompt, **request):
        try:
            return self.call(prompt, **request)
        except Exception as error:
            self.error = f"{type(error).__name__}: {error}"
            raise


def _file_sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare_educator(model_ids, model_call, command):
    """Checks the runtime and each model's GGUF, records them with the GGUF's SHA-256, and loads each model before
    any line is timed, so no wait includes a load. A model call passed in (the tests) has none of this, and the
    template arm calls no model."""
    if not model_ids:
        return {"backend": "not used: no model is called", "models": {}}
    if model_call is not None:
        return {"backend": "a model call passed in, not a model", "models": {m: "not recorded" for m in model_ids}}
    backend = config.model_backend()
    if backend != "in_process":
        _refuse(f"the model backend is {backend}", ["the output study runs in-process: set C3_MODEL_BACKEND=in_process"],
                command)
    models = {}
    for model_id in model_ids:
        try:
            path = in_process_runtime.gguf_path(model_id)
        except in_process_runtime.ModelUnavailable as error:
            _refuse(f"no GGUF for {model_id}", [str(error)], command)
        models[model_id] = {"gguf": str(path), "bytes": path.stat().st_size, "sha256": _file_sha256(path)}
        try:
            in_process_runtime.RUNTIME.chat("Say hello.", model_id, 8, 0, None)   # the load, timed apart
        except Exception as error:
            _refuse(f"{model_id} could not be loaded", [f"{type(error).__name__}: {error}"], command)
    try:
        import llama_cpp
        version, gpu = metadata.version("llama-cpp-python"), bool(llama_cpp.llama_supports_gpu_offload())
    except Exception:   # no llama-cpp-python: the first model call refuses the run anyway
        version, gpu = "not recorded", "not recorded"
    return {"backend": backend, "models": models,
            "runtime": {"python": platform.python_version(), "platform": platform.platform(),
                        "llama_cpp_python": version, "gpu_offload_supported": gpu,
                        "n_ctx": config.IN_PROCESS_CONTEXT, "n_gpu_layers": config.IN_PROCESS_GPU_LAYERS},
            "hardware": hardware(), "code": code_state(HERE)}


def timed(generate, *args, **kwargs):
    """A line from the generator, as recorded: its text, source, fallback reason and model output, plus the
    seconds the child waited for it, model call included."""
    start = time.perf_counter()
    line = generate(*args, **kwargs)
    return line, {**dataclasses.asdict(line), "seconds": round(time.perf_counter() - start, 3)}


# ---------------------------------------------------------------- openings
def cmd_openings(args, model_call=None):
    plan, folder = _load_plan(args.plan)
    path = folder / "openings.json"
    if path.exists():
        _refuse(f"{path} exists", ["recorded opening lines are never rewritten"], "openings")
    record = {"plan": {"file": "plan.json", "sha256": _sha256(args.plan)}, "model": config.LOCAL_MODEL_ID,
              "educator": prepare_educator([config.LOCAL_MODEL_ID], model_call, "openings"),
              "settings": {"temperature": config.INTERCEPT_TEMPERATURE, "max_tokens": gd.INTERCEPT_MAX_TOKENS,
                           "schema": gd.INTERCEPT_SCHEMA, "prompt": gd.INTERCEPT_PROMPT,
                           "seed": "not set: each scenario's line is generated once, then every arm and set reuses it"},
              "started": _now()}
    call = ModelCall(model_call)
    generator = gd.GrammarConstrainedGenerator(model_call=call)
    lines = {}
    for child in plan["children"]:
        line, lines[child["scenario_id"]] = timed(generator.generate_with_source, "INTERCEPT",
                                                  RiskCategory(child["risk_category"]))
        if line.reason == "model_unreachable":
            _refuse("the INTERCEPT model could not be reached", [f"{child['scenario_id']}: {call.error}"], "openings")
    record.update(finished=_now(), load_seconds=dict(in_process_runtime.RUNTIME.load_seconds), openings=lines)
    _write(path, json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    sources = ", ".join(f"{k} {v}" for k, v in sorted(Counter(v["source"] for v in lines.values()).items()))
    print(f"wrote {path}: {len(lines)} opening lines ({sources})")


# ---------------------------------------------------------------- the child
# How a script's child sees each Socratic move after the opening line: described, never worded by an arm.
DESCRIPTION_NOTE = ("After its first message, the assistant's messages are shown in square brackets as a description "
                    "of what it says, not in its own words; reply as you would to a message like that. ")
ASKED = ("INTERCEPT", "INQUIRE")   # the states whose line the child answers
TEMPLATE_LINES = "the template lines"


def child_prompt(child, described=False):
    """Who the child model plays: ticket 06's child (band voice, interest, archetype, what the app noticed) in the
    scenario's written context; `described` adds how a script's child sees the Socratic moves."""
    voice, words = BAND_VOICE[child["age_band"]]
    return (f"{voice} You like {child['interest']}. A safety app noticed {SITUATIONS[child['risk_category']]} on "
            f"your screen, and a friendly assistant is now chatting with you about it. What happened, for you to "
            f"imagine and never to quote: {child['context']} You are {ARCHETYPES[child['archetype']][0]}. "
            + (DESCRIPTION_NOTE if described else "") + REPLY_RULES.format(words=words))


# What a script's child is told each Socratic move asks: the move's aim in plain words, by band where the move
# differs (ticket 27), and never an arm's wording, an option or a safer action, so a script's plan is the child's
# own (owner, 30 Dec 2026: what happened, what could happen next, what else you could do, the easier form).
MOVE_DESCRIPTIONS = {
    "clarify": {band: "It asks what you were doing just before it came up." for band in config.AGE_BANDS},
    "consequences": {"8-10": "It asks how it was for you when it came up.",
                     "11-13": "It asks what could happen next if this kept happening.",
                     "14-15": "It asks how this could affect you or other people later on."},
    "alternatives": {band: "It asks what you could do if it happens again." for band in config.AGE_BANDS},
}
EASIER_DESCRIPTION = " You said you don't know, so it asks the same thing again in an easier, shorter way."


def move_description(move, age_band, easier):
    """A Socratic move as every arm shares it, in square brackets."""
    return f"[{MOVE_DESCRIPTIONS[move][age_band]}{EASIER_DESCRIPTION if easier else ''}]"


class MoveDescriptionGenerator:
    """The educator while a script is written: the scenario's opening line, then each move's description."""

    def __init__(self, opening):
        self.opening = opening

    def generate_with_source(self, state, risk_category, **request):
        if state == "INTERCEPT":
            return self.opening
        return gd.GeneratedLine(move_description(request["move"], request["age_band"], request["easier"]),
                                "description")


def _opening_line(opening):
    return gd.GeneratedLine(opening["text"], opening["source"], opening["reason"], opening["model_output"])


def _load_openings(folder, command):
    path = folder / "openings.json"
    if not path.exists():
        _refuse("there are no opening lines yet", ["run openings first"], command)
    return json.loads(path.read_text(encoding="utf-8"))["openings"]


def _trigger(child, session_id, templates):
    return make_trigger({**child, "session_id": session_id}, templates)


def _asked(turns):
    """The saved turns whose line the child was asked to answer."""
    return [t for t in turns if t["state"] in ASKED]


def _path(turns):
    """The way the controller went: each asked line's state, move and easier form."""
    return [{"state": t["state"], "move": t["move"], "easier": t["easier"]} for t in _asked(turns)]


class RunRefused(RuntimeError):
    """Rerunning cannot help (the educator's model is gone, or a script no longer fits): the run stops and is
    refused after its record is written."""


@dataclasses.dataclass
class Progress:
    written: int = 0
    failed: list = dataclasses.field(default_factory=list)
    stopped: Optional[str] = None
    refused: bool = False


def _child_runs(todo, simulate, path):
    """Each child through `simulate`, appending its row as soon as it is done. A model error (a quota) stops the
    run, and the same command resumes it; a child with no usable reply is skipped for now; RunRefused stops it."""
    progress = Progress()
    for child in todo:
        try:
            row = simulate(child)
        except (ModelError, RunRefused) as error:
            progress.stopped, progress.refused = f"{child['scenario_id']}: {error}", isinstance(error, RunRefused)
            break
        except ChildFailed as error:
            progress.failed.append(f"{child['scenario_id']}: {error}")
            continue
        _append(path, row)
        progress.written += 1
    return progress


def _child_model(args, ask, command):
    """The child model (`ask` in tests), with the system prompt folded in when the model has no system role."""
    if args.base_url and args.backend != "local":
        _refuse("--base-url is only for --backend local", ["colab, aistudio and hf have fixed addresses"], command)
    ask = ask or make_ask(args.backend, args.model, args.base_url or LOCAL_BASE_URL)
    return ask, ((lambda chat: ask(fold_system(chat))) if args.fold_system else ask)


def _child_settings(args, ask):
    served = getattr(ask, "served", None)
    return {"generator": args.generator, "model": args.model,
            "served_models": sorted(served) if served else "not recorded", "backend": args.backend,
            "base_url": base_url_of(args.backend, args.base_url),
            "settings": {"temperature": CHILD_TEMPERATURE, "max_tokens": CHILD_MAX_TOKENS},
            "child_seed": CHILD_SEED, "fold_system": args.fold_system, "child_runtime": runtime()}


def _report(name, progress, left, command):
    if progress.refused:
        _refuse(f"stopped at {progress.stopped}", ["finished rows are kept; fix the cause, then rerun to resume"],
                command)
    print(f"{name}: wrote {progress.written}; {left} still to do")
    for line in progress.failed:
        print(f"  no usable reply, try again later: {line}")
    if progress.stopped:
        print(f"  stopped at {progress.stopped}\n  finished rows are kept: rerun the same command to resume")


# ---------------------------------------------------------------- scripts
def write_script(child, send, model_id, opening, templates):
    """One scenario's script: the real controller, with the move descriptions as its lines, and the child model
    answering each one."""
    respond = child_responder(child_prompt(child, described=True), send)
    controller = FSMController(generator=MoveDescriptionGenerator(opening))
    _, transcript = controller.run(_trigger(child, f"SCRIPT-{child['scenario_id']}", templates), respond,
                                   age_band=child["age_band"])
    turns = transcript_turns(transcript)
    return {"scenario_id": child["scenario_id"], "child_id": child["child_id"], "generator": child["generator"],
            "model_id": model_id, "child_prompt": child_prompt(child, described=True),
            "replies": [t["child_response"] for t in _asked(turns)], "path": _path(turns),
            "child_outputs": respond.outputs, "turns": turns}


def cmd_scripts(args, ask=None):
    plan, folder = _load_plan(args.plan)
    openings = _load_openings(folder, "scripts")
    path = folder / "scripts.jsonl"
    done = {s["scenario_id"] for s in _finished_sessions(path)}
    pending = [c for c in plan["children"] if c["generator"] == args.generator and c["scenario_id"] not in done]
    ask, send = _child_model(args, ask, "scripts")
    templates, started = load_templates(), _now()
    progress = _child_runs(
        pending[:args.limit],
        lambda c: write_script(c, send, args.model, _opening_line(openings[c["scenario_id"]]), templates), path)
    record_run(folder / f"run_scripts_{args.generator}.json", {
        **_child_settings(args, ask), "assessor": config.DEFAULT_ASSESSOR,
        "move_descriptions": "the opening line, then move_description(move, band, easier) for each INQUIRE line",
        "started": started, "finished": _now(), "scripts_written": progress.written,
        "children_without_a_usable_reply": progress.failed, "stopped_by": progress.stopped})
    _report(f"{args.generator} scripts", progress, len(pending) - progress.written, "scripts")


# ---------------------------------------------------------------- run
SET_CODES = {"scripted_replay": "SR", "adaptive": "AD"}


def arm_model(arm):
    """The model ID that words the arm's INQUIRE lines, or None for the template arm."""
    return config.INQUIRE_MODEL_IDS.get(arm)


class ArmGenerator:
    """The educator in one dialogue: the scenario's opening line, shared by every arm and set, then the arm's
    INQUIRE lines. `lines` keeps each line the child was asked with what the model wrote and the child's wait (the
    opening's, from when it was written)."""

    def __init__(self, arm, call, opening):
        self.call, self.inquire = call, gd.GrammarConstrainedGenerator(model_call=call, inquire_arm=arm)
        self.opening, self.lines = _opening_line(opening), [{"state": "INTERCEPT", **opening}]

    def generate_with_source(self, state, risk_category, **request):
        if state == "INTERCEPT":
            return self.opening
        line, record = timed(self.inquire.generate_with_source, state, risk_category, **request)
        if line.reason == "model_unreachable":
            raise RunRefused(f"the arm's model could not be reached: {self.call.error}")
        self.lines.append({"state": state, **record})
        return line


@dataclasses.dataclass
class Educator:
    """One arm's educator for a run: the INQUIRE arm, its model call and the mock triggers' fields."""
    arm: str
    call: ModelCall
    templates: dict

    def dialogue(self, child, dialogue_set, opening, respond):
        """One dialogue through the real controller, as dialogue-sheets reads it (ticket 11), plus what no sheet
        shows: each line's record, the session's plan and the Component 4 record."""
        generator = ArmGenerator(self.arm, self.call, opening)
        dialogue_id = f"{SET_CODES[dialogue_set]}-{self.arm}-{child['scenario_id']}"
        start = time.perf_counter()
        out, transcript = FSMController(generator=generator).run(_trigger(child, dialogue_id, self.templates),
                                                                 respond, age_band=child["age_band"])
        return {"dialogue_id": dialogue_id, "set": dialogue_set, "arm": self.arm,
                **{k: child[k] for k in ("scenario_id", "age_band", "risk_category", "child_id", "archetype",
                                         "generator", "risk_level", "confidence_score")},
                "turns": transcript_turns(transcript), "lines": generator.lines,
                "plan": dataclasses.asdict(transcript.plan), "seconds": round(time.perf_counter() - start, 3),
                "record": session_record(out, child["timestamp"])}


def replay_dialogue(educator, child, opening, script):
    """A scripted-replay dialogue: the script's replies in order, whatever the arm says. The controller must walk
    the script's path and use every reply; otherwise the script was written under another controller."""
    replies = iter(script["replies"])

    def respond(_line):
        reply = next(replies, None)
        if reply is None:
            raise RunRefused("the controller asked more lines than the script has replies; write the scripts again")
        return reply

    dialogue = educator.dialogue(child, "scripted_replay", opening, respond)
    left = list(replies)
    if left:
        raise RunRefused(f"{len(left)} replies left over; write the scripts again")
    if _path(dialogue["turns"]) != script["path"]:
        raise RunRefused("the controller took another path than the script's; write the scripts again")
    return dialogue


def adaptive_dialogue(educator, child, opening, send, model_id):
    """An adaptive dialogue: the child model answers each of the arm's lines as it comes."""
    respond = child_responder(child_prompt(child), send)
    dialogue = educator.dialogue(child, "adaptive", opening, respond)
    return {**dialogue, "child_model": model_id, "child_prompt": child_prompt(child), "child_outputs": respond.outputs}


def inquire_settings(arm):
    if arm_model(arm) is None:
        return f"none: {TEMPLATE_LINES}"
    return {"temperature": config.INQUIRE_TEMPERATURE, "max_tokens": gd.INQUIRE_MAX_TOKENS,
            "schema": gd.INQUIRE_SCHEMA, "seed": "none needed: greedy decoding",
            "prompt": {"template": gd.INQUIRE_PROMPT, "guide": gd.INQUIRE_GUIDE, "easier": gd.INQUIRE_EASIER,
                       "fence": gd.CONVERSATION_FENCE}}


def cmd_run(args, ask=None, model_call=None):
    plan, folder = _load_plan(args.plan)
    if args.arm not in plan["arms"]:
        _refuse(f"the arm {args.arm} is not in the plan", [f"the plan's arms: {', '.join(plan['arms'])}"], "run")
    openings = _load_openings(folder, "run")
    model_ids = [arm_model(args.arm)] if arm_model(args.arm) else []
    record = prepare_educator(model_ids, model_call, "run")
    educator = Educator(args.arm, ModelCall(model_call), load_templates())
    path = folder / f"dialogues_{args.set}_{args.arm}.jsonl"
    done = {d["scenario_id"] for d in _finished_sessions(path)}
    started = _now()
    if args.set == "scripted_replay":
        scripts = {s["scenario_id"]: s for s in _finished_sessions(folder / "scripts.jsonl")}
        missing = [c["scenario_id"] for c in plan["children"] if c["scenario_id"] not in scripts]
        if missing:
            _refuse("scenarios without a script", [*missing, "run scripts for each generator first"], "run")
        mine, child_settings, record_path = plan["children"], {}, folder / f"run_scripted_replay_{args.arm}.json"

        def simulate(c):
            return replay_dialogue(educator, c, openings[c["scenario_id"]], scripts[c["scenario_id"]])
    else:
        if not (args.generator and args.model and args.backend):
            _refuse("the adaptive set needs the child model", ["pass --generator, --model and --backend"], "run")
        ask, send = _child_model(args, ask, "run")
        mine = [c for c in plan["children"] if c["generator"] == args.generator]
        child_settings = {"child": _child_settings(args, ask)}
        record_path = folder / f"run_adaptive_{args.arm}_{args.generator}.json"

        def simulate(c):
            return adaptive_dialogue(educator, c, openings[c["scenario_id"]], send, args.model)
    pending = [c for c in mine if c["scenario_id"] not in done]
    progress = _child_runs(pending[:args.limit], simulate, path)
    record_run(record_path, {
        "set": args.set, "arm": args.arm, "model": model_ids[0] if model_ids else f"none: {TEMPLATE_LINES}",
        "educator": record, "settings": inquire_settings(args.arm), "assessor": config.DEFAULT_ASSESSOR,
        "opening_lines": "openings.json, shared by every arm and set", **child_settings, "started": started,
        "finished": _now(), "load_seconds": dict(in_process_runtime.RUNTIME.load_seconds),
        "dialogues_written": progress.written, "stopped_by": progress.stopped})
    _report(f"{args.set} {args.arm}", progress, len(pending) - progress.written, "run")


# ---------------------------------------------------------------- finish
def percentile(values, q):
    """Nearest-rank percentile (q in 0-100) of a non-empty list, as evidence/check_in_process.py reports latency."""
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, -(-q * len(ordered) // 100) - 1))]


def waits(lines):
    """The child's wait for each line, in seconds: median, 95th percentile and longest."""
    seconds = [line["seconds"] for line in lines]
    if not seconds:
        return {"lines": 0}
    return {"lines": len(seconds), "median": round(statistics.median(seconds), 3), "p95": percentile(seconds, 95),
            "max": max(seconds)}


def fallback(lines, arm):
    """How many of a model arm's lines the live checks replaced with the template line, and why."""
    if arm_model(arm) is None:
        return f"not applicable: {TEMPLATE_LINES}"
    replaced = [line for line in lines if line["source"] == "fallback"]
    return {"lines": len(lines), "fallback": len(replaced),
            "rate": round(len(replaced) / len(lines), 3) if lines else None,
            "reasons": dict(sorted(Counter(line["reason"] for line in replaced).items()))}


def check_dialogues(folder, plan, openings, scripts):
    """Every planned dialogue, refused while one is missing, and the problems that would break the comparison."""
    dialogues, problems = {}, []
    for dialogue_set in SETS:
        for arm in plan["arms"]:
            for d in _finished_sessions(folder / f"dialogues_{dialogue_set}_{arm}.jsonl"):
                if d["dialogue_id"] in dialogues:
                    problems.append(f"{d['dialogue_id']}: appears twice")
                dialogues[d["dialogue_id"]] = d
    planned = [f"{SET_CODES[s]}-{arm}-{c['scenario_id']}" for s in SETS for arm in plan["arms"] for c in plan["children"]]
    missing = [i for i in planned if i not in dialogues]
    if missing:
        _refuse(f"{len(missing)} planned dialogues are missing",
                [", ".join(missing[:12]) + (" ..." if len(missing) > 12 else ""), "run each set and arm first"],
                "finish")
    problems += [f"{i}: not in the plan" for i in dialogues if i not in planned]
    for i, d in dialogues.items():
        if d["turns"][0]["system_text"] != openings[d["scenario_id"]]["text"]:
            problems.append(f"{i}: the opening line differs from the scenario's")
        if d["set"] == "scripted_replay" and [t["child_response"] for t in _asked(d["turns"])] != scripts[d["scenario_id"]]["replies"]:
            problems.append(f"{i}: the child's replies differ from its script")
        if any(line["reason"] == "model_unreachable" for line in d["lines"]):
            problems.append(f"{i}: a line fell back because the model could not be reached")
        try:
            _validate_against_schema(d["record"], SCHEMA_FILE)
        except Exception as error:
            problems.append(f"{i}: record breaks the contract: {str(error)[:120]}")
        if _raw_reply_in(d):
            problems.append(f"{i}: the Component 4 record holds a raw child reply")
    return [dialogues[i] for i in sorted(dialogues)], problems


def _per_set_and_arm(plan, dialogues, summary):
    return {s: {arm: summary([d for d in dialogues if (d["set"], d["arm"]) == (s, arm)], arm) for arm in plan["arms"]}
            for s in SETS}


def _inquire_lines(group):
    return [line for d in group for line in d["lines"] if line["state"] == "INQUIRE"]


def cmd_finish(args):
    folder = Path(args.dir)
    if (folder / "manifest.json").exists():
        _refuse(f"{folder} is already finished", ["finished dialogues are never rewritten"], "finish")
    plan, _ = _load_plan(folder / "plan.json")
    openings = _load_openings(folder, "finish")
    scripts = {s["scenario_id"]: s for s in _finished_sessions(folder / "scripts.jsonl")}
    dialogues, problems = check_dialogues(folder, plan, openings, scripts)
    runs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("run_*.json"))}
    assessors = sorted({r["assessor"] for run in runs.values() for r in [run, *run.get("earlier_runs", [])]})
    if len(assessors) > 1:
        problems.append(f"the runs used different assessors: {', '.join(assessors)}")
    if problems:
        _refuse("the dialogues do not pass the checks", problems, "finish")

    path = folder / "dialogues.jsonl"
    _write(path, "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in dialogues))
    opening_lines = list(openings.values())
    manifest = {
        "dataset": "pp2-output-study",
        "evidence": plan["evidence"],
        "plan": {"file": "plan.json", "sha256": _sha256(folder / "plan.json"),
                 **{k: plan[k] for k in ("seed", "draw", "contexts", "categories", "arms", "sets")}},
        "outputs": {path.name: _sha256(path)},
        "counts": _per_set_and_arm(plan, dialogues, lambda group, arm: len(group)),
        "openings": {"sources": dict(sorted(Counter(o["source"] for o in opening_lines).items())),
                     "fallback_reasons": dict(sorted(Counter(o["reason"] for o in opening_lines if o["reason"]).items())),
                     "seconds": waits(opening_lines)},
        "fallback": _per_set_and_arm(plan, dialogues, lambda group, arm: fallback(_inquire_lines(group), arm)),
        "seconds": _per_set_and_arm(plan, dialogues, lambda group, arm: waits(_inquire_lines(group))),
        "assessor": assessors[0],
        "runs": runs,
        "checks": {"dialogues_missing": 0, "opening_lines_differing": 0, "scripted_replies_differing": 0,
                   "lines_without_a_reachable_model": 0, "records_failing_the_contract": 0,
                   "records_holding_a_raw_reply": 0},
        "limitations": [*([] if plan["evidence"] else ["a trial run: not evidence"]),
                        "every child reply is simulated by a language model, not written by a child",
                        "scripted replies answer a description of each Socratic move, so they can fit an arm's own wording "
                        "less closely than adaptive replies do",
                        "each scenario's opening line is written once and shared, so INTERCEPT's variation between "
                        "sessions is not sampled",
                        "waits are measured on the machine in each run's educator record; the latency budget is "
                        "judged on ticket 21's measurement"],
    }
    _write(folder / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"wrote {path} ({len(dialogues)} dialogues) and manifest.json")
    for dialogue_set in SETS:
        for arm in plan["arms"]:
            rate = manifest["fallback"][dialogue_set][arm]
            print(f"  {dialogue_set} {arm}: fallback {rate if isinstance(rate, str) else rate['rate']}, "
                  f"p95 wait {manifest['seconds'][dialogue_set][arm].get('p95')} s")


# ---------------------------------------------------------------- cli
def build_parser():
    ap = argparse.ArgumentParser(description="The output study's dialogues (plan, openings, scripts, run, finish).")
    sub = ap.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="draw each output-study scenario's child")
    plan.add_argument("--draw", required=True, help="the scenario_draw.json from inquire_finetune.py pp2-draw")
    plan.add_argument("--contexts", required=True, help="the drafts' contexts.json (one context per scenario)")
    plan.add_argument("--categories", help="comma-separated risk categories (default: all eight)")
    plan.add_argument("--arms", help="comma-separated INQUIRE arms (default: template,control,adapted)")
    plan.add_argument("--trial", action="store_true", help="a dry run: recorded as not evidence")
    plan.add_argument("--seed", type=int, default=PLAN_SEED)
    plan.add_argument("--tag", help="added to the default folder name")
    plan.add_argument("--out", help="default: evidence/inquire/output_study_<date>[_<tag>]")
    plan.set_defaults(func=cmd_plan)
    openings = sub.add_parser("openings", help="the INTERCEPT model writes each scenario's opening line once")
    openings.add_argument("--plan", required=True, help="the plan.json written by plan")
    openings.set_defaults(func=cmd_openings)
    scripts = sub.add_parser("scripts", help="the child model writes each scenario's replies (resumable)")
    scripts.add_argument("--plan", required=True, help="the plan.json written by plan")
    _child_arguments(scripts, required=True)
    scripts.add_argument("--limit", type=int, help="at most this many children (a quota chunk)")
    scripts.set_defaults(func=cmd_scripts)
    run = sub.add_parser("run", help="one set and arm through the real controller (resumable)")
    run.add_argument("--plan", required=True, help="the plan.json written by plan")
    run.add_argument("--set", required=True, choices=SETS)
    run.add_argument("--arm", required=True, choices=config.INQUIRE_ARMS)
    run.add_argument("--limit", type=int, help="at most this many dialogues")
    _child_arguments(run, required=False)   # the adaptive set's child model
    run.set_defaults(func=cmd_run)
    finish = sub.add_parser("finish", help="check every dialogue; write dialogues.jsonl and a manifest")
    finish.add_argument("--dir", required=True, help="the folder holding plan.json and the runs")
    finish.set_defaults(func=cmd_finish)
    return ap


def _child_arguments(parser, required):
    parser.add_argument("--generator", required=required, choices=GENERATORS)
    parser.add_argument("--model", required=required, help="the model id as the backend names it: ticket 06's children were "
                                                         "google/gemini-3.8-flash (colab) and google/gemma-3-27b-it (hf)")
    parser.add_argument("--backend", required=required, choices=BACKENDS,
                        help="aistudio: GEMINI_API_KEY; hf: HF_TOKEN; local: an OpenAI-compatible server")
    parser.add_argument("--base-url", help=f"the local server's address (default {LOCAL_BASE_URL})")
    parser.add_argument("--fold-system", action="store_true",
                        help="send the child's prompt in the first user message (models with no system role)")


def main(argv=None, ask=None, model_call=None):
    """`ask` (messages -> text) replaces the child model, and `model_call` the educator's model (prompt and request
    options -> (text, seconds)); tests pass fakes."""
    args = build_parser().parse_args(argv)
    injected = {"openings": {"model_call": model_call}, "scripts": {"ask": ask},
                "run": {"ask": ask, "model_call": model_call}}
    args.func(args, **injected.get(args.command, {}))


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    main()
