"""
Assessor latency on the laptop against the analysis plan's budget (ticket 13; plan section 6): an arm is out
if its 95th-percentile latency per reply exceeds 1 second on the owner's laptop.

Runs an assessor arm over train/dev simulated sessions (never the classifier test pool, so no arm runs on test
replies before ticket 19), after one warm-up call that loads the models and is reported apart. Each reply is
timed as its own assessor call (the plan's measure); each whole session is timed too, as EVALUATE calls it.
For the off-the-shelf arm it needs onnxruntime, the downloaded GoEmotions model (python -m
src.off_the_shelf_assessor --download) and LM Studio serving Gemma 3 1B; it refuses to record a run in which
Gemma was unreachable at warm-up. The fine-tuned arm (ticket 14) needs onnxruntime and its model folder
(models/finetuned_arm/, from notebooks/finetuned_arm_colab.ipynb); it times train/dev replies the arm was trained on,
which is fine for latency. Run from component3_socratic_educator/:
    python -m evidence.measure_assessor_latency --arm off-the-shelf|fine-tuned [--limit 24] [--tag x]

Writes evidence/system/assessor_latency_<date>_<arm>[_<tag>]/ with replies.jsonl, sessions.jsonl and
summary.json; never overwrites a recorded run.
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import date
from importlib import metadata
from pathlib import Path

from evidence.run_info import hardware, lm_studio_version
from src import config, model_client
from src.assessor import RulesAssessor
from src.fsm_controller import DialogueState, Turn

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "system"   # latency runs live with the other latency runs (evidence/README.md)
SESSIONS = HERE / "evaluate" / "simulated_children_2026-11-24" / "train_dev_sessions.jsonl"
BUDGET_SECONDS = 1.0   # analysis plan, section 6: p95 latency per reply
ARMS = ("rules", "off-the-shelf", "fine-tuned")
WARM_UP = ("What was going on just before?", "i was watching videos")


def percentile(values, q):
    """Nearest-rank percentile (q in 0-100) of a non-empty list."""
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, -(-q * len(ordered) // 100) - 1))]


def turns_of(session):
    return [Turn(DialogueState[t["state"]], t["system_text"], t["child_response"]) for t in session["turns"]]


def _spread(times):
    return {"median": percentile(times, 50), "p95": percentile(times, 95), "max": max(times)}


def measure(arm, sessions, clock=time.perf_counter):
    """(reply rows, session rows, summary numbers). Each reply is one assess() call on the turn it answers;
    each session is one assess() call on all its turns. The arm's rules stand-ins are counted per reply."""
    replies, whole = [], []
    for s in sessions:
        turns = turns_of(s)
        for index, turn in enumerate(t for t in turns if t.child_response is not None):
            before = getattr(arm, "rules_stand_ins", 0)
            start = clock()
            arm.assess([turn])
            seconds = clock() - start
            replies.append({"session_id": s["session_id"], "reply_index": index, "age_band": s["age_band"],
                            "generator": s["generator"], "seconds": round(seconds, 4),
                            "rules_stand_in": getattr(arm, "rules_stand_ins", 0) - before > 0})
        start = clock()
        result = arm.assess(turns)
        whole.append({"session_id": s["session_id"], "replies": len(result.replies),
                      "seconds": round(clock() - start, 4)})
    per_reply = _spread([r["seconds"] for r in replies])
    summary = {"sessions": len(whole), "replies": len(replies), "seconds_per_reply": per_reply,
               "seconds_per_session": _spread([w["seconds"] for w in whole]),
               "rules_stand_ins": sum(r["rules_stand_in"] for r in replies),
               "budget": {"measure": "p95 seconds per reply", "seconds": BUDGET_SECONDS,
                          "within": per_reply["p95"] <= BUDGET_SECONDS}}
    return replies, whole, summary


def _version(package):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "not installed"


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path, text):
    """Recorded files are written once, byte for byte (evidence/README.md)."""
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        f.write(text)


def prepare_arm(name, model_dir=None):
    """(arm, models, warm_up): the arm called `name` (one of ARMS), loaded by one warm-up call reported apart, and
    the hashes of what it loaded. Exits with "Nothing was recorded" when a model or Gemma is missing."""
    if name == "rules":
        arm, models = RulesAssessor(), {"note": "the rules arm loads no model"}
        warm_up = {"note": "nothing to load"}
    elif name == "fine-tuned":
        from src import finetuned_assessor as fta
        folder = Path(model_dir) if model_dir else fta.MODEL_DIR
        arm = fta.FineTunedAssessor(predict=fta.FineTunedOnnx(folder))
        start = time.perf_counter()
        try:
            arm.predict(*WARM_UP)
        except (FileNotFoundError, ValueError, ImportError) as error:
            sys.exit(f"{error}. Nothing was recorded.")
        warm_up = {"seconds": round(time.perf_counter() - start, 3)}
        if not (folder / "training.json").exists():
            sys.exit(f"{folder} has no training.json, so it is not a finished training run. Nothing was recorded.")
        models = {"fine_tuned": {"folder": folder.name, "file": fta.MODEL_FILE, "sha256": _sha256(folder / fta.MODEL_FILE),
                                 "training_sha256": _sha256(folder / "training.json")}}
    else:
        from src import off_the_shelf_assessor as ots
        arm = ots.OffTheShelfAssessor()
        start = time.perf_counter()
        try:
            arm.judge(*WARM_UP)
        except Exception as error:
            sys.exit(f"Gemma unreachable at warm-up ({error.__class__.__name__}): start LM Studio with "
                     f"{ots.JUDGE_MODEL_ID} loaded. Nothing was recorded.")
        arm.emotions(WARM_UP[1])
        warm_up = {"seconds": round(time.perf_counter() - start, 3)}
        models = {"goemotions": {"repo": ots.MODEL_REPO, "file": ots.MODEL_FILE,
                                 "sha256": _sha256(ots.MODEL_DIR / ots.MODEL_FILE)},
                  "judge": {"model": ots.JUDGE_MODEL_ID, "temperature": 0, "max_tokens": ots.JUDGE_MAX_TOKENS,
                            "prompt_sha256": hashlib.sha256(ots.judge_prompt("{educator}", "{child}").encode()).hexdigest(),
                            "seed": "not recorded (the server takes no seed)"},
                  "cue_floor": {"cues": list(ots.DISTRESS_CUES), "threshold": ots.CUE_THRESHOLD}}
    return arm, models, warm_up


def runtime_info(name):
    """The versions an arm ran with; the local model server only for the off-the-shelf arm, the one that calls it."""
    runtime = {"python": platform.python_version(), "onnxruntime": _version("onnxruntime"),
               "tokenizers": _version("tokenizers")}
    if name == "off-the-shelf":   # its Gemma judge
        runtime.update({"lm_studio_url": model_client.LM_STUDIO_URL, "lm_studio": lm_studio_version(),
                        "local_model_id": config.LOCAL_MODEL_ID})
    return runtime


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--sessions", default=str(SESSIONS))
    ap.add_argument("--limit", type=int, default=24, help="sessions to time (default 24, eight per age band)")
    ap.add_argument("--tag", help="suffix for a second run on the same day")
    ap.add_argument("--model-dir", help="the fine-tuned arm's model folder (default models/finetuned_arm)")
    args = ap.parse_args(argv)
    out = OUT_DIR / f"assessor_latency_{date.today().isoformat()}_{args.arm}{'_' + args.tag if args.tag else ''}"
    if out.exists():
        sys.exit(f"{out.name} already exists: pass --tag. Nothing was recorded.")

    sessions = [json.loads(line) for line in open(args.sessions, encoding="utf-8") if line.strip()]
    if any(s.get("pool") != "train_dev" for s in sessions):
        sys.exit("only train/dev sessions are timed: no arm runs on test replies before ticket 19")
    by_band = {}
    for s in sorted(sessions, key=lambda s: s["session_id"]):
        by_band.setdefault(s["age_band"], []).append(s)
    per_band = max(1, args.limit // max(1, len(by_band)))
    chosen = [s for band in sorted(by_band) for s in by_band[band][:per_band]]

    arm, models, warm_up = prepare_arm(args.arm, args.model_dir)
    replies, whole, summary = measure(arm, chosen)
    record = {"arm": args.arm, "date": date.today().isoformat(), "sessions_file": Path(args.sessions).name,
              "warm_up": warm_up, "models": models, **summary, "runtime": runtime_info(args.arm),
              "hardware": hardware()}
    out.mkdir(parents=True)
    _write(out / "replies.jsonl", "".join(json.dumps(r) + "\n" for r in replies))
    _write(out / "sessions.jsonl", "".join(json.dumps(w) + "\n" for w in whole))
    _write(out / "summary.json", json.dumps(record, indent=2) + "\n")
    p95 = summary["seconds_per_reply"]["p95"]
    print(f"wrote {out}: {summary['replies']} replies in {summary['sessions']} sessions, p95 per reply {p95} s "
          f"(budget {BUDGET_SECONDS} s: {'within' if summary['budget']['within'] else 'OVER'}), "
          f"{summary['rules_stand_ins']} rules stand-ins")


if __name__ == "__main__":
    main()
