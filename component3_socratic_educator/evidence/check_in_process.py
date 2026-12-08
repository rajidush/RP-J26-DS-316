"""
The in-process runtime on the laptop (ticket 16, ADR 0011): load time, call time and grammar compliance.

Loads each configured GGUF inside this process with llama-cpp-python (timing the load), then generates real
lines through the controller's own generator (grammar_decoder.GrammarConstrainedGenerator) with the in-process
backend: INTERCEPT twice per risk category, and INQUIRE for the control and adapted arms on every move, age
band and form, answering two child replies. Each line records whether the model's line was used or, if not,
the fallback reason; "invalid_json" or "grammar" would mean decoding let through something the controller
grammar refuses. Needs llama-cpp-python and the GGUFs (config.GGUF_FILES); refuses to record a run in which
a model could not load. This is the setup check; ticket 21 reruns the full PP1 evidence in-process.
Run from component3_socratic_educator/:
    python -m evidence.check_in_process [--tag x]

Writes evidence/system/in_process_check_<date>[_<tag>]/ with lines.jsonl and summary.json; never overwrites.
"""
import argparse
import json
import os
import platform
import sys
import time
from collections import Counter
from datetime import date
from importlib import metadata
from pathlib import Path

os.environ["C3_MODEL_BACKEND"] = "in_process"   # before the controller's modules read it

from evidence.run_info import hardware  # noqa: E402
from src import config, in_process_runtime  # noqa: E402
from src.grammar_decoder import INQUIRE_TEMPLATES, GrammarConstrainedGenerator  # noqa: E402
from src.schemas import RiskCategory  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "system"
CHILD_REPLIES = ("idk", "I was just playing a game with my friends")


def percentile(values, q):
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, -(-q * len(ordered) // 100) - 1))]


def _write(path, text):
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        f.write(text)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--tag", help="suffix for a second run on the same day")
    args = ap.parse_args(argv)
    out = OUT_DIR / f"in_process_check_{date.today().isoformat()}{'_' + args.tag if args.tag else ''}"
    if out.exists():
        sys.exit(f"{out.name} already exists: pass --tag. Nothing was recorded.")

    runtime = in_process_runtime.RUNTIME
    for model_id in config.GGUF_FILES:
        try:
            runtime.chat("Say hello.", model_id, 8, 0, None)   # loads the GGUF; the load is timed
        except in_process_runtime.ModelUnavailable as error:
            sys.exit(f"{model_id} could not load in-process ({error}). Nothing was recorded.")

    rows = []

    def record(kind, arm, setting, line, seconds):
        rows.append({"kind": kind, "arm": arm, **setting, "text": line.text, "source": line.source,
                     "reason": line.reason, "model_output": line.model_output, "seconds": round(seconds, 3)})

    intercept = GrammarConstrainedGenerator()
    for category in RiskCategory:
        for attempt in range(2):
            start = time.perf_counter()
            line = intercept.generate_with_source("INTERCEPT", category)
            record("INTERCEPT", "model", {"risk_category": category.value, "attempt": attempt}, line,
                   time.perf_counter() - start)
    for arm in ("control", "adapted"):
        generator = GrammarConstrainedGenerator(inquire_arm=arm)
        for move in config.SOCRATIC_MOVES:
            for band in config.AGE_BANDS:
                for easier in (False, True):
                    previous = INQUIRE_TEMPLATES[move][band][0]
                    for child in CHILD_REPLIES:
                        start = time.perf_counter()
                        line = generator.generate_with_source("INQUIRE", RiskCategory.VIOLENCE, move=move,
                                                              age_band=band, easier=easier, child_reply=child,
                                                              previous_line=previous)
                        record("INQUIRE", arm, {"move": move, "age_band": band, "easier": easier,
                                                "child_reply": child}, line, time.perf_counter() - start)

    def tally(selected):
        seconds = [r["seconds"] for r in selected]
        return {"lines": len(selected), "model_lines_used": sum(r["source"] == "model" for r in selected),
                "fallback_reasons": dict(Counter(r["reason"] for r in selected if r["source"] != "model")),
                "seconds": {"median": percentile(seconds, 50), "p95": percentile(seconds, 95), "max": max(seconds)}}

    try:
        import llama_cpp
        gpu = bool(llama_cpp.llama_supports_gpu_offload())
    except Exception:
        gpu = "not recorded"
    summary = {
        "date": date.today().isoformat(), "backend": "in_process",
        "models": {m: {"gguf": str(in_process_runtime.gguf_path(m)), "load_seconds": runtime.load_seconds.get(m)}
                   for m in config.GGUF_FILES},
        "settings": {"n_ctx": config.IN_PROCESS_CONTEXT, "n_gpu_layers": config.IN_PROCESS_GPU_LAYERS,
                     "gpu_offload_supported": gpu, "intercept_temperature": config.INTERCEPT_TEMPERATURE,
                     "inquire_temperature": config.INQUIRE_TEMPERATURE, "seed": "not recorded (llama.cpp default)"},
        "intercept": tally([r for r in rows if r["kind"] == "INTERCEPT"]),
        "inquire": {arm: tally([r for r in rows if r["arm"] == arm]) for arm in ("control", "adapted")},
        "grammar_breaks": sum(r["reason"] in ("invalid_json", "grammar") for r in rows),
        "runtime": {"python": platform.python_version(), "llama_cpp_python": metadata.version("llama-cpp-python")},
        "hardware": hardware(),
    }
    out.mkdir(parents=True)
    _write(out / "lines.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    _write(out / "summary.json", json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(f"wrote {out}: load " + ", ".join(f"{m} {s['load_seconds']} s" for m, s in summary["models"].items()))
    print(f"  INTERCEPT model lines used {summary['intercept']['model_lines_used']} of {summary['intercept']['lines']}; "
          + "; ".join(f"INQUIRE {a} {v['model_lines_used']} of {v['lines']}" for a, v in summary["inquire"].items()))
    print(f"  grammar breaks: {summary['grammar_breaks']} (must be 0); GPU offload: {gpu}")


if __name__ == "__main__":
    main()
