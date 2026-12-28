"""
Peak memory of the live connection on the laptop (ticket 33, step 3): Component 1's three detectors and
Component 3's in-process Gemma, loaded in one process as integration/live_pipeline.py loads them.

Stages, each recording this process's memory:
  1. start;
  2-4. Component 1's violence (whole screen), adult-content and weapon detectors loaded, with
       run_monitor.py --live --respond's defaults;
  5. one detection by each, on a noise frame the size of the primary screen (run_monitor's warm-up);
  6. INTERCEPT's GGUF loaded in-process (config.GGUF_FILES[config.LOCAL_MODEL_ID]);
  7. one INTERCEPT line per risk category through the controller's generator, while a second thread runs the
     three detectors back to back, as the monitor keeps watching during a conversation.
INQUIRE uses its templates and EVALUATE the rules arm by default (config.DEFAULT_ASSESSOR), so the live path
loads no other model. Not loaded here: the Tk overlay and the card, screen capture, the database. Models load
from the local files and the Hugging Face cache only (HF_HUB_OFFLINE=1): the memory is the same, and the run
needs no network.

Memory, from the operating system: the working set is the RAM the process holds, including the GGUF's
memory-mapped pages once read; private memory is what only this process has committed (mapped files excluded).
The peak working set is the figure to compare with the laptop's RAM. Off Windows, only the peak resident set
(getrusage) is recorded.

Run from component3_socratic_educator/:
    python -m evidence.measure_live_memory [--tag x]

Writes evidence/system/live_memory_<date>[_<tag>]/summary.json; never overwrites. Refuses to record a run in which
a model could not load or INTERCEPT fell back to its fixed line. The summary holds this script's SHA-256, so the
run is tied to the script text even when the script was not yet committed.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import threading
import time
from datetime import date
from importlib import metadata
from pathlib import Path

os.environ["C3_MODEL_BACKEND"] = "in_process"   # before the controller's modules read it
os.environ.setdefault("HF_HUB_OFFLINE", "1")     # the pinned files setup_models.py put in place; nothing is fetched

HERE = Path(__file__).resolve().parents[1]      # component3_socratic_educator/
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))                    # Component 1 imports by package name

from evidence.run_info import code_state, hardware  # noqa: E402
from src import config, in_process_runtime  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "system"
PACKAGES = ("torch", "torchvision", "transformers", "tokenizers", "huggingface_hub", "rfdetr", "onnxruntime",
            "llama-cpp-python", "numpy", "pillow")
FALLBACK_FRAME = (1920, 1080)


def _mib(n_bytes):
    return round(n_bytes / 2**20, 1)


def memory() -> dict:
    """This process's memory in MiB, now and the peak so far."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):   # PROCESS_MEMORY_COUNTERS
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not kernel32.K32GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise OSError(ctypes.get_last_error(), "GetProcessMemoryInfo failed")
        return {"working_set_mib": _mib(counters.WorkingSetSize),
                "peak_working_set_mib": _mib(counters.PeakWorkingSetSize),
                "private_mib": _mib(counters.PagefileUsage), "peak_private_mib": _mib(counters.PeakPagefileUsage)}
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss   # bytes on macOS, KiB on Linux
    return {"peak_working_set_mib": _mib(peak if sys.platform == "darwin" else peak * 1024)}


def screen_size():
    """The primary screen's size from mss (nothing is captured), else a common laptop size."""
    try:
        import mss
        with mss.mss() as screens:
            primary = screens.monitors[1]
            return primary["width"], primary["height"]
    except Exception:
        return FALLBACK_FRAME


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _version(package):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "not installed"


def _write(path, text):
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        f.write(text)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--tag", help="suffix for a second run on the same day")
    args = ap.parse_args(argv)
    out = OUT_DIR / f"live_memory_{date.today().isoformat()}{'_' + args.tag if args.tag else ''}"
    if out.exists():
        sys.exit(f"{out.name} already exists: pass --tag. Nothing was recorded.")

    started = time.perf_counter()
    stages = []

    def stage(name):
        stages.append({"stage": name, "seconds": round(time.perf_counter() - started, 1), **memory()})
        print(f"  {name}: peak working set {stages[-1]['peak_working_set_mib']} MiB", flush=True)

    stage("start")
    from PIL import Image

    from component1_screen_monitoring.src import config as c1
    from component1_screen_monitoring.src.adult_detector import AdultContentDetector
    from component1_screen_monitoring.src.detector import ViolenceDetector
    from component1_screen_monitoring.src.weapon_detector import WeaponDetector

    try:
        violence = ViolenceDetector(c1.MODEL_DIR, threshold=c1.THRESHOLD)
        stage("violence detector loaded")
        adult = AdultContentDetector(threshold=c1.ADULT_BLOCK_THRESHOLD, device=violence.device)
        stage("adult-content detector loaded")
        weapon = WeaponDetector(threshold=c1.WEAPON_GUN_THRESHOLD, device=violence.device)
        stage("weapon detector loaded")
    except Exception as error:
        sys.exit(f"a Component 1 model could not load ({error}): run setup_models.py. Nothing was recorded.")

    frame_size = screen_size()
    frame = Image.effect_noise(frame_size, 64).convert("RGB")
    strategy = c1.MODES[c1.DEFAULT_MODE]

    def detect_once():
        violence.predict_regions(frame, None, strategy)
        adult.predict(frame)
        weapon.predict(frame)

    detect_once()
    stage("one detection by each detector")

    from src.grammar_decoder import GrammarConstrainedGenerator
    from src.schemas import RiskCategory

    model_id = config.LOCAL_MODEL_ID
    runtime = in_process_runtime.RUNTIME
    try:
        runtime.chat("Say hello.", model_id, 8, 0, None)   # loads the GGUF; the load is timed
    except in_process_runtime.ModelUnavailable as error:
        sys.exit(f"{model_id} could not load in-process ({error}). Nothing was recorded.")
    stage("INTERCEPT's GGUF loaded in-process")

    stop, cycles = threading.Event(), [0]

    def watch():
        while not stop.is_set():
            detect_once()
            cycles[0] += 1

    watcher = threading.Thread(target=watch, name="detectors", daemon=True)
    watcher.start()
    generator, lines = GrammarConstrainedGenerator(), []
    try:
        for category in RiskCategory:
            start = time.perf_counter()
            line = generator.generate_with_source("INTERCEPT", category)
            lines.append({"risk_category": category.value, "source": line.source, "reason": line.reason,
                          "seconds": round(time.perf_counter() - start, 3)})
    finally:
        stop.set()
        watcher.join()
    stage("one INTERCEPT line per risk category, detectors running")
    fell_back = [line for line in lines if line["source"] != "model"]
    if fell_back:
        sys.exit(f"INTERCEPT fell back to its fixed line {len(fell_back)} times ({fell_back[0]['reason']}), so the "
                 "model did not run as in the live path. Nothing was recorded.")

    gguf = in_process_runtime.gguf_path(model_id)
    try:
        import llama_cpp
        gpu = bool(llama_cpp.llama_supports_gpu_offload())
    except Exception:
        gpu = "not recorded"
    import torch
    final = stages[-1]
    summary = {
        "date": date.today().isoformat(), "ticket": "pp2-validation/33",
        "what": "peak memory of one process holding Component 1's three detectors and Component 3's in-process "
                "INTERCEPT model, as integration/live_pipeline.py --backend in_process loads them",
        "peak": {k: final[k] for k in ("peak_working_set_mib", "peak_private_mib") if k in final},
        "stages": stages,
        "intercept_lines": lines,
        "detection_cycles_during_intercept": cycles[0],
        "models": {
            "violence": {"folder": c1.MODEL_DIR.name, "version": violence.model_version,
                         "repo": c1.VIOLENCE_MODEL_REPO, "revision": c1.VIOLENCE_MODEL_REVISION},
            "adult_content": {"repo": c1.ADULT_MODEL_ID, "revision": c1.ADULT_MODEL_REVISION},
            "weapon": {"file": c1.WEAPON_MODEL_FILE, "sha256": c1.WEAPON_MODEL_SHA256,
                       "revision": c1.WEAPON_MODEL_REVISION},
            "intercept": {"model": model_id, "gguf": gguf.name, "size_mib": _mib(gguf.stat().st_size),
                          "load_seconds": runtime.load_seconds.get(model_id)},
        },
        "settings": {"frame_size": list(frame_size), "region_strategy": strategy, "torch_device": str(violence.device),
                     "torch_threads": torch.get_num_threads(), "n_ctx": config.IN_PROCESS_CONTEXT,
                     "n_gpu_layers": config.IN_PROCESS_GPU_LAYERS, "gpu_offload_supported": gpu,
                     "intercept_temperature": config.INTERCEPT_TEMPERATURE,
                     "inquire": "templates (the default arm)", "assessor": config.DEFAULT_ASSESSOR,
                     "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE")},
        "not_loaded": "Component 1's Tk overlay and the dialogue card, screen capture, the database",
        "runtime": {"python": platform.python_version(), **{p: _version(p) for p in PACKAGES}},
        "hardware": hardware(),
        **code_state(HERE),
        "script_sha256": _sha256(Path(__file__)),
    }
    out.mkdir(parents=True)
    _write(out / "summary.json", json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(f"wrote {out / 'summary.json'}: peak working set {summary['peak'].get('peak_working_set_mib')} MiB, "
          f"peak private {summary['peak'].get('peak_private_mib', 'not recorded')} MiB; "
          f"{cycles[0]} detection cycles during INTERCEPT")


if __name__ == "__main__":
    main()
