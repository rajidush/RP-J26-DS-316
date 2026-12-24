"""Tunable constants for Component 3. Keep these here (not scattered
through the code) so they're easy to point to during Q&A."""
import os
from pathlib import Path

# INQUIRE state (PP2, ticket 03): the Socratic moves, always asked in this order...
SOCRATIC_MOVES = ("clarify", "consequences", "alternatives")
# ...and the most INQUIRE questions in one session; an easier repeat of a move counts.
MAX_INQUIRE_MOVES = 3

# The child's age band selects each move's wording (ADR 0007, Component 2's bands).
# A missing or invalid band means the youngest, whose wording is the safest.
AGE_BANDS = ("8-10", "11-13", "14-15")
DEFAULT_AGE_BAND = "8-10"

# CONTRACT state: escalation_flag=True when the risk level is one of these...
ESCALATION_RISK_LEVELS = {"high"}
# ADR 0008 (ticket 25, the counsellor's advice of 2 Nov, owner 4 Nov): at these risk levels a child who refuses
# to talk, or says "I don't know" to a move and to its easier form, is flagged for a parent too.
DISENGAGEMENT_ESCALATION_RISK_LEVELS = {"moderate", "high"}
# ...or EVALUATE's emotional state is one of these, whatever the risk level
# (14 Oct, ADR 0005: a distressed child at moderate risk was not escalated).
ESCALATION_EMOTIONAL_STATES = {"distressed"}

# Session history (ticket 29): a session is a repeat when the same child had a finished session in the same risk
# category within this many days before the trigger; INTERCEPT then opens with REPEAT_OPENER. A project choice,
# not a published value, like ADR 0009's thresholds.
REPEAT_WINDOW_DAYS = 30

# Local SLM: the model ID LM Studio serves (inference baseline,
# gemma-3-1B-it-QAT-Q4_0.gguf). See src/model_client.py.
LOCAL_MODEL_ID = "google/gemma-3-1b"

# INQUIRE's arms (PP2 output study, ticket 05): the template lines, or a model writing each move's wording.
# The arm is a property of the generator, so the controller is the same for every arm. The model IDs are
# the GGUFs LM Studio serves (evidence/inquire/inquire_served_2026-10-17); the adapter is retrained in ticket 20.
INQUIRE_ARMS = ("template", "control", "adapted")
INQUIRE_MODEL_IDS = {"control": "gemma3-1b-it-base", "adapted": "gemma3-1b-inquire-adapted"}
# Greedy, as in the PP1 comparison, so the arms differ only by their weights.
INQUIRE_TEMPERATURE = 0

# INTERCEPT sampling temperature, sent with every live call (fixed for the plan's Mon 12 Oct task;
# before that the server's default, 0.8 per llama.cpp's log, was used: evidence/intercept/temperature_check_2026-10-13/). 1.0 is Google's
# recommended sampling temperature for Gemma 3; the post-check and the fallback
# line are the safety layers, so the adversarial test runs at this, the more
# varied setting. Lower it for more repeatable lines.
INTERCEPT_TEMPERATURE = 1.0

# Where the models run (ticket 16, ADR 0011): "lmstudio" (LM Studio's server, the PP1 setup and a development
# backend) or "in_process" (llama-cpp-python inside Component 3, as the PP2 demo runs). The environment
# variable C3_MODEL_BACKEND overrides it, so a run or a test picks the backend without editing this file.
MODEL_BACKENDS = ("lmstudio", "in_process")
MODEL_BACKEND = "lmstudio"


def model_backend() -> str:
    backend = os.environ.get("C3_MODEL_BACKEND", MODEL_BACKEND)
    if backend not in MODEL_BACKENDS:
        raise ValueError(f"C3_MODEL_BACKEND={backend!r}: use one of {', '.join(MODEL_BACKENDS)}")
    return backend


# The GGUF behind each model ID, relative to a models folder. LM Studio's folder already holds them, so the
# in-process runtime reads the same files LM Studio serves; copy them into models/gguf/ for a machine
# without LM Studio. The adapted GGUF is replaced when ticket 20 retrains the adapter.
GGUF_FILES = {
    LOCAL_MODEL_ID: "lmstudio-community/gemma-3-1B-it-QAT-GGUF/gemma-3-1B-it-QAT-Q4_0.gguf",
    INQUIRE_MODEL_IDS["control"]: "c3/gemma3-1b-it-base/base-f16.gguf",
    INQUIRE_MODEL_IDS["adapted"]: "c3/gemma3-1b-inquire-adapted/adapted-f16.gguf",
}


def gguf_dirs() -> list[Path]:
    """Folders searched for a GGUF, in order: C3_GGUF_DIR if set, models/gguf/, then LM Studio's models folder."""
    dirs = [Path(os.environ["C3_GGUF_DIR"])] if os.environ.get("C3_GGUF_DIR") else []
    return dirs + [Path(__file__).resolve().parents[1] / "models" / "gguf", Path.home() / ".lmstudio" / "models"]


# llama-cpp-python settings: a context large enough for the INQUIRE prompt and its reply, and every layer on
# the GPU when the CUDA build is installed (the CPU build ignores it).
IN_PROCESS_CONTEXT = 2048
IN_PROCESS_GPU_LAYERS = -1
