# Component 1 — Screen Monitoring

**Owner:** IT23377844
**Status:** Function 1 complete — real screen capture → fine-tuned violence detector → schema-valid payload.
Function 2 complete — the payload drives an automatic blur / block overlay (see [Function 2 / full demo](#function-2--full-demo)).
Adult (18+) content detection runs as a second model alongside violence (see [Adult content detection](#adult-content-detection)).
Weapon (gun) detection runs as a third model (see [Weapon (gun) detection](#weapon-gun-detection)).

## What it does

Samples the screen every few seconds, classifies each frame with a fine-tuned
ViT violence classifier and, on the same in-memory screenshot, a pretrained
adult content classifier, and emits a `TriggerPayload` for every **flagged**
frame. Frames that are not flagged produce no payload (the contract describes
a risk trigger and has no "safe" category). Raw frames are never written to
disk or sent downstream — only classification metadata.

Every payload is validated with `jsonschema` against
[`docs/interface-contracts/comp1_to_comp3.schema.json`](../docs/interface-contracts/comp1_to_comp3.schema.json)
before it is emitted, so Component 3 needs no changes.

| Payload field | Source |
|---|---|
| `session_id` | UUID per incident (a run of consecutive flagged frames) |
| `timestamp` | capture time of the frame (UTC, ISO 8601) |
| `source_component` | `"component1_screen_monitoring"` |
| `content_type` | `"image"` |
| `risk_category` | `"violence"`, or `"explicit_visual"` for adult content |
| `confidence_score` | the triggering detector's score, 0–1: P(violent) or P(nsfw) |
| `context_metadata.duration_visible_ms` | time since the incident's first flagged frame |
| `context_metadata.model_version` | model that made the decision, e.g. `"violence-vit-screen-ft-v2"` or `"nsfw_image_detection"` (extra `context_metadata` keys are allowed by the schema) |
| `context_metadata.category` | which model triggered: `"violence"`, `"adult_content"` or `"weapon"` (weapon only → blurred) |

`category` is inside `context_metadata`, not at the top level, because Component 3
builds `TriggerPayload(**payload)` and would reject an unknown top-level key. The
top-level fields are unchanged. See
[`component1_output_schema.md`](../docs/interface-contracts/component1_output_schema.md).

## Model

Component 1 uses **`violence-vit-screen-ft-v2`**: the pretrained
`jaranohaal/vit-base-violence-detection` ViT fine-tuned on screen-style images
(RLVS frames pasted into real web pages, plus tiles) with 40 % RLVS frames mixed in
to keep its video skill. Against the previously deployed setup — V1
(`violence-vit-screen-ft-v1`, fine-tuned on full-frame RLVS only) with tiles — V2 on the
whole screen has higher recall on both screen test sets (0.548 vs 0.361 on the full set),
a false-alarm rate within 2×, RLVS test accuracy 0.993 and ~5× lower latency; V2 with
tiles is the strict mode. See the comparison of all three models (P = true pretrained,
V1, V2) in
[`results/05_model_comparison/model_comparison.md`](results/05_model_comparison/model_comparison.md).
For comparisons, V1 is `config.RLVS_FT_V1_MODEL_DIR` and the true pretrained model is
`config.PRETRAINED_MODEL_DIR` (`models/violence-vit-pretrained-hf`, created locally by
`python src/convert_pretrained.py`); select either with `--model-dir`.

## Setup

Works on macOS, Windows and Linux with Python 3.10+; the same
`requirements.txt` installs everywhere (no platform-specific packages). See
[Running on macOS](#running-on-macos) / [Running on Windows](#running-on-windows)
for venv activation and OS notes.

**After cloning:**

```bash
pip install -r requirements.txt
python component1_screen_monitoring/setup_models.py
```

`setup_models.py` downloads the three live models (≈ 807 MB in total) from **public**
Hugging Face repos — no account or token needed — to the paths `config.py` expects. Each
repo is pinned to one commit and every file to a SHA-256. A mismatch stops the script with
a clear message, and nothing unverified is put in place. It is safe to re-run: files already
present and correct are skipped. It prints what it downloads, where to, and the total size.

| model | Hugging Face repo (pinned commit) | goes to | licence |
|---|---|---|---|
| violence V2 (`violence-vit-screen-ft-v2`, ≈ 343 MB) | [`j26-ds-316/violence-vit-screen-ft-v2`](https://huggingface.co/j26-ds-316/violence-vit-screen-ft-v2) (`1077f25b`) | `models/violence-vit-screen-ft-v2/` | [Apache-2.0](https://huggingface.co/j26-ds-316/violence-vit-screen-ft-v2) — fine-tune of [`jaranohaal/vit-base-violence-detection`](https://huggingface.co/jaranohaal/vit-base-violence-detection) (Apache-2.0) |
| adult content (≈ 343 MB) | [`Falconsai/nsfw_image_detection`](https://huggingface.co/Falconsai/nsfw_image_detection) (`96cb0d03`) | Hugging Face cache (`~/.cache/huggingface/hub`) | [Apache-2.0](https://huggingface.co/Falconsai/nsfw_image_detection) |
| weapon / gun, RF-DETR Nano (≈ 121 MB) | [`Subh775/Threat-Detection-RFDETR`](https://huggingface.co/Subh775/Threat-Detection-RFDETR) (`745a7945`) | `models/weapon-threat-rfdetr/` | [MIT](https://huggingface.co/Subh775/Threat-Detection-RFDETR) |

The commits and hashes are in `config.py` (`*_REVISION`, `WEAPON_MODEL_SHA256`) and
`setup_models.py`. The adult model is loaded at exactly its pinned commit
(`config.ADULT_MODEL_REVISION`), so it also works offline once downloaded. If a model is
missing, `run_monitor.py`, the dashboard and the detectors stop with a message pointing to
`setup_models.py`. Use `--no-adult` / `--no-weapon` to run without those two.

The violence checkpoint needs `transformers<5` (saved with 4.57). V1
(`violence-vit-screen-ft-v1`, for comparisons only) is not on Hugging Face: download it from
Google Drive, `pp1_component1/checkpoints/violence-vit-screen-ft-v1/`.

### Running on macOS

```bash
cd component1_screen_monitoring
python3 -m venv .venv
source .venv/bin/activate          # prompt shows (.venv); `deactivate` to leave
pip install -r requirements.txt
python src/run_monitor.py --mock --respond
```

- Give the app you run it from (Terminal, iTerm or VS Code) **Screen Recording**
  permission — System Settings → Privacy & Security → Screen Recording — then
  restart that app. Without it captures are black.
- Inference runs on the Apple-silicon GPU (`mps`) automatically.
- The overlay is excluded from screen capture (verified on macOS 15.3.1), so
  detection keeps running while it is visible.

### Running on Windows

PowerShell:

```powershell
cd component1_screen_monitoring
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1      # prompt shows (.venv); `deactivate` to leave
pip install -r requirements.txt
python src\run_monitor.py --mock --respond
```

Command Prompt (cmd.exe): activate with `.venv\Scripts\activate.bat` instead.

- If PowerShell refuses to run `Activate.ps1` ("running scripts is disabled"),
  allow it for your user once:
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or use cmd.exe.
- Use `\` or `/` in paths (`python src\run_monitor.py` or `python src/run_monitor.py`).
- No Screen Recording permission is needed. Inference runs on CPU unless you
  installed a CUDA build of PyTorch (see `requirements.txt`).
- **Capture exclusion** uses `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)`,
  available on **Windows 10 version 2004 or later** (and Windows 11). On older
  Windows the overlay cannot be excluded, and the monitor automatically uses the
  `"pause"` fallback (see [Function 2](#function-2--full-demo)). The log line
  `capture exclusion on win32: …` says which applies. *Not yet tested on a
  Windows machine — please report the log line from a teammate's run.*

**Linux:** set up like macOS (`source .venv/bin/activate`). Screen-capture
exclusion is not available on Linux, so the `"pause"` fallback is always used.

## Run it

All commands from `component1_screen_monitoring/`:

```bash
# Mock mode — fixed payload from mock_inputs/sample_trigger.json (no model, no capture)
python src/run_monitor.py --mock

# One real frame — capture, classify, print the payload (or "No payload — frame not flagged.")
python src/run_monitor.py --once

# Live loop — sample every 2 s until Ctrl+C
python src/run_monitor.py --live

# Live loop, 5 frames, show every not-flagged frame (DEBUG)
python src/run_monitor.py --live --max-iterations 5 -v

# Violence only — adult content and weapon detection off
python src/run_monitor.py --live --no-adult --no-weapon
```

## Adult content detection

A second model, [`src/adult_detector.py`](src/adult_detector.py)
(`AdultContentDetector`), runs on the **same in-memory screenshot** as the violence
model. It uses the pretrained `Falconsai/nsfw_image_detection` (ViT, labels
`normal` / `nsfw` read from `model.config.id2label`; no fine-tuning of ours), on the
whole screen, and scores P(nsfw) from 0 to 1.

| | flag / blur | block | payload `risk_category` | `context_metadata.category` |
|---|---|---|---|---|
| violence | P(violent) ≥ `THRESHOLD` (0.5) | ≥ `BLOCK_THRESHOLD` (0.95) | `violence` | `violence` |
| adult content | — (no blur tier) | P(nsfw) ≥ `ADULT_BLOCK_THRESHOLD` (0.50) | `explicit_visual` | `adult_content` |

If both fire on one frame, **one** payload is sent for the stronger response:
block beats blur, a tie goes to the higher score, and an exact tie goes to violence
(`component1.combine_detections`). With adult detection off, or when the adult
score is below 0.50, the violence result passes through unchanged, so violence
detection behaves exactly as before. Function 2 already blocks every
`explicit_visual` payload.

- **On by default.** Turn it off with `--no-adult` (`run_monitor.py`) or the sidebar
  toggle in the dashboard. Change the threshold with `--adult-threshold`.
- **False alarms** on the 312 safe screens of the screen test set:
  **0 / 312 at 0.5 and at 0.8** (highest P(nsfw) 0.011), **59.4 ms** mean per check on
  an M1 (mps); on the 166 hard negatives (swimwear, beach, art, …) **0 / 166 at 0.5**
  (highest 0.160, [`results/08_hardneg_eval/`](results/08_hardneg_eval/)). The block
  threshold is 0.5 since 2026-12-19 — see [Thresholds and their justification](#thresholds-and-their-justification). See [`results/06_adult_false_alarms/`](results/06_adult_false_alarms/)
  (`python src/eval_adult_safe.py`). Recall on adult content was **not**
  measured: by design, no adult images were downloaded or added to the project.
- `--benchmark` and `--mock` do not load the adult model.

```bash
python src/adult_detector.py path/to/image.png    # P(nsfw) for one image file
```

## Weapon (gun) detection

A third model, [`src/weapon_detector.py`](src/weapon_detector.py) (`WeaponDetector`),
runs on the **same in-memory screenshot**: the pretrained RF-DETR Nano
[`Subh775/Threat-Detection-RFDETR`](https://huggingface.co/Subh775/Threat-Detection-RFDETR)
(**MIT licence**; runtime package `rfdetr`, Apache-2.0; no fine-tuning of ours). Only its
**Gun** class is used (model-card class id 1), on the **whole screen only** — never tiles,
even in strict mode. Its score is the highest gun-box confidence.

| | trigger | response | payload `risk_category` | `context_metadata.category` |
|---|---|---|---|---|
| weapon only | gun ≥ `WEAPON_GUN_THRESHOLD` (0.70) | **blur, never block** | `violence` | `weapon` |
| violence (and maybe weapon) | P(violent) ≥ 0.5 | existing violence rules (blur / block ≥ 0.95) | `violence` | `violence` |

The trigger is **V2 ≥ 0.5 OR gun ≥ 0.70**. When several models fire, the stronger
response wins; on a blur tie violence beats weapon, so `"weapon"` means only the gun
detector fired. `context_metadata.model_version` is `weapon-threat-rfdetr` for those
payloads, and `frame_score` is kept (`--respond`). Weapon-only payloads never override a
user's dismissal. Chosen in [`results/09_weapon_yolo/`](results/09_weapon_yolo/)
(`weapon_rule.md`: at t = 0.7, shooting recall 23/38 vs 2/38 for V2 alone, fight recall
115/208 vs 114/208, false alarms 14.7 % vs 9.3 % on the 312 safe screens — the extra ones
are mostly violins and people in pasted RLVS frames — and unchanged on scraped pages).

- **Weights** (121 MB, not in git): downloaded by `python component1_screen_monitoring/setup_models.py`
  (pinned commit `config.WEAPON_MODEL_REVISION`). They are SHA-256 checked (`config.WEAPON_MODEL_SHA256`) and loaded with
  `torch.load(weights_only=True)`, allowing only `argparse.Namespace`.
- **On by default.** Turn it off with `--no-weapon` (`run_monitor.py`) or the sidebar
  toggle in the dashboard; change the threshold with `--weapon-threshold`.
- `--benchmark` and `--mock` do not load it. `ultralytics` (AGPL-3.0) is **not** a
  runtime dependency — only `requirements-eval.txt` (the YOLO comparison) uses it.

```bash
python src/weapon_detector.py path/to/image.png    # gun score for one image file
```

### Default vs strict mode

Same model, same threshold (0.5); the mode decides which parts of the screen are
classified. Numbers are the screen test set at 0.5 (`results/05_model_comparison/`):

| Mode | Strategy | Recall | False alarms | Time per frame (M1) |
|---|---|---|---|---|
| `default` | `full` — whole screen only | 0.548 | 9.3 % of safe screens | ~51 ms |
| `strict` | `tiles` — whole screen + 2×2 tiles + centre crop | 0.880 | 18.9 % of safe screens | ~228 ms |

```bash
python src/run_monitor.py --live                    # default mode
python src/run_monitor.py --live --mode strict      # strict mode: catches smaller videos, more false alarms
python src/run_monitor.py --once --model-dir models/violence-vit-screen-ft-v1   # V1 (previous model), for comparison
python src/run_monitor.py --once --model-dir models/violence-vit-pretrained-hf  # P (true pretrained), for comparison
```

In the dashboard, pick **default — whole screen** or **strict — whole screen + tiles**
in the *Region strategy* dropdown.

Options: `--mode {default,strict}`, `--model-dir DIR`, `--interval SECONDS` (live
sampling period), `--max-iterations N`, `--threshold P` (flag when P(violent) ≥ P),
`--strategy {full,tiles,motion,tiles+motion}` (advanced: any region strategy,
overrides `--mode` — see below), `-v` (debug logging).

## Region-based inference

Squashing the whole 1440×900 screen into the model's 224×224 input makes a
video in a normal-size window (e.g. a YouTube Short in a browser) a tiny part
of the image, and the model — trained on full-frame video stills — misses it.
So each frame is classified as a **batch of crops in one forward pass**
(`ViolenceDetector.predict_regions`, crops chosen in `src/regions.py`):

| Strategy | Crops |
|---|---|
| `full` (default mode) | whole frame |
| `tiles` (strict mode) | whole frame + 2×2 overlapping grid (60% × 60% each) + centre crop |
| `motion` | whole frame + the largest region that changed since the previous frame (padded 10%) |
| `tiles+motion` | both |

p(violent) is the **maximum over the crops**; the winning region's name and box
are reported (and drawn on the dashboard thumbnail). The payload schema is
unchanged. Motion only needs a 160-px grayscale copy of the previous frame,
which is all that is kept in memory.

Benchmark every strategy on live frames → `results/03_screen_eval_pretrained/latency_regions.json`:

```bash
python src/run_monitor.py --benchmark 20
```

The motion crop is only added when part of the screen is changing, so run the
benchmark with a video playing to measure the 7-crop case.

From Python:

```python
from component1_screen_monitoring.src.component1 import (
    simulate_screen_capture, capture_and_classify, run_monitoring_loop)
from component1_screen_monitoring.src.detector import ViolenceDetector

payload = simulate_screen_capture()                     # mock
det = ViolenceDetector()
payload = capture_and_classify(det)                     # one frame → dict or None
run_monitoring_loop(det, max_iterations=10, on_payload=print)
```

## Dashboard

A local Streamlit dashboard for demoing Function 1:

```bash
streamlit run component1_screen_monitoring/src/dashboard.py
```

- **Live monitoring** — Start/Stop, capture interval, threshold slider,
  adult content toggle + adult threshold, region strategy and monitor picker in
  the sidebar; latest frame thumbnail (blurred when flagged, red box =
  highest-scoring region), big SAFE / FLAGGED status with **which category
  triggered** (violence / adult content), **p(violent) and p(nsfw)**, inference
  (both models) and total ms, a chart of both scores over seconds since start
  with both threshold lines, counters (frames, payloads, mean latency, crops per
  frame), and the schema-valid TriggerPayloads emitted (newest first).
- **Test an image** — upload an image to see both scores, status, the triggering
  category, and the payload it would produce (or "no payload — safe").

`streamlit run component1_screen_monitoring/src/dashboard.py -- --no-adult` starts
with the adult toggle off.

The detector is loaded once; at most the last 200 readings are kept in memory
and frames are never written to disk.

> **macOS:** the app that launches Streamlit (Terminal, iTerm or VS Code) needs
> **Screen Recording** permission — System Settings → Privacy & Security →
> Screen Recording. Restart that app after granting it. Without it the
> thumbnails come back black (the dashboard warns you).

## Function 2 / full demo

Function 2 turns each schema-valid `TriggerPayload` into an on-screen response:
a full-screen, always-on-top overlay that either **blurs** the screen or
**blocks** it with a message. Add `--respond` to `--live` or `--mock`
(without `--respond`, `run_monitor.py` is Function 1 only, unchanged).

All commands from `component1_screen_monitoring/`:

```bash
# Scripted demo — no model, no violent content: blur → hold extended → hidden → block → hidden (~17 s)
python src/run_monitor.py --mock --respond

# Live: real capture → fine-tuned detector → payload → overlay, rules from config.py
python src/run_monitor.py --live --respond            # same as --respond auto

# Live, forced mode (demo / strict setting)
python src/run_monitor.py --live --respond blur
python src/run_monitor.py --live --respond block

# Combine with the detection mode / model (see "Default vs strict mode")
python src/run_monitor.py --live --mode strict --respond
python src/run_monitor.py --live --model-dir models/violence-vit-screen-ft-v1 --respond

# Short mock demo: only the first 3 steps of the script
python src/run_monitor.py --mock --respond auto --max-iterations 3
```

`--respond` (what the overlay does) is independent of `--mode` / `--model-dir`
(what is detected): the overlay path uses the same model and region strategy as
plain `--live`.

**Hooks for a downstream component** (ticket 33): `run_monitor.main(argv,
on_payload=..., on_overlay=..., stay_open=...)` passes them to
`run_with_overlay`, with `--respond`. `on_payload(payload)` gets each flagged
frame's payload as sent downstream, after the overlay decided; `on_overlay(overlay)`
gets the overlay, whose `show_card(text, on_send, actions)` / `hide_card()` put a
card over it (Dismiss and Esc are off, and a hide waits, while a card is up; a
card shown during a peek waits for the restore); `stay_open()` keeps the overlay
up after the script or loop ends. `play_mock(..., on_payload=...)` hands on the
mock script's payloads the same way. Component 1
imports nothing of the caller. `integration/live_pipeline.py` uses them to run
Component 3's conversation on the overlay. Without hooks nothing changes.

**Decision rules** (`src/response_policy.py`, thresholds in `config.py`); every
payload is validated against the schema first — invalid payloads are logged and ignored:

| risk_category | confidence | action |
|---|---|---|
| `explicit_visual` (adult content, P(nsfw) ≥ 0.50), `self_harm_imagery` | any | block |
| `violence` | ≥ `BLOCK_THRESHOLD` (0.95) | block |
| `violence` | < 0.95 | blur |
| `unknown_flagged` | any | blur |

Within one incident the response only escalates (blur → block), never back.

**Hold / no flicker** (`src/response.py`). Detection keeps running while the
overlay is up. Every flagged payload extends the hold; the overlay hides only
when ≥ `MIN_HOLD_S` (5 s) have passed since the last flagged payload **and** the
last `CLEAR_FRAMES` (2) frames were safe.

This works because the overlay window is **excluded from screen capture**
(`src/capture_exclusion.py`, ctypes — no extra dependency):

| Platform | Method | Status |
|---|---|---|
| macOS | `NSWindow.sharingType = none` | **verified** on macOS 15.3.1 |
| Windows 10 2004+ / 11 | `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)` | implemented, not yet tested on Windows |
| older Windows | `WDA_MONITOR` (overlay captured as black) → treated as *not* excluded | fallback |
| Linux | not available | fallback |

macOS verification: with the overlay visible, a capture taken *without* the
exclusion was 90.6 % overlay-dark pixels (mean difference from the
hidden-overlay baseline 80.5 / 255); *with* the exclusion it was 3.2 % —
identical to the baseline — with a mean difference of 1.5 / 255, i.e. the
capture shows the real screen underneath.

**Fallback when the overlay cannot be excluded** (`CAPTURE_EXCLUSION_FALLBACK =
"pause"`): frames would contain the overlay, so while it is visible the monitor
**does not classify**. After `MIN_HOLD_S` it hides the overlay for one capture,
re-shows it immediately, classifies that frame while covered, and clears the
incident if it is safe (a flagged frame extends the hold instead). The content
can show through for one peek — measured at **≈ 0.2 s** on macOS with exclusion
deliberately off. Where exclusion works (macOS) this fallback is never used.

**Dismiss.** Click **Dismiss (Esc)** or press **Esc** — both verified on macOS
(the borderless overlay is made able to become the key window, so it receives
Esc; a real Esc key event closed it). After a dismiss, the same incident does
not re-show the overlay for `DISMISS_GRACE_S` (10 s) unless a payload reaches
`BLOCK_THRESHOLD`; a new incident shows it immediately. Ctrl+C in the terminal
stops everything.

**End-to-end latency.** For every overlay appearance (incident start or
escalation) the run appends frame captured → payload emitted → overlay visible
to `results/function2/e2e_latency.json` and prints a one-line summary on exit. The model
is warmed up first so the first measurement is not a cold-start outlier.

> **macOS:** the app you run this from (Terminal, iTerm or VS Code) needs
> **Screen Recording** permission — System Settings → Privacy & Security →
> Screen Recording — then restart that app. Without it captures are black,
> nothing is detected, and the mock demo falls back to a plain demo picture.

## Thresholds and their justification

Derived on **validation** data by published criteria and reported on separate **test**
data ([`results/11_thresholds/`](results/11_thresholds/), `python src/derive_thresholds.py`).
All scores are whole screen (the default mode). Blur and block are a two-threshold
reject-option / three-way decision (Chow 1970; Yao 2010): below the blur threshold →
allow, between → blur, at or above the block threshold → block. Cells: rate (k/n)
[95 % Wilson interval].

| setting | value | criterion | formula | reference | validation | test |
|---|---|---|---|---|---|---|
| `THRESHOLD` (V2 blur) | **0.5** (kept) | Bayes rule, equal costs | flag if P(violent) ≥ c10 / (c10 + c01) = 0.5 | Elkan 2001 | screen val, 224 whole-screen composites: recall 51.8 % (58/112), false alarms 5.4 % (6/112) | 520 screen test set: recall 54.8 % (114/208) [48.0–61.4 %], false alarms 9.3 % (29/312) [6.6–13.0 %] |
| `BLOCK_THRESHOLD` (V2 block) | **0.95** (was 0.85) | Neyman–Pearson, α = 1 % | lowest t with FPR on SAFE validation screens ≤ 1 % | Neyman & Pearson 1933; Scott & Nowak 2005 | safe blocked 0.9 % (1/112); violent blocked 26.8 % (30/112) | violent blocked 26.9 % (56/208) [21.3–33.3 %]; safe blocked 1.9 % (6/312) [0.9–4.1 %] (at 0.85: 37.5 % / 3.5 %) |
| `WEAPON_GUN_THRESHOLD` (weapon-only blur) | **0.70** (kept) | Neyman–Pearson, α = 5 % (gun alone) → 0.69 | lowest t with FPR(gun ≥ t) ≤ 5 % on safe + hard-negative validation screens | Neyman & Pearson 1933; Scott & Nowak 2005 | website split: gun-alone false alarms 3.8 % (9/239) | shooting recall of V2 ≥ 0.5 OR gun ≥ 0.7: 63.2 % (12/19) [41.0–80.8 %]; false alarms (safe + hard negatives) rule 11.7 % (28/239) [8.2–16.4 %], gun alone 7.1 % (17/239) [4.5–11.1 %] |
| `ADULT_BLOCK_THRESHOLD` (adult block) | **0.50** (was 0.80) | Bayes rule, equal costs = the model's own argmax (2 classes) | block if P(nsfw) ≥ 0.5 | Elkan 2001 | website split: false alarms 0/239 [0–1.6 %] | false alarms 0/239 [0–1.6 %]; all safe + hard negatives 0/478 [0–0.8 %] (highest P(nsfw) 0.160). **Recall cannot be measured** (no adult positives, by policy) |

Not adopted: max F1 and Youden's J (Youden 1950) both gave a V2 blur threshold of 0.25
(test recall 70.7 %, false alarms 17.6 %, about double); Neyman–Pearson at 2 % gave a
block threshold of 0.90. For the weapon rule as a whole (V2 OR gun) the 5 % limit is
infeasible, since V2 alone gives 13.8 % on the validation negatives. Neyman–Pearson
for the adult model gave 0.03 — with no positives it only finds the lowest threshold
the safe screens allow, so the Bayes rule was used instead.

## Configuration

All tunables live in [`src/config.py`](src/config.py) and are used everywhere
(detector, capture, monitor, CLI defaults):

| Setting | Default | Meaning |
|---|---|---|
| `THRESHOLD` | `0.5` | flag a frame when P(violent) ≥ this |
| `MODES` / `DEFAULT_MODE` | `{"default": "full", "strict": "tiles"}` / `default` | detection modes (see above) |
| `REGION_STRATEGY` | `full` (= `MODES[DEFAULT_MODE]`) | which crops of each frame are classified |
| `CAPTURE_INTERVAL_S` | `2.0` | seconds between samples in the live loop |
| `MODEL_DIR` | `models/violence-vit-screen-ft-v2` | fine-tuned checkpoint (screen fine-tune) |
| `PRETRAINED_MODEL_DIR` | `models/violence-vit-pretrained-hf` | true pretrained model (P), for `--model-dir` comparisons |
| `RLVS_FT_V1_MODEL_DIR` | `models/violence-vit-screen-ft-v1` | RLVS fine-tune V1 (previous model), for `--model-dir` comparisons |
| `SCHEMA_PATH` | `docs/interface-contracts/comp1_to_comp3.schema.json` | contract payloads are validated against |
| `RESULTS_DIR` (+ `RESULTS_*`) | `results/` | one folder per experiment — see [`results/README.md`](results/README.md) |
| `BLOCK_CATEGORIES` | `explicit_visual`, `self_harm_imagery` | always blocked |
| `BLOCK_THRESHOLD` | `0.95` | violence ≥ this → block (below → blur); also overrides a dismissal |
| `ADULT_BLOCK_THRESHOLD` | `0.50` | adult content: P(nsfw) ≥ this → flagged and blocked (no blur tier) |
| `WEAPON_GUN_THRESHOLD` | `0.70` | weapon only: gun score ≥ this → blurred, never blocked |
| `ADULT_MODEL_ID` | `Falconsai/nsfw_image_detection` | pretrained adult content model (Hugging Face) |
| `ADULT_MODEL_REVISION` | `96cb0d03…` | pinned commit of the adult model (loaded and downloaded at exactly this) |
| `VIOLENCE_MODEL_REPO` / `VIOLENCE_MODEL_REVISION` | `j26-ds-316/violence-vit-screen-ft-v2` / `1077f25b…` | where `setup_models.py` gets `MODEL_DIR` |
| `WEAPON_MODEL_REVISION` | `745a7945…` | pinned commit of the weapon weights |
| `ADULT_DETECTION_ENABLED` | `True` | default for the adult model; `--no-adult` turns it off |
| `MIN_HOLD_S` | `5.0` | overlay stays up at least this long after the last flagged payload |
| `CLEAR_FRAMES` | `2` | consecutive safe frames needed before hiding |
| `DISMISS_GRACE_S` | `10.0` | after Dismiss, the same incident does not re-show for this long |
| `E2E_LATENCY_JSON` | `results/function2/e2e_latency.json` | end-to-end latency log |
| `CAPTURE_EXCLUSION_FALLBACK` | `"pause"` | what to do when the overlay can't be excluded from capture (`"pause"` or `"off"`) |

## Other tools

```bash
python src/detector.py path/to/image.png    # classify one image file
python src/detector.py --benchmark 20       # capture + inference latency → see results/01_rlvs_finetune/latency.json
```

## Results

Every experiment has its own folder under [`results/`](results/) (00 Week 1 baseline → 05 model comparison, 06 adult false alarms, plus `function2/`); [`results/README.md`](results/README.md) lists what each one contains and its headline result. Scripts write into these folders, never into the `results/` root.

## Tests

```bash
pytest component1_screen_monitoring/tests -v
```

`tests/test_pipeline.py` covers schema validation (flagged / not-flagged /
invalid payloads) and the monitoring loop using fake detections, so it does not
need the model or screen access. `tests/test_detector.py` uses a tiny random
ViT, plus one test against the real checkpoint if it is present.
`tests/test_regions.py` checks crop counts per strategy, motion detection on
synthetic frames, that boxes stay inside the frame, and that `predict_regions`
returns the max of the per-crop confidences (tiny random ViT).
`tests/test_response.py` covers Function 2 without a GUI (fake overlay + fake
clock): decision rules per category/confidence, the `--respond` override,
invalid payloads, hold extension, the `MIN_HOLD_S` + `CLEAR_FRAMES` hide rule,
escalation, dismiss grace, the latency log and the mock script.
`tests/test_cross_platform.py` covers Windows/Linux behaviour on any OS: the
`SetWindowDisplayAffinity` logic with a fake `user32`, platform dispatch, that no
module imports platform libraries at import time, and the `"pause"` fallback
through the real monitoring loop.
`tests/test_adult_detector.py` covers adult detection without downloading the
model. It mocks transformers' `from_pretrained` (label read from `id2label`, exact
score, 0.50 boundary) and uses a tiny local ViT. It also checks the
stronger-response rule, the `explicit_visual` / `category` payload (top-level keys
unchanged), the loop running both models on the same frame without saving it,
`--no-adult`, and the dashboard helpers. `tests/conftest.py` replaces
`AdultContentDetector` with a fake in every test, so nothing is downloaded.
`tests/test_eval_adult_safe.py` checks the evaluation script's safe-only
selection and summary.
`tests/test_overlay.py` checks the Tk overlay (blur/block, Dismiss button, Esc
binding, visibility callback) and is skipped when no display is available.
