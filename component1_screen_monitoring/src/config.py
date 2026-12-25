"""
config.py — Single source of tunable settings for Component 1.

Every module (detector, capture, component1, run_monitor) reads these values
instead of hard-coding its own, so the threshold is the same everywhere.
"""
from __future__ import annotations

from pathlib import Path

COMPONENT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = COMPONENT_ROOT.parent

#: P(violent) at or above which a frame is flagged (blurred). Bayes rule with equal costs
#: (Elkan 2001): flag when P ≥ c10 / (c10 + c01) = 0.5. Kept after the derivation in
#: results/11_thresholds/ (max-F1 and Youden's J both gave 0.25: more recall, ~2× false alarms).
THRESHOLD: float = 0.5

#: Detection modes — same model and threshold, different crops of each frame
#: (see regions.py). Numbers are model B at 0.5 on the screen test set,
#: results/05_model_comparison/model_comparison.md:
#:   "default" → "full":  whole screen only        — recall 0.548, false alarms 9.3 %,  ~51 ms/frame
#:   "strict"  → "tiles": whole screen + 2×2 tiles + centre crop
#:                                                  — recall 0.880, false alarms 18.9 %, ~228 ms/frame
MODES: dict[str, str] = {"default": "full", "strict": "tiles"}
DEFAULT_MODE: str = "default"

#: Which crops of each screen frame are classified: "full", "tiles", "motion" or
#: "tiles+motion". Follows DEFAULT_MODE; pass a mode / strategy to override.
REGION_STRATEGY: str = MODES[DEFAULT_MODE]

#: Seconds between screen samples in the live monitoring loop.
CAPTURE_INTERVAL_S: float = 2.0

#: Fine-tuned ViT checkpoint (not in git — see the component README): the screen
#: fine-tune (notebook section 15), chosen in results/05_model_comparison/.
MODEL_DIR: Path = COMPONENT_ROOT / "models" / "violence-vit-screen-ft-v2"
#: Where setup_models.py downloads MODEL_DIR from (public, Apache-2.0), pinned to one commit.
VIOLENCE_MODEL_REPO: str = "j26-ds-316/violence-vit-screen-ft-v2"
VIOLENCE_MODEL_REVISION: str = "1077f25b10f7fedebc5fed6adaa13ee463cdab4a"

#: The TRUE pretrained model — jaranohaal/vit-base-violence-detection, converted to
#: Hugging Face format by src/convert_pretrained.py (no fine-tuning of our own).
PRETRAINED_MODEL_DIR: Path = COMPONENT_ROOT / "models" / "violence-vit-pretrained-hf"

#: V1 — the pretrained model fine-tuned on full-frame RLVS images (notebook §7; the
#: deployed model until the switch to ft-v2). Select either with --model-dir.
RLVS_FT_V1_MODEL_DIR: Path = COMPONENT_ROOT / "models" / "violence-vit-screen-ft-v1"

#: Second model — adult (18+) content: the pretrained Hugging Face model
#: Falconsai/nsfw_image_detection (ViT, labels read from config.id2label; we use
#: P("nsfw")). Downloaded to the Hugging Face cache on first use; no fine-tuning of ours.
ADULT_MODEL_ID: str = "Falconsai/nsfw_image_detection"
#: Pinned commit of ADULT_MODEL_ID (looked up 2026-12-25). AdultContentDetector loads exactly
#: this revision from the Hugging Face cache; setup_models.py downloads it there.
ADULT_MODEL_REVISION: str = "96cb0d0342c7afb80cab76ecc58b265fa44da256"

#: Adult detection runs alongside the violence model unless turned off
#: (run_monitor.py --no-adult, or the dashboard toggle).
ADULT_DETECTION_ENABLED: bool = True

#: Third model — weapon (gun) detection: the pretrained RF-DETR Nano
#: Subh775/Threat-Detection-RFDETR (MIT licence; package rfdetr, Apache-2.0), GUN class
#: only, whole screen only (never tiles, even in strict mode). Weights are NOT in git:
#: download checkpoint_best_total.pth from Hugging Face into WEAPON_MODEL_DIR. Loaded
#: with torch.load(weights_only=True) after a SHA-256 check. Chosen in
#: results/09_weapon_yolo/ (weapon_rule.md).
WEAPON_MODEL_SOURCE: str = "Subh775/Threat-Detection-RFDETR"
WEAPON_MODEL_DIR: Path = COMPONENT_ROOT / "models" / "weapon-threat-rfdetr"
WEAPON_MODEL_FILE: str = "checkpoint_best_total.pth"
WEAPON_MODEL_SHA256: str = "481932df97ca0e3cbe73756a11a67dde6a617c548048baf67e29a9d640ed4a81"
#: Pinned commit of WEAPON_MODEL_SOURCE that setup_models.py downloads from.
WEAPON_MODEL_REVISION: str = "745a79450eabddaaedb2c43e39f0af0e22917931"
#: Model-card class id of "Gun" (the class_names list saved in the checkpoint is offset by one).
WEAPON_GUN_CLASS_ID: int = 1

#: Weapon detection runs alongside the violence model unless turned off
#: (run_monitor.py --no-weapon, or the dashboard toggle).
WEAPON_DETECTION_ENABLED: bool = True

#: Where checkpoints come from: Google Drive, pp1_component1/checkpoints/<folder name>/.
MODEL_DOWNLOAD_HINT: str = "Google Drive: pp1_component1/checkpoints/{name}"


def model_version(model_dir: Path | str) -> str:
    """The name reported in payloads: the checkpoint folder name, e.g. 'violence-vit-screen-ft-v2'."""
    return Path(model_dir).name


#: model_version of the default model.
MODEL_VERSION: str = model_version(MODEL_DIR)

#: Screen-style dataset (scraped pages, composites, recordings) — see data/screens/README.md.
SCREENS_DIR: Path = COMPONENT_ROOT / "data" / "screens"

#: Experiment results, one folder per experiment — see results/README.md.
RESULTS_DIR: Path = COMPONENT_ROOT / "results"
RESULTS_WEEK1_BASELINE: Path = RESULTS_DIR / "00_week1_baseline"
RESULTS_RLVS_FINETUNE: Path = RESULTS_DIR / "01_rlvs_finetune"
RESULTS_PARAM_SWEEP: Path = RESULTS_DIR / "02_param_sweep"
RESULTS_SCREEN_EVAL: Path = RESULTS_DIR / "03_screen_eval_pretrained"
RESULTS_SCREEN_FINETUNE: Path = RESULTS_DIR / "04_screen_finetune"
RESULTS_MODEL_COMPARISON: Path = RESULTS_DIR / "05_model_comparison"
RESULTS_FUNCTION2: Path = RESULTS_DIR / "function2"
RESULTS_ADULT_FALSE_ALARMS: Path = RESULTS_DIR / "06_adult_false_alarms"
#: Shooting TEST set (test only — approved exception, see data/screens/README.md).
RESULTS_SHOOTING_EVAL: Path = RESULTS_DIR / "07_shooting_eval"
#: Hard-negative SAFE test set (skin / bodies / guns not in use) — false alarms.
RESULTS_HARDNEG_EVAL: Path = RESULTS_DIR / "08_hardneg_eval"
#: Pretrained weapon detectors (evaluation only, not in the live pipeline).
RESULTS_WEAPON_YOLO: Path = RESULTS_DIR / "09_weapon_yolo"
#: "Gun held by a person" rule: gun boxes gated by COCO RF-DETR Nano person boxes (evaluation only).
RESULTS_WEAPON_PERSON: Path = RESULTS_DIR / "10_weapon_person"

#: RLVS train/val/test split the checkpoints were trained with (notebook section 2).
SPLITS_CSV: Path = RESULTS_RLVS_FINETUNE / "splits.csv"

#: Shared contract every emitted payload is validated against.
SCHEMA_PATH: Path = REPO_ROOT / "docs" / "interface-contracts" / "comp1_to_comp3.schema.json"

# ---------------------------------------------------------------------------
# Function 2 — post-detection response (response_policy.py / response.py)
# ---------------------------------------------------------------------------

#: risk_category values that are always blocked (never just blurred).
BLOCK_CATEGORIES: frozenset[str] = frozenset({"explicit_visual", "self_harm_imagery"})

#: "violence" payloads at or above this confidence are blocked, below it blurred.
#: Also the confidence that overrides a user's dismissal (see DISMISS_GRACE_S).
#: Neyman–Pearson (Neyman & Pearson 1933; Scott & Nowak 2005): the lowest threshold whose
#: false-alarm rate on the SAFE screen-validation composites is ≤ 1 % (1/112), derived in
#: results/11_thresholds/. Was 0.85 (hand-set) until 2026-12-19.
BLOCK_THRESHOLD: float = 0.95

#: Adult content: P(nsfw) at or above this is flagged AND blocked — there is no
#: blur tier. The payload's risk_category is "explicit_visual" (in BLOCK_CATEGORIES)
#: and context_metadata.category is "adult_content". Bayes rule with equal costs
#: (Elkan 2001) = the model's own argmax over its two classes: 0.5. False alarms at 0.5:
#: 0/312 safe screens (results/06_adult_false_alarms/) and 0/166 hard negatives
#: (results/08_hardneg_eval/) — 0/478. Recall cannot be measured (no adult positives, by
#: policy). Was 0.80 (hand-set) until 2026-12-19; see results/11_thresholds/.
ADULT_BLOCK_THRESHOLD: float = 0.50

#: Weapon: RF-DETR gun score at or above this flags the frame (whole screen). The
#: trigger is V2 ≥ THRESHOLD OR gun ≥ WEAPON_GUN_THRESHOLD. A weapon-only frame is
#: always BLURRED, never blocked: payload risk_category "violence",
#: context_metadata.category "weapon". Evaluation: results/09_weapon_yolo/weapon_rule.md.
#: Kept: Neyman–Pearson at 5 % false alarms of the gun alone on safe + hard-negative
#: validation screens (website split) gave 0.69 — results/11_thresholds/.
WEAPON_GUN_THRESHOLD: float = 0.70

#: The overlay stays up at least this long after the LAST flagged payload.
MIN_HOLD_S: float = 5.0

#: …and only hides once this many consecutive frames were safe.
CLEAR_FRAMES: int = 2

#: After the user dismisses the overlay, the same incident (session_id) does not
#: re-show it for this long — unless a payload reaches BLOCK_THRESHOLD.
DISMISS_GRACE_S: float = 10.0

#: End-to-end latency log (frame captured → payload → overlay visible).
E2E_LATENCY_JSON: Path = RESULTS_FUNCTION2 / "e2e_latency.json"

#: What the monitor does while the overlay is visible but could NOT be excluded
#: from screen capture (capture_exclusion.exclude_from_capture() returned False —
#: Linux, Windows < 10 2004). Captures would then contain the overlay, so:
#:   "pause" — skip classification while the overlay is up; after MIN_HOLD_S,
#:             briefly hide it, capture ONE frame, re-show it at once, and clear
#:             the incident if that frame is safe (content may show for ~0.1–0.3 s).
#:   "off"   — classify anyway (frames will contain the overlay; not recommended).
#: Has no effect where exclusion works (verified on macOS).
CAPTURE_EXCLUSION_FALLBACK: str = "pause"
