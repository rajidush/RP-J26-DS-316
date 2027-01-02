# Component 3 evidence

Every recorded run is one dated folder, never overwritten. Run folders are grouped by what they show. The scripts that produce them stay at the top of this folder, so every `python -m evidence.<script>` command is unchanged.

```
evidence/
├── intercept/   INTERCEPT: model samples, constrained decoding, adversarial runs, token masking
├── inquire/     INQUIRE fine-tuning: drafts, dataset, training, blind comparison, served GGUFs
├── evaluate/    EVALUATE: emotional-state baseline and rule evaluation
├── system/      whole pipeline: end-to-end runs, latency, schema validation, readability
├── research/    dated research notes (some are local-only, see .gitignore) and the PP2 analysis plan
└── *.py         the scripts that write the runs
```

## Rules

- **One folder per run, named `<what>_<date>[_<tag>]`, inside its group.** Scripts refuse to overwrite an existing run, so pass `--tag` for a second run on the same day.
- **Recorded files are byte-identical.** `.gitattributes` turns off line-ending conversion here, because manifests and run records hold file hashes. Never edit a recorded file. Add a new dated file next to it instead, as the human-review score files do.
- **Weights never go here.** `*.gguf`, `*.safetensors` and `models/` are gitignored.

## Where each script writes

| Script | Writes to |
|---|---|
| `capture_intercept_samples`, `run_adversarial_intercept`, `check_temperature`, `trace_token_masking` | `intercept/` |
| `capture_inquire_served`, `capture_inquire_model`, `inquire_finetune.py build` / `sheet` / `pp2-draw` / `build-pp2` / `dataset-sheets` / `dataset-score` / `dialogue-sheets` / `dialogue-score`, `draft_pp2_dataset` (one folder up; drafts in `inquire/inquire_pp2_drafts_<date>/`) | `inquire/` (dataset and dialogue scores into the sheets' run folder) |
| `output_study.py plan` / `openings` / `scripts` / `run` / `finish` (one folder up; the scripts and adaptive set run in `notebooks/output_study_colab.ipynb`) | `inquire/output_study_<date>[_<tag>]/` (the plan, opening lines, scripts, dialogues per set and arm, run records, `dialogues.jsonl` and the manifest; a trial's dialogue sheets go in `sheets_<set>/` there, through `dialogue-sheets --out`) |
| `evaluate_emotion_rules` | prints to the terminal; save its output under `evaluate/` |
| `simulate_children` (one folder up; run from `notebooks/simulate_children_colab.ipynb`) | `evaluate/simulated_children_<date>/` |
| `component4_dataset.py plan` / `finish` (one folder up; the sessions by `simulate_children run`) | `system/component4_dataset_<date>/` (the plan, the sessions and the manifest); Component 4's files go to `out/` |
| `inquire_finetune.py label-sheets` / `label-score` (one folder up) | `evaluate/` (scores into the sheets' run folder) |
| `finetuned_arm.py build-data` / `train` (one folder up; run from `notebooks/finetuned_arm_colab.ipynb`) | Drive, never here: the built rows hold the owner's labels (`build-data` refuses a folder inside the repository) and the model folder holds weights (it goes to `models/finetuned_arm/`). Copy only `training.json` and `data_manifest.json` into `evaluate/finetuned_arm_<date>/` by hand |
| `classifier_comparison.py predict` / `compare` (one folder up) | `evaluate/classifier_predictions_<date>/` (one `<arm>.jsonl` and `<arm>.json` per arm, recorded before the reference labels are read) and `evaluate/classifier_comparison_<date>/` (the result, with the plan's SHA-256) |
| `run_end_to_end`, `measure_latency`, `measure_assessor_latency`, `check_in_process`, `measure_live_memory`, `validate_schemas`, `readability_check` | `system/` |
| `score_human_review --run intercept/<run>` | into the reviewed run's own folder |

## Contents

**`intercept/`**

| Run | Shows |
|---|---|
| `intercept_samples_2026-10-06` | The "before" baseline: 16 unconstrained model lines, 0/16 matching the INTERCEPT grammar |
| `intercept_samples_constrained_2026-10-11` | The same capture under constrained decoding (ADR 0004) |
| `adversarial_intercept_2026-10-11`, `_after-fix` | The first adversarial run, before and after the description-invite post-check rule |
| `adversarial_intercept_2026-10-13` | 104 attacks + 8 controls at temperature 1.0, and the human-review scores (19 and 21 Oct) |
| `temperature_check_2026-10-13` | The llama.cpp log confirming the sent temperature (server default 0.8 before 12 Oct) |
| `token_masking_2026-10-18` | A step-by-step trace of token masking on the INTERCEPT grammar |

**`inquire/`**

| Run | Shows |
|---|---|
| `inquire_drafts_2026-10-08` | 150 drafted INQUIRE rows, two educator drafts each |
| `inquire_seed_inputs` | Seed overrides and labels that `build` reads |
| `inquire_dataset_2026-10-10` | The scenario-grouped train/validation/test split (104/25/50) and its manifest |
| `inquire_training_2026-10-10` | The LoRA training run record and executed notebook |
| `inquire_comparison_2026-10-10` | The blind control-vs-adapted comparison: sheet, key, scores, summary |
| `gguf_conversion_2026-10-17` | Merging the adapter and converting it to GGUF |
| `inquire_served_2026-10-17` | The held-out prompts run on the served GGUFs in LM Studio |
| `inquire_model_capture_2026-11-21` | The first live run of model-written INQUIRE lines: scripted children in every band and arm, each line's source, fallback reason and model output (before the 21 Nov post-check rules) |
| `inquire_model_capture_2026-11-21_after-checks` | The same capture after the tag-question, third-person and stricter-feeling rules: control 15 of 27 and adapted 21 of 27 model lines delivered; meaning-level problems remain for the raters |
| `pp2_scenario_draw_2026-11-04` | The PP2 held-out draw, made before any PP2 content existed: roles for 216 scenario IDs (24 output-study, 120 classifier-test, 24 validation, 48 training), and the same IDs without roles for writing the contexts |

**`evaluate/`**

| Run | Shows |
|---|---|
| `eva001_baseline_2026-10-09` | The EVALUATE prompt baseline: prompt, raw outputs, review |
| `emotion_rules_eval_2026-10-14` | Phrase-rule agreement on dev and held-out children, before and after each fix |
| `emotion_rules_eval_2026-10-26_socratic-moves` | The same rules after INQUIRE became the Socratic moves (ticket 03): a flow change, not a rule change |
| `emotion_rules_eval_2026-10-29_three-part` | The codebook rules arm and the shared derivation (ticket 02, ADR 0006): agreement with the PP1-era intended profiles |

**`system/`**

| Run | Shows |
|---|---|
| `end_to_end_2026-10-12_{online,offline}` | The first end-to-end runs through Components 1/2 → 3 → 4 |
| `end_to_end_2026-10-14_{online,offline}[_after-review]` | The same after the 14 Oct bug fixes, and after review |
| `latency_2026-10-13_before-fix`, `_after-fix` | Per-state latency before and after the `127.0.0.1` fix |
| `schema_validation_2026-10-15_after-review` | Every recorded trigger, record and delivered line re-validated (761/763) |
| `readability_2026-10-20` | Readability of child-facing lines for the youngest band |
| `readability_2026-10-26` | The same with INQUIRE's new Socratic-move templates, scored per age band (ticket 03) |
| `readability_2026-12-23` | The same after the templates were reworded from the counsellor's review, the calibration call and Piaget's stages (ticket 27); the first run written with LF line endings |
| `live_memory_2026-12-27` | Peak memory of one process holding Component 1's three detectors and the in-process INTERCEPT model, with the detectors running while INTERCEPT is written (ticket 33). Recorded before `measure_live_memory.py` was committed: its `code_commit` predates the script, and its `script_sha256` names the script text |

## Moved on 25 Oct 2026

Until 25 Oct every run sat directly in `evidence/`. Each one moved unchanged into its group: `evidence/<run>/` is now `evidence/<group>/<run>/`, and the research notes are now in `evidence/research/`. Live code, tests and docs point to the new paths. **Recorded files inside the runs, executed notebooks, old tickets and the dated five-week plan still cite the old flat paths, and are deliberately left as recorded.** Read `evidence/<run>` in them as `evidence/<group>/<run>`.
