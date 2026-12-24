# Component 1 — experiment results

One folder per experiment, in the order they were run. Every number below is
copied from the file named in the last column. Colab files (sections 1–15 of
`notebooks/finetune_violence.ipynb`) were downloaded from
`MyDrive/pp1_component1/outputs/` (sections 1–14) and `…/results/` (section 15);
the rest were produced locally by the scripts in `src/` (paths in `src/config.py`,
`RESULTS_*`).

**Models.** **P** (pretrained) = `jaranohaal/vit-base-violence-detection` (ViT-base,
trained by its author on RLVS frames); locally `models/violence-vit-pretrained-hf`
(`config.PRETRAINED_MODEL_DIR`, converted by `src/convert_pretrained.py`, no training).
**V1** = `models/violence-vit-screen-ft-v1`, P fine-tuned on full-frame RLVS images (01;
`config.RLVS_FT_V1_MODEL_DIR`; deployed until V2; called "ft-v1" / "A" in older files).
**V2** = `models/violence-vit-screen-ft-v2`, P fine-tuned on screen composites + tiles
(04; now `config.MODEL_DIR`; called "ft-v2" / "B" in older files). RLVS splits: 7751 train / 1661 val / 1661 test
frames (`01_rlvs_finetune/splits.csv`, seed 42).

| folder | experiment | date | model | data | headline result | main file |
|---|---|---|---|---|---|---|
| [`00_week1_baseline/`](00_week1_baseline/) | Week 1 sanity check of the pretrained checkpoint (`src/baseline_eval.py`) | 2026-10-06 | pretrained (timm `vit_base_patch16_224`) | 60 local images in `data/val/` (30 violence / 30 non-violence) | accuracy 0.9833 (59/60; violence 29/30, non-violence 30/30) | `baseline_accuracy.json` |
| [`01_rlvs_finetune/`](01_rlvs_finetune/) | First fine-tune on RLVS frames (notebook §1–12) | 2026-10-07 | P → **V1** (last 2 blocks, lr 3e-5, 5 epochs) | RLVS, 7751 / 1661 / 1661 | RLVS test: P (baseline) acc 0.996 / F1 0.997 → V1 acc 0.991 / F1 0.991 (−0.5 pp); local inference 47.6 ms median (M1, mps) | `before_after.md` |
| [`02_param_sweep/`](02_param_sweep/) | Parameter sweep (§13) + threshold sweep (§14) | 2026-10-08 | 6 fresh fine-tunes of the pretrained model, 3 epochs each | RLVS val (selection) / test (scored once) | best on val: head_only (val F1 0.9937) → test F1 0.9954, vs baseline 0.9966; thresholds for val recall ≥ 0.99: P 0.85, V1 0.45 | `sweep_results.md` |
| [`03_screen_eval_pretrained/`](03_screen_eval_pretrained/) | Screen-style test set, whole screen vs region tiles (`src/eval_screens.py`) — **folder name is historical: the model was V1, not P** | 2026-10-14 | **V1** (the file's `model_dir`) | screen test: 416 composites + 104 pages | full frame recall 0.019 / F1 0.038; tiles recall 0.361 / F1 0.503, 15 false alarms / 312 safe; inference 46.0 ms full, 202.5 ms tiles (median, live frames) | `screen_eval.md` |
| [`04_screen_finetune/`](04_screen_finetune/) | Screen fine-tuning (§15), sweep of 3 runs; leakage check of the training set | 2026-10-20 | P → **V2** (u4_lr3e-5: last 4 blocks, lr 3e-5, 3 epochs) | 6181 screen train images + RLVS train frames (40 % of each epoch); screen val 1078 | screen val @0.5: P 0.895 / R 0.693 / F1 0.781, RLVS val acc 0.9922; max-F1 threshold 0.25 (F1 0.816); leakage check: all 15 checks pass | `screen_finetune_sweep.md` |
| [`05_model_comparison/`](05_model_comparison/) | P vs V1 vs V2 on the screen test set + RLVS test, and the deployment decision (`src/compare_models.py`) | 2026-10-21 | P, V1, V2 @0.5 (V2 @0.25 for reference) | screen test (520) + clean subset (242); RLVS test 1661 | whole screen @0.5, recall (full set): P 0.010, V1 0.019, V2 0.548; tiles: P 0.337, V1 0.361, V2 0.880; RLVS test acc P 0.9964, V1 0.9910, V2 0.9928. Pre-set tiles-vs-tiles rule rejected V2 + tiles (FPR 0.189 > 2× V1's 0.048). **Deployed: V2 whole screen (default mode)** — vs V1 + tiles: recall 0.548 vs 0.361 (full), 0.508 vs 0.230 (clean), FPR 1.93× / 1.44×, 4.7× faster; V2 + tiles = strict mode | `model_comparison.md` |
| [`06_adult_false_alarms/`](06_adult_false_alarms/) | False alarms of the adult content model on SAFE screens only (`src/eval_adult_safe.py`) | 2026-11-30 | `Falconsai/nsfw_image_detection` (pretrained, no training), whole screen | the 312 safe screens of the screen test set (104 scraped pages + 208 non-violence composites); no adult images | **0 / 312 false alarms at 0.5 and at 0.8** (rate 0.0 %; highest P(nsfw) 0.0111, median 0.0003); 59.4 ms mean / 57.0 ms median per check (Apple M1, mps) | `adult_false_alarms.csv` |
| [`07_shooting_eval/`](07_shooting_eval/) | Shooting TEST set: recall of P / V1 / V2 on screens showing shooting (`src/eval_shooting.py`); leakage check (`src/check_shooting_leakage.py`) | 2026-12-09 (first run 2026-12-02, 21 screens) | P, V1, V2 @0.5, whole screen + tiles | 38 plain screenshots (game 12, movie 16, news 10; aiming 30, firing 8), kept from 199 captured of 69 URLs in `urls_shooting.txt`; XD-Violence composites pending | recall whole screen: P 0/38, V1 0/38, **V2 2/38 (0.05, 95 % CI 0.01–0.17)**; tiles: P 9/38, V1 6/38, **V2 14/38 (0.37, 0.23–0.53)**; V2 tiles by type: game 7/12, movie 6/16, news 1/10; firing 2/8, aiming 12/30. Leakage: all 14 checks pass | `shooting_eval.md` |
| [`08_hardneg_eval/`](08_hardneg_eval/) | Hard-negative SAFE test set: false alarms of P / V1 / V2 and the adult model on safe pages with skin / bodies / guns not in use (`src/eval_hardneg.py`); leakage check (`src/check_hardneg_leakage.py`) | 2026-12-13 (first run 2026-12-09, 168 screens, violence models only) | P, V1, V2 @0.5, whole screen + tiles; adult `Falconsai/nsfw_image_detection` @0.5 and @0.8 (whole screen); deployed = V2 whole screen ≥0.5 OR adult ≥0.8 | 166 safe screenshots of 77 URLs in `urls_hardneg.txt` (swimwear+beach 36, other skin 81, guns not in use 49) | **adult: 0/166 at 0.5 and at 0.8** (95 % CI 0–2.3 %; swimwear 0/18, beach 0/18, art 0/15; highest P(nsfw) 0.160); violence whole screen: P 2/166 (1.2 %), V1 1/166 (0.6 %), **V2 16/166 (9.6 %)**, swimwear+beach V2 4/36 (11.1 %); tiles: P 15.1 %, V1 12.7 %, **V2 30.1 %**; **deployed 16/166 (9.6 %)** — all from V2. Leakage: all 24 checks pass | `hardneg_eval.md` |
| [`09_weapon_yolo/`](09_weapon_yolo/) | Pretrained weapon detectors on screens, alone and combined with V2 (`src/eval_weapon_yolo.py`; evaluation only, not in the live pipeline; packages in `requirements-eval.txt`) | 2026-12-16 | YOLOv8n gun (Subh775/Firearm_Detection_Yolov8n, 3,011,043 params, imgsz 640) and RF-DETR Nano threat (Subh775/Threat-Detection-RFDETR, 30,157,870 params, 384 px); conf 0.25 / 0.5; whole screen + tiles; rules a) gun alone, b) gun AND V2 ≥ 0.2, c) V2 ≥ 0.5 OR (gun AND V2 ≥ 0.2) | shooting 38 (recall), hard negatives 166 + safe 312 (false alarms) | best single point **RF-DETR whole screen, gun ≥ 0.5: recall 28/38 (0.74, 0.58–0.85)**, false alarms hard negatives 8.4 %, guns not in use 18.4 %, safe 13.1 % (composites 39/208, scraped 2/104); YOLO whole screen 0.5: recall 0.42, FA 13.9 % / 24.5 % / 7.0 %. Rules b / c cut recall to 8–21 % (V2 scores on shooting screens are mostly < 0.2). V2 alone: recall 0.05, FA 9.6 % / 9.3 %. ms per check (median, mps) whole / tiles: YOLO 19 / 102, RF-DETR 66 / 261, V2 56 / 185. **Follow-up 2026-12-19** (`src/check_weapon_boxes.py`, `src/eval_weapon_rule.py`): RF-DETR id 1 = Gun confirmed on box drawings; 38 of the 39 safe-composite false alarms box something inside the pasted RLVS frame (violins, guitars, a bow, people), the 2 scraped ones a LEGO Star Destroyer and a dark hill ridge. OR rule V2 ≥ 0.5 OR gun ≥ t, whole screen: t 0.6 → shooting 24/38 (0.63), fights 118/208 (V2 alone 114), hard negatives 16.3 %, safe 16.4 % (scraped 3/104 = V2 alone); t 0.8 → 18/38, fights 114/208, 13.2 %, 11.5 % (`weapon_rule.md`) | `weapon_yolo.md`, `weapon_rule.md` |
| [`10_weapon_person/`](10_weapon_person/) | "Gun held by a person": an RF-DETR gun box counts only if it is near a person box (`src/eval_weapon_person.py`; evaluation only) — **tested, not adopted** | 2026-12-19 | gun: RF-DETR Nano threat (live weapon model); person: COCO RF-DETR Nano from the rfdetr package (Apache 2.0, 30,467,298 params, 384 px), person class only, conf ≥ 0.3 / 0.5; gating: overlap or touch (IoU > 0), or gun-box centre in the person box +10 % / +25 %; rule V2 ≥ 0.5 OR held gun ≥ t (t 0.5 / 0.7), whole screen | shooting 38 (recall), guns not in use 49, hard negatives 166, safe 312 (false alarms) | best variant (overlap, person ≥ 0.3, t 0.7) vs current V2 ≥ 0.5 OR gun ≥ 0.7: shooting 23/38 = current (0.61, 0.45–0.74); guns not in use 7/49 vs 10/49 (14.3 % vs 20.4 %); hard negatives 20/166 vs 23/166 (12.0 % vs 13.9 %); safe 46/312 = current (14.7 %). Centre gating loses news screens (2–4/10 vs 7/10). **Not adopted:** it only removes 3 of the 12 gunshop false alarms (6 → 3), within the 95 % intervals; the safe-composite false alarms are objects held by people (violins, guitars), so the gate cannot remove them; and it adds ≈ 61 ms per check (median, mps; gun model 60 ms) | `weapon_person.md` |
| [`11_thresholds/`](11_thresholds/) | Thresholds derived on VALIDATION data by published criteria, reported on separate TEST data (`src/derive_thresholds.py`) — **adopted 2026-12-19**: V2 block 0.85 → 0.95, adult block 0.80 → 0.50; V2 blur 0.5 and weapon 0.70 kept | 2026-12-19 | V2 (deployed), RF-DETR gun, adult `Falconsai/nsfw_image_detection`; whole screen; 0.01 grid, ties → lowest | V2: screen VAL split of the fine-tune, 224 whole-screen composites (112/112) → test 520 (208 violent / 312 safe). Weapon / adult: 38 shooting + 166 hard negatives + 312 safe split by WEBSITE (121 sites, seed 7, stratified by type) into val / test halves | V2 blur: Bayes rule equal costs (Elkan 2001) **0.5** → test recall 54.8 % (114/208, 48.0–61.4 %), false alarms 9.3 % (29/312, 6.6–13.0 %); max F1 and Youden's J both 0.25 → 70.7 % / 17.6 % (not adopted). V2 block: Neyman–Pearson ≤ 1 % on safe val → **0.95** (val 1/112) → test violent blocked 26.9 % (56/208), safe blocked 1.9 % (6/312, 0.9–4.1 %); ≤ 2 % → 0.90; hand-set 0.85: 37.5 % / 3.5 %. Weapon: Neyman–Pearson 5 % of the gun alone → 0.69 (0.70 kept) → test shooting recall 12/19 (41–81 %), false alarms of the rule 11.7 % (28/239); for the whole OR rule 5 % is infeasible (V2 alone 13.8 % on val). Adult: Neyman–Pearson 1 % → 0.03 (not adopted: no positives); Bayes rule / argmax **0.50** adopted: 0/478 false alarms on safe + hard negatives (0–0.8 %); recall not measurable | `thresholds.md` |
| [`function2/`](function2/) | Function 2 (response overlay): end-to-end latency (`run_monitor.py --respond`), test output | 2026-10-14 | V1 (`config.MODEL_DIR` then), strategy `tiles+motion` | 2 mock + 4 live overlay appearances; 106 tests | capture → overlay visible: mock blur 275.4 ms, mock block 41.1 ms; the 4 live records have confidence 0.0034–0.005, i.e. a forced test setting, not real detections; 106 passed | `e2e_latency.json` |

## What is in each folder

- **00_week1_baseline** — `baseline_accuracy.json`.
- **01_rlvs_finetune** — `splits.csv` (§2), `baseline_metrics.json` (§4),
  `training_curves.png` (§7), `finetuned_metrics.json` (§9), `before_after.csv/.md`,
  `confusion_matrices.png`, `misclassified_test.png` (§10), `training_info.json` (§12;
  identical to the copy inside `models/violence-vit-screen-ft-v1/`), `latency.json`
  (local `src/detector.py --benchmark 20`). The 20 Oct re-run of §3–14 on Colab
  reproduced the same metrics; this folder keeps the 7 Oct files that match V1.
  "Baseline" in these files = P.
- **02_param_sweep** — `sweep_results.csv/.md/.png`, `sweep_best_on_test.csv` (§13);
  `threshold_sweep_val.csv`, `threshold_sweep.png`, `threshold_chosen_test.csv` (§14).
- **03_screen_eval_pretrained** — `screen_eval.json/.md`, `screen_eval_predictions.csv`,
  `screen_eval_examples.png` (violent examples blurred), `latency_regions.json`
  (`src/run_monitor.py --benchmark 20`), and a `README.md`. The folder name is
  historical: the model evaluated was **V1**, `config.MODEL_DIR` at the time, not P.
- **04_screen_finetune** — `screen_finetune_info.json`, `screen_finetune_sweep.csv/.md/.png`,
  `screen_finetune_thresholds.csv/.png` (§15e–g); `screen_train_leakage.json`
  (`src/check_leakage.py`). The screen test set was not used.
- **05_model_comparison** — `model_comparison.md/.json`; `runs/` holds the eight
  `eval_screens.py` runs it reads: `P_t0.50_*` (P), `A_t0.50_*` (= V1) and
  `B_t0.50_*` / `B_t0.25_*` (= V2) — the A/B file names are from the first version
  of the report and are kept unchanged.
- **06_adult_false_alarms** — `adult_false_alarms.csv` (one row per threshold × source:
  safe screens, false alarms, rate, max P(nsfw), ms per check),
  `adult_false_alarms_predictions.csv` (P(nsfw) and flags per image) and
  `adult_false_alarms.json` (model, labels, device, machine, command). Only false
  alarms were measured: no adult images exist in the project, so recall is unknown.
  With 0 / 312, the 95 % upper bound on the false-alarm rate is about 1 % (rule of
  three, 3/312).
- **07_shooting_eval** — `shooting_eval.csv` (recall per model × strategy × type × shot, with
  95 % Wilson intervals), `shooting_eval_predictions.csv`, `shooting_eval.json` (score
  distributions, missed files), `shooting_eval.md`, `shooting_leakage.json`. TEST ONLY: the
  shooting pages are an approved exception to the no-violent-scraping rule and must never be
  used for training (see `data/screens/README.md`). Recall only — no negatives in this set.
- **08_hardneg_eval** — `hardneg_eval.csv` (false alarms per detector × threshold × group:
  all, swimwear+beach, other skin, guns not in use, and each type — with 95 % Wilson
  intervals), `hardneg_eval_predictions.csv`, `hardneg_eval.json` (score distributions,
  flagged files), `hardneg_eval.md`, `hardneg_leakage.json`. TEST ONLY; every screen is
  safe, so only false alarms are measured. Includes the adult model at 0.5 / 0.8 and a
  "deployed" row (V2 whole screen ≥ 0.5 OR adult ≥ 0.8; its threshold column shows 1.0
  because that row's score is a 0/1 flag).
- **09_weapon_yolo** — `weapon_yolo.csv` (recall / false-alarm rate per detector × strategy ×
  conf × rule × set × group, with 95 % Wilson intervals), `weapon_yolo_predictions.csv` (every
  screen × strategy: V2, YOLO gun, RF-DETR gun / explosive / grenade / knife scores, ms),
  `weapon_yolo.json` (parameter counts, timings, flagged / detected files), `weapon_yolo.md`.
  RF-DETR loaded with `torch.load(weights_only=True)` (allow-list `argparse.Namespace` only);
  the YOLO checkpoint was opcode-scanned before loading. RF-DETR class ids follow the model
  card (its saved class_names list is offset by one). Explosive is reported separately.
  `weapon_rule.csv/.json/.md` + `weapon_rule_predictions.csv` (the 208 violent composites):
  the OR rule V2 ≥ 0.5 OR RF-DETR gun ≥ t (t 0.5–0.8), whole screen. `check_boxes/` (git-ignored:
  scraped / violent images) holds box drawings from `src/check_weapon_boxes.py` and `boxes.csv`.
  `live_rule_hardneg.csv/.md` + `live_rule_hardneg_files.csv` (`src/eval_live_rule_hardneg.py`):
  the live rule (V2 ≥ 0.5 OR adult ≥ 0.8 OR gun ≥ 0.7) replayed on the 166 hard negatives from
  saved scores through the pipeline's own combine / payload / decide code, per type and per
  screen. With the thresholds adopted 2026-12-19 (block 0.95, adult 0.50): 23/166 (22 blur,
  1 block; V2 16, gun 7, adult 0); first run with block 0.85 / adult 0.80: 23/166 (18 blur, 5 block).
- **10_weapon_person** — `weapon_person.csv` (every rule × gating × person conf × t × set ×
  group, with 95 % Wilson intervals), `weapon_person_boxes.json` (every gun / person box ≥ 0.05
  per screen, V2 score, ms — `--from-boxes` recomputes without the models), `weapon_person.json`
  (model hashes, parameter counts, timings, what the gate changes), `weapon_person.md`. The COCO
  person weights (`models/rfdetr-nano-coco/`, not in git) are checked against rfdetr's published
  MD5 and our pinned SHA-256, opcode-scanned, then loaded with `weights_only=True` (allow-list
  `argparse.Namespace` only). Tested, not adopted.
- **11_thresholds** — `thresholds.md` (criteria, formulas, references; validation and test numbers
  with 95 % Wilson intervals), `thresholds.csv` / `.json` (every threshold row), `split.csv` (the
  website split: set, file, site, val / test half), `v2_val_scores.csv` (V2 on the 224 val
  composites; `--from-scores` re-runs without the model). The "current (hand-set)" rows are the
  values before 2026-12-19 (0.5 / 0.85 / 0.7 / 0.8), fixed in the script so re-runs reproduce them.
- **function2** — `e2e_latency.json` (one record per overlay appearance: frame captured → payload → overlay visible; `config.E2E_LATENCY_JSON` appends here) and `pytest_output.txt` (Function 2 branch test run, 106 passed). Merged from `main` (Function 2 branch).

## Caveats

- The screen test set's 300 RLVS frames come from all three RLVS splits (203 train,
  48 val, 49 test), so V1 trained on most of them; the **clean subset** in 05 keeps
  only composites whose frames are RLVS val/test. P's training data is only documented
  as "RLVS frames", so it may have seen any of them.
- The screen test set was never used for training or model/threshold selection.

## Adding results

New runs go into an experiment folder, never the `results/` root:
`src/eval_screens.py` evaluates the deployed model (`config.MODEL_DIR`, V2) unless
`--model-dir` is given, writes to `05_model_comparison/runs/<model>_t<thr>_<full|clean>.*`
and refuses to overwrite existing files without `--overwrite`. Start a new numbered folder for a new experiment and
add a row above.
