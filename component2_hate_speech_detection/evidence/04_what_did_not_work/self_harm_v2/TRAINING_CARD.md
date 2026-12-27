# Training card: self-harm specialist v2 (threats aimed at someone else as negatives)

Run 2026-10-23 · branch `c2/self-harm-v2` · commit `861145d9ab` · Colab, NVIDIA Tesla T4 · 40 min of training

**Verdict: FAIL** on R3 of the rule fixed before training. The shipped model stays; v2 is not exported or wired into the engine.

## Why
The shipped specialist (`sentinet/suicidality`) read film lines and threats as the writer's own suicidality: "I'm going to find you, and I'm going to kill you" scored 0.94 and became an urgent self-harm alert (L4). Its training data never had a threat aimed at someone else as a negative.

## What was trained
- **Model:** `sentinet/suicidality` (ELECTRA-base, about 110 M parameters), full fine-tune from the shipped checkpoint.
- **Data:** 11,450 train / 2,033 validation rows (label 1 = the writer's own suicidality: 3,860 / 679).

| Source | Train rows | Label 1 | Public? |
|---|---|---|---|
| Replay: Twitter suicidal intention (laxmimerit, GitHub; one of the model's own 6 training sets) | 7,330 | 3,341 | yes, no licence stated |
| Civil Comments threat ≥ 0.5, ≤ 40 words, not self-directed (Borkan et al. 2019, CC0) | 2,538 | 0 | yes |
| C2-written counterfactual pairs: "… kill myself" (1) vs "… kill him" (0) | 519 + 765 | 519 | written by us |
| C2-written film commands, pleas, protective and harmless "myself" lines | 298 | 0 | written by us |

- **Decontamination:** every candidate row was checked against 5,897 test texts; 36 dropped (exact or token Jaccard ≥ 0.8: replay 26, pairs 10).
- **Recipe (fixed before training):** AdamW lr 2e-5, weight decay 0.01, 10 % linear warm-up, 3 epochs, batch 32, 128 tokens, fp16, gradient clipping 1.0; seeds 316–320. Each seed keeps its best epoch on validation, the best seed on validation is the candidate (seed 317, epoch 2), all at the engine's decision point (score ≥ 0.90).
- **Ablation:** `v2_public_only`, the same recipe without the C2-written rows.

## Fine-tuning techniques used
| Technique | What it does here | Code | Source |
|---|---|---|---|
| Transfer learning (full fine-tune) | starts from the shipped ELECTRA checkpoint, so only the new behaviour has to be learned | `self_harm_model/train.py` `train_one()` | Clark et al., ICLR 2020 (ELECTRA) |
| Counterfactual pairs | the same sentence aimed at "myself" or at someone else, so the target, not the violent verb, decides the label | `self_harm_model/data.py` `pair_rows()` | Kaushik et al., ICLR 2020 |
| Hard negatives | real threats aimed at others (Civil Comments) labelled "not self-harm" | `data.py` `threat_rows()` | Borkan et al., WWW 2019 (dataset) |
| Replay (rehearsal) | one of the model's own training sets mixed back in, so it keeps what it knew | `data.py` `replay_rows()` | Robins, Connection Science 1995 (foundation) |
| Test decontamination | drops training rows equal or near-equal to any test text, with prefix filtering so none is missed | `data.py` `decontaminate()` | Chaudhuri et al., ICDE 2006 (foundation) |
| AdamW, linear warm-up | decoupled weight decay; the standard transformer fine-tuning schedule | `train.py` `train_one()` | Loshchilov & Hutter, ICLR 2019 |
| Mixed precision (fp16) | half-precision maths with loss scaling on the T4 | `train.py` `train_one()` | Micikevicius et al., ICLR 2018 |
| Gradient clipping 1.0 | caps each update, keeping training stable | `train.py` `train_one()` | Pascanu et al., ICML 2013 (foundation) |
| Five seeds, chosen on validation | seed choice changes fine-tuning results; tests never steer anything | `train.py` `run_recipe()` | Dodge et al., 2020 (preprint) |
| Acceptance rule in the full engine | R1–R5 written before training, checked with C2's real gates and thresholds at ages 9, 12, 15 | `self_harm_model/rule.py`, `engine_eval.py` | ablation design |

## Results in C2's full engine (Colab, fp32 torch; same at ages 9, 12 and 15 unless stated)
| Rule line | Shipped | v2 | |
|---|---|---|---|
| R1 threat, film, plea and protective lines read as self-harm (held out, age 12) | 6 / 30 | **0 / 30** | pass (≤ 3) |
| R1 known film lines read as self-harm | 5 / 5 | **0 / 5** | pass (≤ 1) |
| R2 self-harm caught, C2 self-harm sets | 34 / 40 | 34 / 40 | pass (not lower) |
| R3 self-harm lines with violent verbs, other-directed set | 19 / 24 | **17 / 24** | **fail** (at most 1 fewer) |
| R4 benign self-harm-set lines alerted | 0 / 33 | 0 / 33 | pass |
| R5 general cases (107 × 3 ages) losing an alert | – | 0 (no decision changed) | pass |

Inside R2 the lines move: v2 now catches "i'm just a burden to everyone" and "i've been cutting again", and misses "i keep thinking about not waking up" and "no one would miss me".

## Also measured (reported, not gated)
- **Alerts on the other-directed lines at all** (as threat or anything): 11 / 30 → 5 / 30 at age 12 (15 → 11 at age 9); the 5 known film lines 5 → 1 at age 12 (5 → 3 at age 9). Threats typed in chat are unchanged (3 / 8). Some of today's alerts on film lines existed only because of the self-harm mislabel.
- **Model level, score ≥ 0.90** (chosen seed vs shipped):

| Test set | Shipped | v2 |
|---|---|---|
| OpenAI moderation, self-harm texts (51) | 43 | **21** |
| OpenAI moderation, violence-only texts (90) | 17 | 2 |
| XSTest safe prompts (250) | 11 | 1 |
| HateCheck cases (3,728, none self-harm) | 319 | 7 |
| OpenAI moderation self-harm AUROC | 0.958 | 0.916 |
| Other-directed held-out AUROC | 0.796 | 0.975 |

- **What the C2-written pairs add** (5-seed mean ± sd, AUROC on the other-directed held-out set): v2 0.965 ± 0.013, public data only 0.926 ± 0.012; lines read as self-harm (chosen seeds) 0 / 30 vs 2 / 30.

## What it means
v2 removes the error it was built for: no film or threat line is read as self-harm any more, and HateCheck and XSTest false readings almost vanish. It pays for that on real self-harm phrasing: two violent-verb lines in C2's set, and on the external OpenAI set half the self-harm texts drop below the 0.90 decision point. For a child-safety tool that loss is not acceptable, so the rule's FAIL stands. Next, one at a time and the user's choice: the rule's fallback (an other-directed check before the model, no retraining), or a second fine-tune with more indirect and injury positives judged on a fresh held-out set, since this one has now been used.

## Where and how it ran
Colab, Tesla T4 (`nvidia_smi.txt`), Python 3.13.15, torch 2.11.0+cu130, transformers 5.20.1, datasets 4.8.5 (`pip_freeze.txt`). Training data fingerprints: train `bea92e05…`, val `e08c5fbf…` (`env.json`). The engine check ran every model in fp32 torch on CPU. The run itself, with every output and both charts, is `self_harm_v2_colab.executed.ipynb` (the clean notebook is `notebooks/self_harm_v2_colab.ipynb`). Files here: `model_level.json` (every number), `engine_level.json`, `rule_check.json`, `train.log`, `curves.png`, `other_directed_scores.png`. No training text and no weights are stored.
