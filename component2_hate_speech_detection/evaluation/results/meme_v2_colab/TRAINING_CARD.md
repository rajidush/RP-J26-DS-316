# Training card: meme head v2 (trained on what C2 actually reads)

Run 2026-10-23 · branch `main` · commit `44996a59c9` · Tesla T4 · 2 min of training

## What was trained
- **Model:** frozen CLIP ViT-B/32 (`openai/clip-vit-base-patch32 (frozen)`) + Hate-CLIPper align-fusion head, 4,200,449 trainable parameters.
- **v1 recipe:** clean captions only, as the shipped head was trained. **v2:** clean + C2's OCR caption + the meme cut out of a built screenshot.
- **Data:** Hateful Memes, 8,000 train / 500 val / 500 test (dev_seen) memes; 24,000 training rows for v2.
- **Settings (v1's, unchanged):** `{"fusion": "align", "proj_dim": 1024, "pre_layers": 3, "hidden": 1024, "dropout": 0.4, "lr": 0.0001, "weight_decay": 0.0001, "grad_clip": 0.1, "batch_size": 64, "epochs": 20, "patience": 5, "class_weight": false, "rgcl": 0.0, "knn": 0}`; seeds [316, 317, 318, 319, 320].
- **Protocol, fixed before results:** validation chooses everything; test reported once per view; a meme the finder misses scores 0 on the screen view.

## Fine-tuning techniques used
| Technique | What it does here | Code (at the commit above) | Source |
|---|---|---|---|
| Transfer learning with a frozen backbone | CLIP ViT-B/32 turns each image and caption into 512-number features once; only the small head on top is trained | `meme_model/views.py` `embed_views()` | Radford et al., ICML 2021 (CLIP) |
| Hate-CLIPper align fusion | image and text features are projected and multiplied element-wise, so the head sees how picture and caption interact | `meme_model/heads.py` `FusionHead.fuse()` | Kumar & Nandakumar, NLP4PI @ EMNLP 2022 |
| Deployment-matched training views (data augmentation) | each training meme is also shown with C2's own OCR caption and cut out of a built screenshot, the inputs C2 really gets | `meme_model/views.py` `make_views()` | Kirk et al., WOAH 2021 (OCR text hurts meme models in the wild) |
| AdamW with weight decay 1e-4 | optimiser with decoupled weight decay, to limit overfitting | `meme_model/train.py` `train_one()` | Loshchilov & Hutter, ICLR 2019 |
| Dropout 0.4 | randomly drops units while training so the head can't memorise | `meme_model/heads.py` `FusionHead` | Srivastava et al., JMLR 2014 |
| Gradient clipping 0.1 | caps each update's size, keeping training stable | `meme_model/train.py` `train_one()` | Pascanu et al., ICML 2013 |
| Early stopping on validation AUROC (patience 5) | keeps the epoch that scored best on validation, never on test | `meme_model/train.py` `train_one()` | Prechelt 1998 (foundation) |
| Temperature scaling | rescales the scores on validation so 0.7 means about 70 % | `meme_model/train.py` `fit_temperature()` | Guo et al., ICML 2017 |
| Threshold chosen on validation | the decision cut-off is picked on validation memes only | `meme_model/train.py` `best_threshold()` | standard practice |
| Five-seed ensemble | five heads with different seeds; their scores are averaged, and mean ± sd shows the spread | `meme_model/train_views.py` `run_recipe()` | Lakshminarayanan et al., NeurIPS 2017 |
| Controlled baseline | the v1 recipe is retrained with identical settings and seeds, so only the training data differs | `meme_model/train_views.py` `RECIPES` | ablation design |
| Bootstrap 95 % confidence interval | 1,000 resamples of the test memes show how sure each AUROC is | `meme_model/train.py` `bootstrap_auroc()` | Efron & Tibshirani 1993 (foundation) |

## Results (test AUROC, 500 memes; ensemble of 5 seeds with 95 % CI)

| Test view | Shipped v1 head (B/32) | v1 recipe, retrained | v2 (three views) |
|---|---|---|---|
| Clean caption (as in the dataset) | 0.752 | 0.762 (0.723–0.802); seeds 0.757 ± 0.005 | 0.753 (0.712–0.795); seeds 0.749 ± 0.011 |
| C2's OCR caption | 0.735 | 0.746 (0.703–0.789); seeds 0.741 ± 0.005 | 0.744 (0.699–0.787); seeds 0.740 ± 0.009 |
| Cut from a screenshot | 0.718 | 0.731 (0.689–0.778); seeds 0.727 ± 0.006 | 0.736 (0.695–0.783); seeds 0.731 ± 0.010 |

**Success rule** (v2 beats v1 on OCR and screen, loses ≤ 0.01 on clean): OCR -0.002, screen +0.006, clean -0.009 → **FAIL**.

## Where and how it ran
- **Machine:** Tesla T4 (CUDA 13.0), 2 vCPUs, Linux-6.6.122+-x86_64-with-glibc2.39, Python 3.13.15.
- **Packages:** torch 2.11.0+cu130, transformers 5.20.1, numpy 2.1.3, scikit-learn 1.6.1, pillow 11.3.0, tokenizers 0.23.3, opencv-python-headless 5.0.0.93, opencv-python 5.0.0.93 (full list: `pip_freeze.txt`).
- **Code:** https://github.com/rajidush/RP-J26-DS-316.git at commit `44996a59c9d162ddfb5344304ebdf1a84caf77b1`.
- **Commands:** the Colab notebook `notebooks/meme_head_colab.ipynb`, which runs `meme_model.train_views` on the uploaded B/32 view features (built on Thunder on 22 Oct; no images on Colab).

## Data fingerprints
- Images on the instance: None. Shipped v1 head SHA-256 `b172b2d7eb6210e1…`
- Clean-view features vs the stored ViT-B/32 features: image cosine 0.999996, text cosine 1.0 (1.0 = identical inputs).
- Picture finder found the meme on 97.2 % of test pages; OCR read no text on 0.2 % of test memes.

## Evidence files in this folder
- `env.json`, `pip_freeze.txt`, `nvidia_smi.txt`: machine and package versions.
- `views.log`, `train.log`: full console output, including every seed's epoch-by-epoch validation AUROC.
- `meme_v2_views.json`: every number above, per seed, with training histories.
- `views_stats.json`: OCR and picture-finder statistics per split.

Not committed (git-ignored): the images, captions, embeddings, predictions and the trained weights (`models/meme/meme_clip-b32_align_v2views.pt`). Hateful Memes is licensed for research only.

## Does the Thunder run reproduce? (added from `reproducibility.json`)
Same features, code, settings and seeds as the 22 Oct Thunder run (`evaluation/results/meme_v2/`); a different GPU (NVIDIA L40 → Tesla T4, 264 s → 144 s). Check fixed before the run: every 5-seed ensemble AUROC within ± 0.01 of Thunder's, and the same rule verdict.

| Recipe | Test view | Thunder L40 | Colab T4 | Difference |
|---|---|---|---|---|
| v1_recipe | Clean caption | 0.7620 | 0.7620 | +0.0000 |
| v1_recipe | C2's OCR caption | 0.7459 | 0.7460 | +0.0001 |
| v1_recipe | Cut from a screenshot | 0.7306 | 0.7306 | +0.0000 |
| v2_views | Clean caption | 0.7528 | 0.7527 | -0.0001 |
| v2_views | C2's OCR caption | 0.7437 | 0.7436 | -0.0001 |
| v2_views | Cut from a screenshot | 0.7363 | 0.7363 | +0.0000 |

Rule verdict: Thunder FAIL, Colab FAIL. **REPRODUCED**: the largest difference is 0.0001. The run itself, with every output, is `meme_head_colab.executed.ipynb`.
