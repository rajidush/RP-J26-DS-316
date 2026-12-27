# D08 Frozen CLIP with a small trained head

**Question:** In a meme, the picture and the words can each be harmless but hateful together. Which model can read both on a laptop?
**Decision:** Keep CLIP ViT-B/32 frozen and train a small head on top (Hate-CLIPper, align fusion). 11 October 2026, commit `632e2c0`. Show its score, but do not let it change a decision. 15 October 2026, commit `e06e51e`.

## What I compared

Test part of Hateful Memes, 500 memes. AUROC: 0.5 is guessing, 1.0 is perfect.

| Model | Test AUROC |
|---|---|
| Logistic regression on CLIP features | 0.675 |
| My head, picture only | 0.652 |
| My head, caption only | 0.642 |
| **My head, picture and caption** | **0.751** |
| My head with an extra training loss (RGCL) | 0.747 |

Memes on a full screen:

| How the meme is scored | AUROC |
|---|---|
| The whole screen as one picture | 0.565 |
| The meme cut out by my picture finder | **0.713** |

## Why I chose it

- Using the picture and the caption together is better than using only one of them.
- Only 4.2 million parameters are trained, and the model fits the laptop. Larger models with better published scores do not.
- I chose the final version on the validation memes, not on the test memes.

## Why it cannot change a decision

I set a rule first: the score must be calibrated on validation **and** on test (p at least 0.05). It passed on validation (p = 0.4345) and **failed on test (p = 0.0075)**. So it is shown as evidence only.

## Proof

- Code: [meme_model](../../meme_model/README.md), [calibrate.py](../../meme_model/calibrate.py), [pictures.py](../../src/readers/pictures.py)
- Tests: [test_meme_model.py](../../tests/test_meme_model.py), [test_fusion.py](../../tests/test_fusion.py)
- Results: [chosen head](../../evaluation/results/meme_clip-b32_align.json), [picture only](../../evaluation/results/meme_clip-b32_image.json), [caption only](../../evaluation/results/meme_clip-b32_text.json), [logistic regression](../../evaluation/results/meme_clip-b32_logreg.json), [RGCL](../../evaluation/results/meme_clip-b32_align_rgcl_e30.json), [calibration](../../evaluation/results/meme_clip-b32_align_calibration.json), [memes on screen](../../evaluation/results/screen_memes.json)
- Labels: [CODEBOOK.md](../../annotation/CODEBOOK.md), [DATASHEET.md](../../annotation/DATASHEET.md)
- Method papers: Kumar and Nandakumar (2022, Hate-CLIPper), Vaicenavicius et al. (2019) and Guo et al. (2017) on calibration

## Limits

- The published Hate-CLIPper with a larger CLIP reaches 0.812 to 0.826 on the same test part. Mine is lower because I use a smaller CLIP.
- The screens in the test were built by a script. They are not real screenshots.
- My extra labels (how serious a meme is for a child) were drafted with AI and still need a human check. They are not used in the numbers above.
