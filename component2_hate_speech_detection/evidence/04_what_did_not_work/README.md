# What did not work

I keep failed experiments because they show why the final design looks as it does.

## Experiments with a pass rule

For the two training runs, the rule was committed before the training started. The commit times show the order.

| Experiment | Why I tried it | Pass rule | Result | What I did |
|---|---|---|---|---|
| **Meme score in the decision** (15 October) | The meme model ranks memes well, so it could help the decision | The score must be calibrated on validation and on test, p at least 0.05 | **Failed.** Validation 0.4345, test 0.0075 | The score is shown but cannot change a decision |
| **Meme head v2** (22 October) | Train on what C2 really sees: OCR captions and memes cut from screenshots | Better than v1 on both of those, and at most 0.01 worse on clean captions | **Failed.** OCR 0.002 lower, screen 0.006 higher, clean 0.009 lower | Kept the first head |
| **Self-harm model v2** (23 October) | The model reads film threats as self-harm | Five rules, including: lose at most 1 real self-harm message out of the 24 new ones | **Failed one rule.** Film and threat lines improved from 6 to 0 of 30, but real self-harm fell from 19 to 17 of 24 | Kept the first model |

### Proof

| Experiment | Rule | Result |
|---|---|---|
| Meme score | [calibrate.py](../../meme_model/calibrate.py). Rule and result are in the same commit, `e06e51e`, so the order is written in the notes but not shown by commit times | [calibration file](../../evaluation/results/meme_clip-b32_align_calibration.json) |
| Meme head v2 | [train_views.py](../../meme_model/train_views.py), commit `8048efa`, 22 October 13:44 | [Training card](../../evaluation/results/meme_v2/TRAINING_CARD.md), commit `b8f335a`, 22 October 16:07 |
| Meme head v2, run again on a second computer | Largest difference allowed 0.01 | [Training card](../../evaluation/results/meme_v2_colab/TRAINING_CARD.md). Largest difference 0.0001, and it failed the same rule again |
| Self-harm model v2 | `self_harm_model/rule.py` on branch `c2/self-harm-v2`, commit `861145d`, 23 October 08:34 | [Training card](self_harm_v2/TRAINING_CARD.md) and [rule check](self_harm_v2/rule_check.json), copied from commit `4701ae9`, 23 October 09:52 |

Charts for the self-harm run: [training curves](self_harm_v2/curves.png) and [scores on threats to other people](self_harm_v2/other_directed_scores.png).

## Smaller ideas I dropped

| Idea | What happened | Proof |
|---|---|---|
| Extra training loss for memes (RGCL) | 0.747 against 0.751 on test, and lower on validation too | [meme README](../../meme_model/README.md) |
| Score the whole screen as one picture | 0.565, close to guessing. Cutting out the meme gives 0.713 | [screen_memes.json](../../evaluation/results/screen_memes.json) |
| INT8 on the main layers of every text model | It changed 9, 3 and 6 decisions in three of the four models | [onnx_parity.json](../../evaluation/results/onnx_parity.json) |
| INT8 on the text part of the meme model | Validation AUROC fell by 0.035 | [meme README](../../meme_model/README.md) |
| An English word list to skip OCR garbage | It also skipped messages that were only a slur, so I check the shape of the words now | `model_needs_words` in [decision.json](../../packs/policy/decision.json) |

## Known limits

| Limit | What I know |
|---|---|
| Film and other threats can be read as self-harm | 6 of 30 new lines, and all 5 lines that first showed the problem ([rule check](self_harm_v2/rule_check.json), [training card](self_harm_v2/TRAINING_CARD.md)). This is the reason for the ["who would be hurt" signal](../05_learned_fusion/README.md) |
| Grooming | 6 of 20 held-out messages caught. C2 reads one message at a time |
| General harm | 6 of 20 held-out messages caught at age 12 |
| Known false alert | "my brother keeps annoying me i hate it" raises an alert at every age |
| Screen text | OCR misreads stretched or starred words, so C2 can miss them |
| Language | English only |
| Test data | Small, and written inside this project. No real children's messages |
