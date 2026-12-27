# How it was tested

The numbers are in [results.md](results.md). This page explains the messages, the comparisons and how to run the tests again.

## Test messages

| Set | Harmful | Harmless | Total | Used for | File |
|---|---|---|---|---|---|
| General, development | 33 | 34 | 67 | Designing the rules | [dev_set.py](../../evaluation/dev_set.py) |
| General, held-out | 20 | 20 | 40 | Checking only | [heldout_set.py](../../evaluation/heldout_set.py) |
| Self-harm, development | 20 | 17 | 37 | Designing the rules | [self_harm_set.py](../../evaluation/self_harm_set.py) |
| Self-harm, held-out | 20 | 16 | 36 | Checking only | Same file |
| Grooming, development | 40 | 32 | 72 | Designing the rules | [grooming_set.py](../../evaluation/grooming_set.py) |
| Grooming, held-out | 20 | 16 | 36 | Checking only | Same file |
| Davidson tweets (public) | 600 | 300 | 900 | Comparison on adult text | [step9.py](../../evaluation/step9.py) |
| Berkeley comments (public) | 450 | 450 | 900 | Comparison on adult text | [step9.py](../../evaluation/step9.py) |
| Hateful Memes (public) | 246 | 254 | 500 | Testing the meme model | [DATASHEET.md](../../annotation/DATASHEET.md) |

## How I keep the results fair

1. **Held-out messages are not used for tuning.** If I use one to change a rule, it moves to the development set and I write a new one. This happened once, for a self-harm message.
2. **Every version gets the same messages,** at the same ages, in one run.
3. **Each rule is switched off, one at a time,** to see what it really adds.
4. **Pass rules are fixed before training.** See [04](../04_what_did_not_work/README.md) and [05](../05_learned_fusion/README.md).
5. **The public samples use a fixed random seed (27),** so anyone can draw the same posts.

## What is weak in these tests

- The child-style messages were written inside this project, not by independent people. The new test set for PP2 is planned to fix this.
- The sets are small. With 20 messages, one message is 5 points.
- The two public sets were also used in my prototype to choose the corroboration rule, so they are not fully independent.
- RoBERTa was trained on data that includes the Davidson tweets, so its Davidson result may be too good.
- No message comes from a real child.

## Run it again

From the repository root:

| What | Command |
|---|---|
| All unit tests | `python -m pytest component2_hate_speech_detection/tests -q` |
| Main comparison and rules switched off | `python -m component2_hate_speech_detection.evaluation.step9` |
| Memory, speed and network | `python -m component2_hate_speech_detection.evaluation.resources` |
| Screen text against typed text | `python -m component2_hate_speech_detection.evaluation.screen_text` |
| Memes on a full screen | `python -m component2_hate_speech_detection.evaluation.screen_memes --split test --scores` |

These commands write over the files in [`evaluation/results/`](../../evaluation/results). Git keeps the older versions.
