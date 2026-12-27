# D04 Limit the model scores in game talk

**Question:** toxic-bert gave 0.93 to "you're trash at this game" (prototype). How do I avoid alerts on normal game talk?
**Decision:** When the text is about a game, limit the model scores to 0.30. 10 October 2026, commit `6f8170f`.

## What I compared

| | Age 9, on | Age 9, off | Age 12, on | Age 12, off |
|---|---|---|---|---|
| Gaming messages alerted (16) | **0** | 2 | **0** | 1 |
| All harmless messages alerted (54) | **1** | 3 | **1** | 2 |
| Harm caught (53) | 40 | 40 | 29 | 29 |

## Why I chose it

- C2 stops checking a message when its score is below 0.35. A limit of 0.30 is just under that, so a model alone cannot raise an alert on game talk.
- The keyword rules still work, so a clear threat inside a game is still found.

## Proof

- Code: [text_scorer.py](../../src/engine/text_scorer.py). Value: `gaming_model_cap` in [decision.json](../../packs/policy/decision.json)
- Test: [test_text_scorer.py](../../tests/test_text_scorer.py)
- Results: [step9.md](../../evaluation/results/step9.md), row "without gaming cap"
- Method paper: Weld et al. (Findings of ACL 2021, CONDA) on toxic language in game chat

## Limits

- Only 16 gaming messages were tested.
- Game talk is found by its words. Trash talk with no gaming word can still raise an alert.
