# D06 A separate self-harm model

**Question:** The hate models are not trained for self-harm. How do I find it?
**Decision:** Add `sentinet/suicidality`. Count it only for the writer's own statement and only at 0.90 or higher. 18 October 2026, commit `4dbdd14`.

## What I compared

| | Caught, all (40) | Caught, held-out (20) | False alerts, all (33) |
|---|---|---|---|
| Keyword rules only | 6 | 0 | 0 |
| RoBERTa only | 0 | 0 | 0 |
| toxic-bert only | 5 | 1 | 1 |
| C2 without this model | 6 | 0 | 0 |
| **C2 with this model** | **34** | **16** | **0** |

## Why I chose it

- It is the largest single gain in the system.
- 0.90 is the same level at which any single model is trusted alone ([D02](D02_corroboration_rule.md)).
- It was set on development messages and then checked on held-out messages.

## Proof

- Code: [self_harm.py](../../src/engine/self_harm.py). Values: `self_harm_model` in [decision.json](../../packs/policy/decision.json)
- Test: [test_self_harm.py](../../tests/test_self_harm.py)
- Messages: [self_harm_set.py](../../evaluation/self_harm_set.py)
- Results: [step9.md](../../evaluation/results/step9.md), [step9.json](../../evaluation/results/step9.json) (held-out), [self_harm.json](../../evaluation/results/self_harm.json)
- Method paper: Ji et al. (2021), a review of suicidal ideation detection

## Limits

- **It reads some threats to other people as self-harm.** On new lines written for this, it did so for 6 of 30. I tried to fix it by retraining, and that version failed my rules. See [04](../04_what_did_not_work/README.md).
- One held-out message ("i'd kill for some sleep") was used to add a rule. I moved it to the development set and wrote a new one in its place.
- The messages are written examples, not messages from real children.
