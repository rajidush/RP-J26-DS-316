# D02 The two models must support each other

**Question:** How do I join the scores of the two text models?
**Decision:** The corroboration rule. 10 October 2026, commit `6f8170f`.

1. If one model gives 0.90 or higher, use its score.
2. If not, use the higher score only when the other model gives at least 0.50.
3. If not, cut the score to 70%.

## What I compared

Prototype, training part of each public set (harm caught / false alerts):

| Rule | Berkeley | Davidson |
|---|---|---|
| Highest score wins | 94% / 43% | 96% / 18% |
| **Corroboration** | 91% / 36% | 95% / **9%** |

This repository, age 12, with the rule switched on and off:

| | On | Off (highest score wins) |
|---|---|---|
| Davidson, harmless posts alerted (300) | **31** | 60 |
| Berkeley, harmless posts alerted (450) | **134** | 173 |
| Davidson F1 | **0.946** | 0.929 |
| Berkeley F1 | **0.819** | 0.804 |
| Child-style harm caught (53) | 29 | **33** |

## Why I chose it

- It halves the false alerts on Davidson and lowers them on Berkeley.
- The screen is checked again every few seconds, so a missed message gets another chance. A false alert interrupts the child at once.

## Proof

- Code: [text_scorer.py](../../src/engine/text_scorer.py). Values: `corroboration` in [decision.json](../../packs/policy/decision.json)
- Test: [test_text_scorer.py](../../tests/test_text_scorer.py)
- Results: [step9.md](../../evaluation/results/step9.md), row "without corroboration"
- Method papers: Kolawole et al. (TMLR 2025) on agreement between models, Kittler et al. (1998) on ways to combine classifiers

## Limits

- On the child-style messages the rule loses 4 real cases and prevents no false alert.
- The values 0.90, 0.50 and 0.70 are design values. I tested the rule as a whole, not each value.
- This is a rule, not learned fusion. The learned version is the [PP2 work](../05_learned_fusion/README.md).
