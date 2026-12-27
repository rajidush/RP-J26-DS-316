# D05 Different thresholds for each age group

**Question:** Should an 8-year-old and a 15-year-old get an alert at the same score?
**Decision:** No. A younger child gets help earlier. 10 October 2026, commit `c087a91`.

| Age | Alert at |
|---|---|
| 8 to 10 | 0.55 |
| 11 to 13 | 0.65 |
| 14 to 15 | 0.75 |
| Self-harm, grooming and sexual content, every age | 0.50 |

## Where the numbers come from

**They are design starting values. They are not from a paper, and I did not tune them on data.** I checked how they behave at three ages:

| Age tested | Harm caught (53) | False alerts (54) |
|---|---|---|
| 9 | 40 | 1 |
| 12 | 29 | 1 |
| 15 | 29 | 1 |

## Why I chose it

- A higher threshold means fewer interruptions but more missed harm. For older children I accept that more.
- At age 9, C2 catches 11 more harmful messages than at age 12, with no extra false alert.

## Proof

- Code: [decide.py](../../src/engine/decide.py). Values: `persona_theta` and `critical_theta` in [decision.json](../../packs/policy/decision.json)
- Test: [test_decision.py](../../tests/test_decision.py)
- Results: [step9.md](../../evaluation/results/step9.md)
- Method papers: Kumar et al. (SOUPS 2021) show that one threshold does not suit everyone. The ICO Children's Code (2020) asks for protection that fits the child's age. Elkan (2001) links a threshold to the cost of each kind of mistake

## Limits

- Ages 12 and 15 gave the same counts, so this set does not show that 0.65 and 0.75 behave differently.
- The text scores are not calibrated yet, so 0.65 does not mean "65% likely".
