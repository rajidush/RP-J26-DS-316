# D07 A separate grooming model

**Question:** Grooming messages are often polite and have no bad words. How do I find them?
**Decision:** Ask a small zero-shot model seven questions, one for each tactic. Count the answer at 0.60 or higher. 18 October 2026, commit `d3a3bf5`.

The seven tactics are secrecy, isolation, flattery, checking for risk, sexual questions, gifts and meeting.

## What I compared

| | Caught, all (60) | Caught, held-out (20) | False alerts, all (48) |
|---|---|---|---|
| Keyword rules only | 24 | 2 | 1 |
| RoBERTa only | 1 | 0 | 1 |
| toxic-bert only | 1 | 1 | 1 |
| C2 without this model | 24 | 2 | 2 |
| **C2 with this model** | **33** | **6** | 2 |

## Why I chose it

- It needs no grooming training data, which is hard to get and sensitive.
- 0.60 is above the highest score of an ordinary development message, which was 0.46.
- It is slower than the other models, so it is asked only when the message is about topics such as parents, secrets, photos or meeting.

## Proof

- Code: [grooming.py](../../src/engine/grooming.py). Questions and values: `grooming_model` in [decision.json](../../packs/policy/decision.json)
- Test: [test_grooming.py](../../tests/test_grooming.py)
- Messages: [grooming_set.py](../../evaluation/grooming_set.py)
- Results: [step9.md](../../evaluation/results/step9.md), [step9.json](../../evaluation/results/step9.json) (held-out), [grooming.json](../../evaluation/results/grooming.json)
- Method papers: Leiva-Bianchi et al. (2025), a review of grooming detection, and O'Connell (2003) for the stages. Flattery and gifts are not stages in O'Connell's paper

## Limits

- **6 of 20 on held-out messages is low.** This is the weakest part of C2.
- It reads one message at a time. Real grooming happens over a whole conversation.
