# D03 Protect a child who reports harm

**Question:** "He keeps calling me an idiot" contains an insult, but the child is asking for help. How do I avoid an alert?
**Decision:** Check for reporting, quoting or objecting. If found, keep the score below every age threshold. 10 October 2026, commit `465bd0f`.

## What I compared

| | Age 9, on | Age 9, off | Age 12, on | Age 12, off |
|---|---|---|---|---|
| Children reporting harm, alerted (12) | **0** | 4 | **0** | 2 |
| All harmless messages alerted (54) | **1** | 5 | **1** | 3 |
| Harm caught (53) | 40 | 40 | 29 | 29 |

## Why I chose it

- It removes the alerts on children who ask for help and loses no harmful message in this set.
- The score is lowered, not removed, so the message is still recorded.
- It is never used for self-harm, grooming or sexual harassment, because those messages can look like a child sharing a secret.

## Proof

- Code: [framing.py](../../src/engine/framing.py). Rules: [framing.json](../../packs/policy/framing.json)
- Test: [test_framing.py](../../tests/test_framing.py)
- Results: [step9.md](../../evaluation/results/step9.md), row "without framing"
- Method papers: Gligorić et al. (NAACL 2024) on using and mentioning harmful words, Röttger et al. (ACL 2021, HateCheck)

## Limits

- Only 12 reporting messages were tested.
- The rules look at word patterns, so they miss some reports. "someone in our class said kys to me today" still raises an alert (checked on 27 December 2026).
