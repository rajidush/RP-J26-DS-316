# D01 Two text models, not one

**Question:** Is one text model enough to find hate and bullying?
**Decision:** Use RoBERTa (Dynabench) and toxic-bert together. 10 October 2026, commit `1505541`.

## What I compared

Prototype, share caught on held-out messages:

| Model | Hate with no clear keyword | Bullying |
|---|---|---|
| RoBERTa | 40% | 0% |
| toxic-bert | 20% | 60% |

This repository, age 12:

| | Child-style harm caught (53) | False alerts (54) | Davidson F1 | Berkeley F1 |
|---|---|---|---|---|
| Keyword rules only | 20 | 0 | 0.377 | 0.245 |
| RoBERTa only | 17 | 1 | 0.942 | 0.766 |
| toxic-bert only | 18 | 3 | 0.872 | 0.837 |
| Full C2 | **29** | 1 | **0.946** | 0.819 |

## Why I chose it

- The two models were trained for different things, so they miss different messages.
- On child-style messages, the full system catches more than any single part.
- Each single model is best on only one of the two public sets. C2 is close to the best on both.

## Proof

- Code: [heads.py](../../src/engine/heads.py), [text_scorer.py](../../src/engine/text_scorer.py)
- Results: [step9.md](../../evaluation/results/step9.md)
- Method papers: Zhang et al. (ACL 2024) and Dixon et al. (2018) show that single models can flag harmless text

## Limits

- "Full C2" also has the keyword rules and the self-harm and grooming models. The table does not show the effect of the two text models alone.
- toxic-bert alone is better than C2 on Berkeley (0.837 against 0.819).
