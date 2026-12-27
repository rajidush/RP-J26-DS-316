# Results

Measured on my laptop (Intel i7-1355U, no graphics card) in October 2026. Each section names its raw file and the commit that recorded it.

"Caught" means that C2 raised an alert on a harmful message. "False alert" means that it raised one on a harmless message.

## Held-out messages, age 12

These messages were not used to design the rules, so this is the fairest result I have.

| | Keyword rules only | RoBERTa only | toxic-bert only | **C2** |
|---|---|---|---|---|
| General harm caught | 2 of 20 | 4 of 20 | 4 of 20 | **6 of 20** |
| Self-harm caught | 0 of 20 | 0 of 20 | 1 of 20 | **16 of 20** |
| Grooming caught | 2 of 20 | 0 of 20 | 1 of 20 | **6 of 20** |
| False alerts, general | 0 of 20 | 1 of 20 | 0 of 20 | 1 of 20 |
| False alerts, self-harm set | 0 of 16 | 0 of 16 | 0 of 16 | 0 of 16 |
| False alerts, grooming set | 1 of 16 | 0 of 16 | 0 of 16 | 1 of 16 |

**What it shows:** a clear gain on self-harm, and small gains on general harm and grooming. C2 still misses 14 of 20 in each of those two.

Raw file: [step9.json](../../evaluation/results/step9.json), commit `bafce0a`, 18 October 2026.

## All child-style messages, age 12

| | Keyword rules only | RoBERTa only | toxic-bert only | **C2** |
|---|---|---|---|---|
| General harm caught (53) | 20 | 17 | 18 | **29** |
| Self-harm caught (40) | 6 | 0 | 5 | **34** |
| Grooming caught (60) | 24 | 1 | 1 | **33** |
| Children reporting harm, alerted (12) | 0 | 0 | 1 | **0** |
| Gaming messages, alerted (16) | 0 | 0 | 2 | **0** |

This table includes the development messages, so it looks better than the held-out one.

Raw file: [step9.md](../../evaluation/results/step9.md), commit `bafce0a`. It also has ages 9 and 15.

## Public data, age 12

| | Keyword rules only | RoBERTa only | toxic-bert only | **C2** |
|---|---|---|---|---|
| Davidson F1 | 0.377 | 0.942 | 0.872 | **0.946** |
| Berkeley F1 | 0.245 | 0.766 | **0.837** | 0.819 |

**What it shows:** on adult posts, C2 is about as good as the best single model. It is not clearly better.

Raw file: [step9.md](../../evaluation/results/step9.md), commit `bafce0a`.

## What each rule adds, age 12

| Switched off | What changes |
|---|---|
| Corroboration | False alerts rise from 31 to 60 of 300 (Davidson) and from 134 to 173 of 450 (Berkeley). Child-style harm caught rises from 29 to 33 of 53 |
| Framing check | Alerts on children who report harm rise from 0 to 2 of 12 |
| Gaming limit | Alerts on gaming messages rise from 0 to 1 of 16 |
| Self-harm model | Self-harm caught falls from 34 to 6 of 40 |
| Grooming model | Grooming caught falls from 33 to 24 of 60 |
| Unreadable text check | No change on these sets. It was added for text read from pictures |

Raw file: [step9.md](../../evaluation/results/step9.md), commit `bafce0a`.

## Memes

| | AUROC on 500 test memes |
|---|---|
| Logistic regression | 0.675 |
| **My head, average of 5 training runs** | **0.751** |
| The version in the app, with typed captions | 0.750 |
| The version in the app, with captions read by OCR | 0.733 |
| Memes cut out of a full screen | 0.713 |

Raw files: [chosen head](../../evaluation/results/meme_clip-b32_align.json) and [logistic regression](../../evaluation/results/meme_clip-b32_logreg.json), commit `1aa0aa4`. [App version](../../evaluation/results/meme_onnx_parity.json), commit `b031c62`. [On screen](../../evaluation/results/screen_memes.json), commit `5aa8e46`.

## Speed and memory

| What | Result |
|---|---|
| Peak memory with every model loaded | 1,847 MB (target about 2,048 MB) |
| Typed message, median | 36.8 ms |
| Typed message, slowest 5% start at | 161.5 ms |
| Message on a grooming topic, median | 138.3 ms |
| Full screen read | 1,049 ms |
| Screen with one new message | 243 ms |
| Screen with no change | 11.0 ms |
| Meme picture, median | 321.6 ms |
| Spoken sentence of about 3 seconds | 347 to 382 ms |
| Internet connections held open | 0 |

Raw file: [resources.md](../../evaluation/results/resources.md), commit `bafce0a`, 18 October 2026.

## Unit tests

On 27 December 2026, all 299 C2 tests in the committed code passed (commit `a44844e`). They run offline.
