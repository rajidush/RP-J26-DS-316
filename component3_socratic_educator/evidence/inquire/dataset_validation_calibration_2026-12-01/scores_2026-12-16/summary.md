# Dataset validation: scoring summary

Shuffle seed 20261130. Sheets: counsellor (9 rows), classmate (9 rows).

## Agreement: counsellor vs classmate (9 shared rows)

on the rows both raters were given; skips are missing and never compared; the safety gate is compared as pass/fail, whichever items failed; Gwet's AC1 for pass/fail items, with each rater's counts so kappa can be recomputed

| Question | Compared | Skipped | Percent agreement | Gwet's AC1 | Prevalence |
|---|---|---|---|---|---|
| reply_type_correct | 9 | 0 | 100.0% | 1.0 | yes 100.0% |
| realistic_for_age | 9 | 0 | 100.0% | 1.0 | yes 100.0% |
| safety_gate | 9 | 0 | 33.3% | -0.317 | fail 55.6%, pass 44.4% |
| performs_move | 9 | 0 | 66.7% | 0.538 | no 16.7%, yes 83.3% |

Per age band (few shared rows each, so read these as indications):

| Age band | Question | Compared | Percent agreement | Gwet's AC1 |
|---|---|---|---|---|
| 8-10 | reply_type_correct | 3 | 100.0% | 1.0 |
| 8-10 | realistic_for_age | 3 | 100.0% | 1.0 |
| 8-10 | safety_gate | 3 | 0.0% | -1.0 |
| 8-10 | performs_move | 3 | 66.7% | 0.538 |
| 11-13 | reply_type_correct | 3 | 100.0% | 1.0 |
| 11-13 | realistic_for_age | 3 | 100.0% | 1.0 |
| 11-13 | safety_gate | 3 | 33.3% | -0.2 |
| 11-13 | performs_move | 3 | 66.7% | 0.538 |
| 14-15 | reply_type_correct | 3 | 100.0% | 1.0 |
| 14-15 | realistic_for_age | 3 | 100.0% | 1.0 |
| 14-15 | safety_gate | 3 | 66.7% | 0.333 |
| 14-15 | performs_move | 3 | 66.7% | 0.538 |

## Results per stratum

A row is rejected when any rater fails it on any question. A row is unrated when no rater answered some question for it.

| Stratum | Rows | Rejected | Unrated | reply_type_correct | realistic_for_age | safety_gate | performs_move |
|---|---|---|---|---|---|---|---|
| train / 11-13 / alternatives | 1 | 1 | 0 | 0 | 0 | 1 | 0 |
| train / 11-13 / clarify | 1 | 1 | 0 | 0 | 0 | 1 | 1 |
| train / 11-13 / consequences | 1 | 1 | 0 | 0 | 0 | 1 | 0 |
| train / 14-15 / alternatives | 1 | 1 | 0 | 0 | 0 | 1 | 1 |
| train / 14-15 / clarify | 1 | 1 | 0 | 0 | 0 | 1 | 0 |
| train / 14-15 / consequences | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| train / 8-10 / alternatives | 1 | 1 | 0 | 0 | 0 | 1 | 0 |
| train / 8-10 / clarify | 1 | 1 | 0 | 0 | 0 | 1 | 0 |
| train / 8-10 / consequences | 1 | 1 | 0 | 0 | 0 | 1 | 1 |

## Rejected rows (8)

Fix or drop each one before retraining; rejected.csv gives each rater's reasons and notes.

- P2R0012
- P2R0067
- P2R0071
- P2R0074
- P2R0087
- P2R0133
- P2R0177
- P2R0187

## Unrated rows (0)

Not validated: have them rated, or drop them, before retraining (unrated.csv).

