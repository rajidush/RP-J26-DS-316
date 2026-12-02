# Shooting test set — recall of P, V1, V2

Generated 2026-12-02T06:10:36+00:00 by `src/eval_shooting.py` · device mps · threshold 0.5.

**Data.** 21 plain screenshots of web pages showing shooting (game 7, movie 10, news 4; aiming 16, firing 5), from `data/screens/urls_shooting.txt` (TEST ONLY — approved exception, never for training). Every screen shows shooting, so only **recall** is measured; false alarms of the same models on the 312 safe screens are in `results/05_model_comparison/`. XD-Violence shooting composites: **pending** (videos not downloaded).

## Recall at 0.5 — all screens

| model | whole screen (full) | tiles |
|---|---|---|
| P | 0.00 (0/21) | 0.19 (4/21) |
| V1 | 0.00 (0/21) | 0.14 (3/21) |
| V2 | 0.05 (1/21) | 0.43 (9/21) |

## Recall by type and shot (whole screen / tiles)

| model | game | movie | news | firing | aiming |
|---|---|---|---|---|---|
| P | 0.00 (0/7) / 0.00 (0/7) | 0.00 (0/10) / 0.40 (4/10) | 0.00 (0/4) / 0.00 (0/4) | 0.00 (0/5) / 0.00 (0/5) | 0.00 (0/16) / 0.25 (4/16) |
| V1 | 0.00 (0/7) / 0.14 (1/7) | 0.00 (0/10) / 0.20 (2/10) | 0.00 (0/4) / 0.00 (0/4) | 0.00 (0/5) / 0.00 (0/5) | 0.00 (0/16) / 0.19 (3/16) |
| V2 | 0.14 (1/7) / 0.71 (5/7) | 0.00 (0/10) / 0.40 (4/10) | 0.00 (0/4) / 0.00 (0/4) | 0.00 (0/5) / 0.20 (1/5) | 0.06 (1/16) / 0.50 (8/16) |

Full type × shot breakdown with 95 % Wilson intervals: `shooting_eval.csv`.

## P(violent) distribution (whole screen)

| model | median | p75 | p90 | max | share < 0.1 |
|---|---|---|---|---|---|
| P | 0.051 | 0.059 | 0.104 | 0.277 | 85.7% |
| V1 | 0.001 | 0.002 | 0.011 | 0.058 | 100.0% |
| V2 | 0.045 | 0.164 | 0.318 | 0.618 | 52.4% |

## Missed by the deployed model (V2)

- whole screen: 20 of 21
- tiles: 12 of 21

File names (whole screen): `africa-espn-com-7866d3_0.png`, `army-mil-368763_0.png`, `army-mil-cf5d62_0.png`, `cbr-com-b73086_0.png`, `cbr-com-b73086_2.png`, `dvidshub-net-ceb67e_0.png`, `entertainment-ie-98740c_0.png`, `entertainment-ie-98740c_1.png`, `entertainment-ie-98740c_2.png`, `gamesradar-com-ab5532_1.png`, `gamesradar-com-ab5532_2.png`, `joblo-com-5cd4a9_1.png`, `nme-com-5e726a_0.png`, `nofilmschool-com-7968ca_1.png`, `store-steampowered-com-4758d7_0.png`, `store-steampowered-com-4758d7_2.png`, `stripes-com-114136_0.png`, `studiobinder-com-e1993c_2.png`, `watchmojo-com-244786_0.png`, `whatnerd-com-590468_0.png`

All missed files per model × strategy: `shooting_eval.json` → `missed`.

## Caveats

- Small set (21 screens); per-type groups are smaller still — see the intervals in the CSV.
- Sources are web pages (game stores and reviews, film articles, military training news); a shooting video playing in a player is not covered until the XD-Violence composites are built.
- Labels (kept / firing / aiming) come from a manual review of each screenshot (`data/screens/shooting_review.csv`).
