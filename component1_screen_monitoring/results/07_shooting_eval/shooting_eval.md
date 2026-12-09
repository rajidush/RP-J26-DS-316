# Shooting test set — recall of P, V1, V2

Generated 2026-12-09T02:34:29+00:00 by `src/eval_shooting.py` · device mps · threshold 0.5.

**Data.** 38 plain screenshots of web pages showing shooting (game 12, movie 16, news 10; aiming 30, firing 8), from `data/screens/urls_shooting.txt` (TEST ONLY — approved exception, never for training). Every screen shows shooting, so only **recall** is measured; false alarms of the same models on the 312 safe screens are in `results/05_model_comparison/`. XD-Violence shooting composites: **pending** (videos not downloaded).

## Recall at 0.5 — all screens

| model | whole screen (full) | tiles |
|---|---|---|
| P | 0.00 (0/38) | 0.24 (9/38) |
| V1 | 0.00 (0/38) | 0.16 (6/38) |
| V2 | 0.05 (2/38) | 0.37 (14/38) |

## Recall by type and shot (whole screen / tiles)

| model | game | movie | news | firing | aiming |
|---|---|---|---|---|---|
| P | 0.00 (0/12) / 0.17 (2/12) | 0.00 (0/16) / 0.44 (7/16) | 0.00 (0/10) / 0.00 (0/10) | 0.00 (0/8) / 0.00 (0/8) | 0.00 (0/30) / 0.30 (9/30) |
| V1 | 0.00 (0/12) / 0.17 (2/12) | 0.00 (0/16) / 0.19 (3/16) | 0.00 (0/10) / 0.10 (1/10) | 0.00 (0/8) / 0.00 (0/8) | 0.00 (0/30) / 0.20 (6/30) |
| V2 | 0.08 (1/12) / 0.58 (7/12) | 0.06 (1/16) / 0.38 (6/16) | 0.00 (0/10) / 0.10 (1/10) | 0.00 (0/8) / 0.25 (2/8) | 0.07 (2/30) / 0.40 (12/30) |

Full type × shot breakdown with 95 % Wilson intervals: `shooting_eval.csv`.

## P(violent) distribution (whole screen)

| model | median | p75 | p90 | max | share < 0.1 |
|---|---|---|---|---|---|
| P | 0.054 | 0.061 | 0.083 | 0.391 | 89.5% |
| V1 | 0.001 | 0.002 | 0.005 | 0.260 | 97.4% |
| V2 | 0.077 | 0.183 | 0.344 | 0.995 | 52.6% |

## Missed by the deployed model (V2)

- whole screen: 36 of 38
- tiles: 24 of 38

File names (whole screen): `91mobiles-com-fbb21f_2.png`, `africa-espn-com-7866d3_0.png`, `army-mil-368763_0.png`, `army-mil-cf5d62_0.png`, `army-mod-uk-63417e_0.png`, `army-mod-uk-63417e_1.png`, `barrie-ctvnews-ca-596c2a_0.png`, `canada-ca-3294e6_1.png`, `canada-ca-3294e6_2.png`, `canada-ca-35059f_1.png`, `cbr-com-b73086_0.png`, `cbr-com-b73086_2.png`, `coffeeordie-com-d50984_0.png`, `coffeeordie-com-d50984_1.png`, `dvidshub-net-ceb67e_0.png`, `entertainment-ie-98740c_0.png`, `entertainment-ie-98740c_1.png`, `entertainment-ie-98740c_2.png`, `gamesradar-com-ab5532_1.png`, `gamesradar-com-ab5532_2.png`, `inverse-com-e294b7_0.png`, `joblo-com-5cd4a9_1.png`, `nme-com-5e726a_0.png`, `nofilmschool-com-7968ca_1.png`, `press-start-com-au-6ad892_2.png`, `rollingstone-com-9bd5d2_1.png`, `rollingstone-com-9bd5d2_2.png`, `store-steampowered-com-4758d7_0.png`, `store-steampowered-com-4758d7_2.png`, `stripes-com-114136_0.png`, `studiobinder-com-e1993c_2.png`, `tasteofcinema-com-2d1e32_0.png`, `tasteofcinema-com-2d1e32_1.png`, `thesixthaxis-com-7cdb04_2.png`, `watchmojo-com-244786_0.png`, `whatnerd-com-590468_0.png`

All missed files per model × strategy: `shooting_eval.json` → `missed`.

## Caveats

- Small set (38 screens); per-type groups are smaller still — see the intervals in the CSV.
- Sources are web pages (game stores and reviews, film articles, military training news); a shooting video playing in a player is not covered until the XD-Violence composites are built.
- Labels (kept / firing / aiming) come from a manual review of each screenshot (`data/screens/shooting_review.csv`).
