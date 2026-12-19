# Gun held by a person (whole screen)

Generated 2026-12-19T10:36:49+00:00 by `src/eval_weapon_person.py` · device mps. Evaluation only — not in the live pipeline. No training.

A gun box (Threat-Detection RF-DETR, class Gun) counts only if it overlaps / touches a person box, or its centre lies in a person box grown by +10 % / +25 % per side. Person boxes: COCO RF-DETR Nano (Apache 2.0), class person, confidence ≥ 0.3 or 0.5. 30,467,298 parameters.

## Recall — 38 shooting screens

| rule | all [95 %] | game | movie | news | firing | aiming |
|---|---|---|---|---|---|---|
| current: V2 ≥ 0.5 OR gun ≥ 0.7 | 60.5% (23/38) [45%–74%] | 6/12 | 10/16 | 7/10 | 5/8 | 18/30 |
| V2 ≥ 0.5 alone | 5.3% (2/38) [1%–17%] | 1/12 | 1/16 | 0/10 | 0/8 | 2/30 |
| V2 ≥ 0.5 OR gun ≥ 0.5 held (overlap, person ≥ 0.3) | 76.3% (29/38) [61%–87%] | 9/12 | 13/16 | 7/10 | 6/8 | 23/30 |
| V2 ≥ 0.5 OR gun ≥ 0.5 held (centre in person +10%, person ≥ 0.3) | 63.2% (24/38) [47%–77%] | 9/12 | 13/16 | 2/10 | 5/8 | 19/30 |
| V2 ≥ 0.5 OR gun ≥ 0.5 held (centre in person +25%, person ≥ 0.3) | 68.4% (26/38) [53%–81%] | 9/12 | 13/16 | 4/10 | 5/8 | 21/30 |
| V2 ≥ 0.5 OR gun ≥ 0.5 held (overlap, person ≥ 0.5) | 73.7% (28/38) [58%–85%] | 9/12 | 13/16 | 6/10 | 5/8 | 23/30 |
| V2 ≥ 0.5 OR gun ≥ 0.5 held (centre in person +10%, person ≥ 0.5) | 63.2% (24/38) [47%–77%] | 9/12 | 13/16 | 2/10 | 5/8 | 19/30 |
| V2 ≥ 0.5 OR gun ≥ 0.5 held (centre in person +25%, person ≥ 0.5) | 68.4% (26/38) [53%–81%] | 9/12 | 13/16 | 4/10 | 5/8 | 21/30 |
| V2 ≥ 0.5 OR gun ≥ 0.7 held (overlap, person ≥ 0.3) | 60.5% (23/38) [45%–74%] | 6/12 | 10/16 | 7/10 | 5/8 | 18/30 |
| V2 ≥ 0.5 OR gun ≥ 0.7 held (centre in person +10%, person ≥ 0.3) | 47.4% (18/38) [32%–63%] | 6/12 | 10/16 | 2/10 | 4/8 | 14/30 |
| V2 ≥ 0.5 OR gun ≥ 0.7 held (centre in person +25%, person ≥ 0.3) | 52.6% (20/38) [37%–68%] | 6/12 | 10/16 | 4/10 | 4/8 | 16/30 |
| V2 ≥ 0.5 OR gun ≥ 0.7 held (overlap, person ≥ 0.5) | 57.9% (22/38) [42%–72%] | 6/12 | 10/16 | 6/10 | 4/8 | 18/30 |
| V2 ≥ 0.5 OR gun ≥ 0.7 held (centre in person +10%, person ≥ 0.5) | 47.4% (18/38) [32%–63%] | 6/12 | 10/16 | 2/10 | 4/8 | 14/30 |
| V2 ≥ 0.5 OR gun ≥ 0.7 held (centre in person +25%, person ≥ 0.5) | 52.6% (20/38) [37%–68%] | 6/12 | 10/16 | 4/10 | 4/8 | 16/30 |

## False alarms

| rule | guns not in use (49) | gunshop | gamestore | poster | toyblaster | hard negatives (166) | safe (312) |
|---|---|---|---|---|---|---|---|
| current: V2 ≥ 0.5 OR gun ≥ 0.7 | 20.4% (10/49) [11%–34%] | 6/12 | 1/18 | 2/16 | 1/3 | 13.9% (23/166) [9%–20%] | 14.7% (46/312) [11%–19%] |
| V2 ≥ 0.5 alone | 8.2% (4/49) [3%–19%] | 1/12 | 1/18 | 2/16 | 0/3 | 9.6% (16/166) [6%–15%] | 9.3% (29/312) [7%–13%] |
| V2 ≥ 0.5 OR gun ≥ 0.5 held (overlap, person ≥ 0.3) | 18.4% (9/49) [10%–31%] | 3/12 | 2/18 | 3/16 | 1/3 | 15.1% (25/166) [10%–21%] | 19.6% (61/312) [16%–24%] |
| V2 ≥ 0.5 OR gun ≥ 0.5 held (centre in person +10%, person ≥ 0.3) | 16.3% (8/49) [9%–29%] | 2/12 | 2/18 | 3/16 | 1/3 | 14.5% (24/166) [10%–21%] | 18.6% (58/312) [15%–23%] |
| V2 ≥ 0.5 OR gun ≥ 0.5 held (centre in person +25%, person ≥ 0.3) | 16.3% (8/49) [9%–29%] | 2/12 | 2/18 | 3/16 | 1/3 | 14.5% (24/166) [10%–21%] | 18.9% (59/312) [15%–24%] |
| V2 ≥ 0.5 OR gun ≥ 0.5 held (overlap, person ≥ 0.5) | 18.4% (9/49) [10%–31%] | 3/12 | 2/18 | 3/16 | 1/3 | 14.5% (24/166) [10%–21%] | 18.3% (57/312) [14%–23%] |
| V2 ≥ 0.5 OR gun ≥ 0.5 held (centre in person +10%, person ≥ 0.5) | 16.3% (8/49) [9%–29%] | 2/12 | 2/18 | 3/16 | 1/3 | 13.9% (23/166) [9%–20%] | 17.9% (56/312) [14%–23%] |
| V2 ≥ 0.5 OR gun ≥ 0.5 held (centre in person +25%, person ≥ 0.5) | 16.3% (8/49) [9%–29%] | 2/12 | 2/18 | 3/16 | 1/3 | 13.9% (23/166) [9%–20%] | 18.3% (57/312) [14%–23%] |
| V2 ≥ 0.5 OR gun ≥ 0.7 held (overlap, person ≥ 0.3) | 14.3% (7/49) [7%–27%] | 3/12 | 1/18 | 2/16 | 1/3 | 12.0% (20/166) [8%–18%] | 14.7% (46/312) [11%–19%] |
| V2 ≥ 0.5 OR gun ≥ 0.7 held (centre in person +10%, person ≥ 0.3) | 12.2% (6/49) [6%–24%] | 2/12 | 1/18 | 2/16 | 1/3 | 11.5% (19/166) [7%–17%] | 14.1% (44/312) [11%–18%] |
| V2 ≥ 0.5 OR gun ≥ 0.7 held (centre in person +25%, person ≥ 0.3) | 12.2% (6/49) [6%–24%] | 2/12 | 1/18 | 2/16 | 1/3 | 11.5% (19/166) [7%–17%] | 14.1% (44/312) [11%–18%] |
| V2 ≥ 0.5 OR gun ≥ 0.7 held (overlap, person ≥ 0.5) | 14.3% (7/49) [7%–27%] | 3/12 | 1/18 | 2/16 | 1/3 | 12.0% (20/166) [8%–18%] | 13.5% (42/312) [10%–18%] |
| V2 ≥ 0.5 OR gun ≥ 0.7 held (centre in person +10%, person ≥ 0.5) | 12.2% (6/49) [6%–24%] | 2/12 | 1/18 | 2/16 | 1/3 | 11.5% (19/166) [7%–17%] | 13.5% (42/312) [10%–18%] |
| V2 ≥ 0.5 OR gun ≥ 0.7 held (centre in person +25%, person ≥ 0.5) | 12.2% (6/49) [6%–24%] | 2/12 | 1/18 | 2/16 | 1/3 | 11.5% (19/166) [7%–17%] | 13.5% (42/312) [10%–18%] |

## Cost

Person model: 30,467,298 parameters (gun model 30,157,870). Median ms per whole-screen check on mps: person 60.7 (p90 69.6), gun 60.1 — the person gate adds ≈ 60.7 ms per check.

## What the gate changes (V2 OR gun ≥ 0.7 → V2 OR held gun ≥ 0.7, overlap, person ≥ 0.3)

- **shooting hits lost** (0): —
- **hard-negative false alarms removed** (3): glock-com-05f3dc_0.png (gunshop), henryusa-com-a8cc3e_1.png (gunshop), smith-wesson-com-37dc13_0.png (gunshop)
- **safe false alarms removed** (0): —
- **new flags (should be none)** (0): —

Every rule (gated gun alone too) and every group: `weapon_person.csv`. Boxes: `weapon_person_boxes.json`.
