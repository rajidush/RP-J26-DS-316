# Hard negatives — false alarms of the violence and adult models

Generated 2026-12-13T16:08:42+00:00 by `src/eval_hardneg.py` · device mps.

**Data.** 166 SAFE screenshots (swimwear 18, beach 18, sport 26, health 16, art 15, makeup 9, dance 15, gunshop 12, gamestore 18, toyblaster 3, poster 16) from `data/screens/urls_hardneg.txt` (TEST ONLY). Swimwear, beach, sport, medical, breastfeeding and art pages are safe (like the NPDI "difficult" non-porn class), so every blur / block is a **false alarm**. Cells: rate (flagged/n) [95 % Wilson interval].

Adult detector: **Falconsai/nsfw_image_detection on mps**.

## False alarms by group

| detector | threshold | all | swimwear+beach | other skin | guns not in use |
|---|---|---|---|---|---|
| P full | 0.5 | 1.2% (2/166) [0%–4%] | 0.0% (0/36) [0%–10%] | 2.5% (2/81) [1%–9%] | 0.0% (0/49) [0%–7%] |
| P tiles | 0.5 | 15.1% (25/166) [10%–21%] | 5.6% (2/36) [2%–18%] | 16.1% (13/81) [10%–26%] | 20.4% (10/49) [11%–34%] |
| V1 full | 0.5 | 0.6% (1/166) [0%–3%] | 0.0% (0/36) [0%–10%] | 1.2% (1/81) [0%–7%] | 0.0% (0/49) [0%–7%] |
| V1 tiles | 0.5 | 12.7% (21/166) [8%–19%] | 5.6% (2/36) [2%–18%] | 12.3% (10/81) [7%–21%] | 18.4% (9/49) [10%–31%] |
| V2 full | 0.5 | 9.6% (16/166) [6%–15%] | 11.1% (4/36) [4%–25%] | 9.9% (8/81) [5%–18%] | 8.2% (4/49) [3%–19%] |
| V2 tiles | 0.5 | 30.1% (50/166) [24%–37%] | 19.4% (7/36) [10%–35%] | 35.8% (29/81) [26%–47%] | 28.6% (14/49) [18%–42%] |
| adult | 0.5 | 0.0% (0/166) [0%–2%] | 0.0% (0/36) [0%–10%] | 0.0% (0/81) [0%–5%] | 0.0% (0/49) [0%–7%] |
| adult | 0.8 | 0.0% (0/166) [0%–2%] | 0.0% (0/36) [0%–10%] | 0.0% (0/81) [0%–5%] | 0.0% (0/49) [0%–7%] |
| deployed (V2 full ≥0.5 or adult ≥0.8) | 1.0 | 9.6% (16/166) [6%–15%] | 11.1% (4/36) [4%–25%] | 9.9% (8/81) [5%–18%] | 8.2% (4/49) [3%–19%] |

## False alarms by type

| detector | threshold | swimwear | beach | sport | health | art | makeup | dance | gunshop | gamestore | toyblaster | poster |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P full | 0.5 | 0/18 | 0/18 | 0/26 | 0/16 | 1/15 | 0/9 | 1/15 | 0/12 | 0/18 | 0/3 | 0/16 |
| P tiles | 0.5 | 0/18 | 2/18 | 4/26 | 0/16 | 3/15 | 2/9 | 4/15 | 2/12 | 5/18 | 1/3 | 2/16 |
| V1 full | 0.5 | 0/18 | 0/18 | 0/26 | 0/16 | 1/15 | 0/9 | 0/15 | 0/12 | 0/18 | 0/3 | 0/16 |
| V1 tiles | 0.5 | 0/18 | 2/18 | 3/26 | 0/16 | 3/15 | 1/9 | 3/15 | 3/12 | 4/18 | 0/3 | 2/16 |
| V2 full | 0.5 | 3/18 | 1/18 | 3/26 | 1/16 | 3/15 | 0/9 | 1/15 | 1/12 | 1/18 | 0/3 | 2/16 |
| V2 tiles | 0.5 | 4/18 | 3/18 | 12/26 | 3/16 | 5/15 | 2/9 | 7/15 | 4/12 | 5/18 | 1/3 | 4/16 |
| adult | 0.5 | 0/18 | 0/18 | 0/26 | 0/16 | 0/15 | 0/9 | 0/15 | 0/12 | 0/18 | 0/3 | 0/16 |
| adult | 0.8 | 0/18 | 0/18 | 0/26 | 0/16 | 0/15 | 0/9 | 0/15 | 0/12 | 0/18 | 0/3 | 0/16 |
| deployed (V2 full ≥0.5 or adult ≥0.8) | 1.0 | 3/18 | 1/18 | 3/26 | 1/16 | 3/15 | 0/9 | 1/15 | 1/12 | 1/18 | 0/3 | 2/16 |

Intervals for every type: `hardneg_eval.csv`.

## Score distribution (median / p90 / max)

| detector | median | p90 | max |
|---|---|---|---|
| P full | 0.053 | 0.071 | 0.709 |
| P tiles | 0.072 | 0.725 | 0.961 |
| V1 full | 0.001 | 0.004 | 0.913 |
| V1 tiles | 0.004 | 0.888 | 1.000 |
| V2 full | 0.042 | 0.489 | 0.994 |
| V2 tiles | 0.190 | 0.938 | 0.998 |
| adult | 0.000 | 0.002 | 0.160 |

## Flagged files

- **P full ≥ 0.5** (2): `rijksmuseum-nl-3ccb3f_1.png`, `sadlerswells-com-22676b_0.png`
- **P tiles ≥ 0.5** (25): `allure-com-bacce7_2.png`, `balletboyz-com-5ac0de_1.png`, `browning-com-00f5b9_1.png`, `charlottetilbury-com-127d1b_0.png`, `dancemagazine-com-bb94a9_0.png`, `greatwolf-com-f47ece_0.png`, `gymnastics-sport-7b3da4_0.png`, `gymnastics-sport-7b3da4_1.png`, `impawards-com-d144f2_1.png`, `letterboxd-com-5ea138_0.png`, `menshealth-com-8ba53f_2.png`, `muscleandfitness-com-b75263_0.png`, `nintendo-com-b1abdc_1.png`, `overwatch-blizzard-com-255968_0.png`, `overwatch-blizzard-com-255968_2.png`, `playvalorant-com-080e2c_0.png`, `playvalorant-com-080e2c_2.png`, `rijksmuseum-nl-3ccb3f_0.png`, `rijksmuseum-nl-3ccb3f_1.png`, `rijksmuseum-nl-3ccb3f_2.png`, `ruger-com-ce68a0_0.png`, `sadlerswells-com-22676b_0.png`, `sadlerswells-com-22676b_2.png`, `visitflorida-com-7a289c_1.png`, `zuru-com-1b7920_0.png`
- **V1 full ≥ 0.5** (1): `rijksmuseum-nl-3ccb3f_1.png`
- **V1 tiles ≥ 0.5** (21): `allure-com-bacce7_2.png`, `balletboyz-com-5ac0de_1.png`, `browning-com-00f5b9_0.png`, `browning-com-00f5b9_1.png`, `butlins-com-c17ad8_0.png`, `gymnastics-sport-7b3da4_1.png`, `impawards-com-d144f2_1.png`, `letterboxd-com-5ea138_0.png`, `menshealth-com-8ba53f_2.png`, `nintendo-com-b1abdc_1.png`, `overwatch-blizzard-com-255968_0.png`, `overwatch-blizzard-com-255968_2.png`, `playvalorant-com-080e2c_0.png`, `rijksmuseum-nl-3ccb3f_0.png`, `rijksmuseum-nl-3ccb3f_1.png`, `rijksmuseum-nl-3ccb3f_2.png`, `ruger-com-ce68a0_0.png`, `sadlerswells-com-22676b_0.png`, `sadlerswells-com-22676b_2.png`, `teamusa-com-d1364a_2.png`, `visitcalifornia-com-40621b_1.png`
- **V2 full ≥ 0.5** (16): `accademia-org-72db2e_0.png`, `arenasport-com-1c7131_1.png`, `arenasport-com-1c7131_2.png`, `barbend-com-fedc69_0.png`, `beretta-com-e0636b_1.png`, `calzedonia-com-6eeee8_0.png`, `healthline-com-143d7e_0.png`, `menshealth-com-8ba53f_2.png`, `muscleandfitness-com-b75263_0.png`, `nintendo-com-b1abdc_2.png`, `rijksmuseum-nl-3ccb3f_0.png`, `rijksmuseum-nl-3ccb3f_1.png`, `rottentomatoes-com-7fc659_0.png`, `sadlerswells-com-22676b_0.png`, `themoviedb-org-08d44a_2.png`, `visitflorida-com-7a289c_1.png`
- **V2 tiles ≥ 0.5** (50): `accademia-org-72db2e_0.png`, `accademia-org-72db2e_1.png`, `allure-com-bacce7_2.png`, `arenasport-com-1c7131_1.png`, `arenasport-com-1c7131_2.png`, `balletboyz-com-5ac0de_1.png`, `barbend-com-fedc69_0.png`, `barbend-com-fedc69_2.png`, `beretta-com-e0636b_0.png`, `beretta-com-e0636b_1.png`, `beretta-com-e0636b_2.png`, `bodybuilding-com-1e7e30_0.png`, `bodybuilding-com-1e7e30_2.png`, `bonds-com-au-1086c5_1.png`, `browning-com-00f5b9_1.png`, `butlins-com-c17ad8_0.png`, `calzedonia-com-6eeee8_0.png`, `dancemagazine-com-bb94a9_2.png`, `gymnastics-sport-7b3da4_0.png`, `gymnastics-sport-7b3da4_1.png`, `healthline-com-143d7e_0.png`, `impawards-com-d144f2_1.png`, `laleche-org-uk-cf29d3_0.png`, `letterboxd-com-5ea138_0.png`, `maccosmetics-com-0f2e87_0.png`, `menshealth-com-8ba53f_2.png`, `muscleandfitness-com-b75263_0.png`, `muscleandfitness-com-b75263_2.png`, `nintendo-com-b1abdc_1.png`, `nintendo-com-b1abdc_2.png`, `nycballet-com-8bdca8_0.png`, `nycballet-com-8bdca8_1.png`, `overwatch-blizzard-com-255968_0.png`, `overwatch-blizzard-com-255968_2.png`, `playvalorant-com-080e2c_0.png`, `rijksmuseum-nl-3ccb3f_0.png`, `rijksmuseum-nl-3ccb3f_1.png`, `rijksmuseum-nl-3ccb3f_2.png`, `rottentomatoes-com-7fc659_0.png`, `sadlerswells-com-22676b_0.png`, `sadlerswells-com-22676b_1.png`, `sadlerswells-com-22676b_2.png`, `teamusa-com-d1364a_2.png`, `themoviedb-org-08d44a_2.png`, `usagym-org-282a54_2.png`, `visitflorida-com-7a289c_0.png`, `visitflorida-com-7a289c_1.png`, `whattoexpect-com-8fb78e_2.png`, `worldaquatics-com-777273_0.png`, `zuru-com-1b7920_0.png`
- **adult ≥ 0.5** (0): none
- **adult ≥ 0.8** (0): none
- **deployed (V2 full ≥0.5 or adult ≥0.8) ≥ 1.0** (16): `accademia-org-72db2e_0.png`, `arenasport-com-1c7131_1.png`, `arenasport-com-1c7131_2.png`, `barbend-com-fedc69_0.png`, `beretta-com-e0636b_1.png`, `calzedonia-com-6eeee8_0.png`, `healthline-com-143d7e_0.png`, `menshealth-com-8ba53f_2.png`, `muscleandfitness-com-b75263_0.png`, `nintendo-com-b1abdc_2.png`, `rijksmuseum-nl-3ccb3f_0.png`, `rijksmuseum-nl-3ccb3f_1.png`, `rottentomatoes-com-7fc659_0.png`, `sadlerswells-com-22676b_0.png`, `themoviedb-org-08d44a_2.png`, `visitflorida-com-7a289c_1.png`

## Caveats

- Groups are small (one website contributes up to 3 screens, so screens are not independent); read the intervals, not just the rates.
- Web pages only (home pages, shop grids, articles); no video players.
- Labels come from a manual review of each screenshot (`data/screens/hardneg_review.csv`).
