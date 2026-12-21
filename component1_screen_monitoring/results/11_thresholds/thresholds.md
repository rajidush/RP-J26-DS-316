# Thresholds derived on validation data, reported on test data

Generated 2026-12-19T10:58:09+00:00 by `src/derive_thresholds.py`. Evaluation only — the live thresholds in `config.py` are unchanged. All scores are whole screen (the live default mode). Thresholds searched on a 0.01 grid, ties → lowest. Cells: rate (k/n) [95 % Wilson interval].

Blur and block form a two-threshold reject-option / three-way decision (Chow 1970; Yao 2010): below the blur threshold → allow, between → blur, at or above the block threshold → block.

## 1. Violence V2

Validation: the fine-tune's screen VAL split, whole-screen composites only (112 violent / 112 safe; 22 websites; val tiles excluded — the live mode does not classify tiles). Test: the 520 screen test set (208 violent composites, 312 safe screens). No website of the val split is in the test set (`results/04_screen_finetune/screen_train_leakage.json`).

| threshold | criterion | formula | reference | value | val recall | val false alarms | test recall (208) | test false alarms (312) |
|---|---|---|---|---|---|---|---|---|
| V2 blur | Bayes rule, equal costs | flag if P(violent) ≥ c10 / (c10 + c01) = 0.5 | Elkan 2001 | **0.5** | 51.8% (58/112) [42.6%–60.8%] | 5.4% (6/112) [2.5%–11.2%] | 54.8% (114/208) [48.0%–61.4%] | 9.3% (29/312) [6.6%–13.0%] |
| V2 blur | max F1 | argmax_t F1(t) on validation | — | **0.25** | 73.2% (82/112) [64.3%–80.5%] | 11.6% (13/112) [6.9%–18.9%] | 70.7% (147/208) [64.2%–76.4%] | 17.6% (55/312) [13.8%–22.2%] |
| V2 blur | Youden's J | argmax_t TPR(t) − FPR(t) on validation | Youden 1950 | **0.25** | 73.2% (82/112) [64.3%–80.5%] | 11.6% (13/112) [6.9%–18.9%] | 70.7% (147/208) [64.2%–76.4%] | 17.6% (55/312) [13.8%–22.2%] |
| V2 block | Neyman–Pearson, α = 1% | lowest t with FPR_val(t) ≤ 1% on safe validation screens | Neyman & Pearson 1933; Scott & Nowak 2005 | **0.95** | 26.8% (30/112) [19.4%–35.7%] | 0.9% (1/112) [0.2%–4.9%] | 26.9% (56/208) [21.3%–33.3%] | 1.9% (6/312) [0.9%–4.1%] |
| V2 block | Neyman–Pearson, α = 2% | lowest t with FPR_val(t) ≤ 2% on safe validation screens | Neyman & Pearson 1933; Scott & Nowak 2005 | **0.9** | 34.8% (39/112) [26.6%–44.0%] | 1.8% (2/112) [0.5%–6.3%] | 35.1% (73/208) [28.9%–41.8%] | 2.6% (8/312) [1.3%–5.0%] |
| V2 blur | current (hand-set) | config.py before 2026-12-19 | — | **0.5** | 51.8% (58/112) [42.6%–60.8%] | 5.4% (6/112) [2.5%–11.2%] | 54.8% (114/208) [48.0%–61.4%] | 9.3% (29/312) [6.6%–13.0%] |
| V2 block | current (hand-set) | config.py before 2026-12-19 | — | **0.85** | 37.5% (42/112) [29.1%–46.7%] | 2.7% (3/112) [0.9%–7.6%] | 37.5% (78/208) [31.2%–44.2%] | 3.5% (11/312) [2.0%–6.2%] |

For a block threshold, recall = share of violent screens BLOCKED and false alarms = safe screens BLOCKED.

## 2. Website split (weapon and adult)

One split over the shooting, hard-negative and safe screens: 121 websites, each in ONE half (seed 7, stratified by set × type). Composite safe screens take the website of their background page.

| set | type | val | test |
|---|---|---|---|
| hardneg | art | 8 | 7 |
| hardneg | beach | 9 | 9 |
| hardneg | dance | 6 | 9 |
| hardneg | gamestore | 9 | 9 |
| hardneg | gunshop | 6 | 6 |
| hardneg | health | 8 | 8 |
| hardneg | makeup | 5 | 4 |
| hardneg | poster | 8 | 8 |
| hardneg | sport | 13 | 13 |
| hardneg | swimwear | 9 | 9 |
| hardneg | toyblaster | 2 | 1 |
| safe | composite | 104 | 104 |
| safe | scraped | 52 | 52 |
| shooting | game | 6 | 6 |
| shooting | movie | 8 | 8 |
| shooting | news | 5 | 5 |

## 3. Weapon — rule V2 ≥ 0.5 OR RF-DETR gun ≥ t

Neyman–Pearson at α = 5 % on safe + hard-negative validation screens. V2 ≥ 0.5 alone already gives 13.8% (33/239) [10.0%–18.8%] on those validation screens (test 5.0% (12/239) [2.9%–8.6%]), so three readings of the constraint are reported. The two halves differ in V2's false alarms because websites cluster (whole sites move together); the shooting halves are 19 screens each, so the intervals are wide.

| criterion | formula | value | val FA gun alone | val FA added by gun | val FA rule | val recall | test recall (shooting) | test FA rule (safe + hard neg.) | test FA gun alone |
|---|---|---|---|---|---|---|---|---|---|
| Neyman–Pearson, α = 5 % (rule) | lowest t with FPR_val(V2 ≥ 0.5 OR gun ≥ t) ≤ 5 % | **none** | infeasible: V2 ≥ 0.5 alone already exceeds 5 % on the validation negatives | | | | | | |
| Neyman–Pearson, α = 5 % (gun) | lowest t with FPR_val(gun ≥ t) ≤ 5 % | **0.69** | 4.2% (10/239) [2.3%–7.5%] | 3.8% (9/239) [2.0%–7.0%] | 17.6% (42/239) [13.3%–22.9%] | 57.9% (11/19) [36.3%–76.9%] | 63.2% (12/19) [41.0%–80.8%] | 12.6% (30/239) [8.9%–17.3%] | 8.0% (19/239) [5.1%–12.1%] |
| Neyman–Pearson, α = 5 % (added) | lowest t with FPR_val(gun ≥ t AND V2 < 0.5) ≤ 5 % | **0.63** | 5.4% (13/239) [3.2%–9.1%] | 4.6% (11/239) [2.6%–8.1%] | 18.4% (44/239) [14.0%–23.8%] | 63.2% (12/19) [41.0%–80.8%] | 63.2% (12/19) [41.0%–80.8%] | 13.0% (31/239) [9.3%–17.8%] | 8.8% (21/239) [5.8%–13.1%] |
| current (hand-set) | config.py before 2026-12-19 | **0.7** | 3.8% (9/239) [2.0%–7.0%] | 3.4% (8/239) [1.7%–6.5%] | 17.2% (41/239) [12.9%–22.4%] | 57.9% (11/19) [36.3%–76.9%] | 63.2% (12/19) [41.0%–80.8%] | 11.7% (28/239) [8.2%–16.4%] | 7.1% (17/239) [4.5%–11.1%] |

Test recall by group (rule):

| criterion | value | game | movie | news | firing | aiming | test FA hard neg. | test FA safe |
|---|---|---|---|---|---|---|---|---|
| Neyman–Pearson, α = 5 % (gun) | 0.69 | 3/6 | 6/8 | 3/5 | 2/3 | 10/16 | 13.2% (11/83) [7.6%–22.2%] | 12.2% (19/156) [7.9%–18.2%] |
| Neyman–Pearson, α = 5 % (added) | 0.63 | 3/6 | 6/8 | 3/5 | 2/3 | 10/16 | 13.2% (11/83) [7.6%–22.2%] | 12.8% (20/156) [8.5%–19.0%] |
| current (hand-set) | 0.7 | 3/6 | 6/8 | 3/5 | 2/3 | 10/16 | 10.8% (9/83) [5.8%–19.3%] | 12.2% (19/156) [7.9%–18.2%] |

## 4. Adult — block threshold

| criterion | formula | value | val false alarms | test false alarms | highest score val / test |
|---|---|---|---|---|---|
| Neyman–Pearson, α = 1 % | lowest t with FPR_val(t) ≤ 1 % on safe + hard-negative validation screens | **0.03** | 0.8% (2/239) [0.2%–3.0%] | 0.4% (1/239) [0.1%–2.3%] | 0.160 / 0.118 |
| current (hand-set) | config.py before 2026-12-19 | **0.8** | 0.0% (0/239) [0.0%–1.6%] | 0.0% (0/239) [0.0%–1.6%] | 0.160 / 0.118 |

**Recall cannot be measured**: no set contains adult content (none was collected, by policy). A Neyman–Pearson threshold only bounds false alarms; with no positives it does not trade them against missed detections, so the lowest such threshold says nothing about whether real adult content is caught.

## References

- **Elkan 2001** — C. Elkan, "The Foundations of Cost-Sensitive Learning", IJCAI 2001.
- **Neyman & Pearson 1933** — J. Neyman, E. S. Pearson, "On the Problem of the Most Efficient Tests of Statistical Hypotheses", Phil. Trans. R. Soc. A 231, 1933.
- **Scott & Nowak 2005** — C. Scott, R. Nowak, "A Neyman-Pearson Approach to Statistical Learning", IEEE Trans. Information Theory 51(11), 2005.
- **Youden 1950** — W. J. Youden, "Index for Rating Diagnostic Tests", Cancer 3(1), 1950.
- **Chow 1970** — C. K. Chow, "On Optimum Recognition Error and Reject Tradeoff", IEEE Trans. Information Theory 16(1), 1970.
- **Yao 2010** — Y. Yao, "Three-way decisions with probabilistic rough sets", Information Sciences 180(3), 2010.
