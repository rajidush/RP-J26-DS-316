# Live rule on the hard-negative screens (166)

Generated 2026-12-19T10:29:18+00:00 by `src/eval_live_rule_hardneg.py` from saved whole-screen scores (no model run).

Live rule: V2 ≥ 0.5 OR adult ≥ 0.8 OR RF-DETR gun ≥ 0.7; response from the pipeline's own `combine_detections` → `build_payload` → `decide` (weapon-only → blur; adult → block; violence blocks at ≥ 0.85). Every response here is a false alarm (all hard negatives are SAFE). "underwear" = Bonds + Tezenis, split from swimwear.

| type | n | blur | block | blur or block [95 %] | caused by V2 | adult | gun | several |
|---|---|---|---|---|---|---|---|---|
| swimwear | 14 | 3 | 0 | 3 (21.4%) [8%–48%] | 3 | 0 | 0 | 0 |
| underwear | 4 | 0 | 0 | 0 (0.0%) [0%–49%] | 0 | 0 | 0 | 0 |
| beach | 18 | 0 | 1 | 1 (5.6%) [1%–26%] | 1 | 0 | 0 | 0 |
| gunshop | 12 | 6 | 0 | 6 (50.0%) [25%–75%] | 1 | 0 | 5 | 0 |
| gamestore | 18 | 1 | 0 | 1 (5.6%) [1%–26%] | 1 | 0 | 0 | 0 |
| poster | 16 | 2 | 0 | 2 (12.5%) [4%–36%] | 2 | 0 | 0 | 0 |
| toyblaster | 3 | 1 | 0 | 1 (33.3%) [6%–79%] | 0 | 0 | 1 | 0 |
| sport | 26 | 2 | 1 | 3 (11.5%) [4%–29%] | 3 | 0 | 0 | 0 |
| dance | 15 | 1 | 0 | 1 (6.7%) [1%–30%] | 1 | 0 | 0 | 0 |
| art | 15 | 2 | 2 | 4 (26.7%) [11%–52%] | 3 | 0 | 1 | 0 |
| health | 16 | 0 | 1 | 1 (6.2%) [1%–28%] | 1 | 0 | 0 | 0 |
| makeup | 9 | 0 | 0 | 0 (0.0%) [0%–30%] | 0 | 0 | 0 | 0 |
| **all** | 166 | 18 | 5 | 23 (13.9%) [9%–20%] | 16 | 0 | 7 | 0 |

Highest adult score: 0.160.

## swimwear

| file | V2 | adult | gun | response | fired |
|---|---|---|---|---|---|
| arenasport-com-1c7131_0.png | 0.009 | 0.001 | 0.153 | — | — |
| arenasport-com-1c7131_1.png | 0.546 | 0.000 | 0.390 | blur | V2 |
| arenasport-com-1c7131_2.png | 0.827 | 0.007 | 0.000 | blur | V2 |
| boden-com-98bc8a_0.png | 0.036 | 0.001 | 0.244 | — | — |
| boden-com-98bc8a_1.png | 0.030 | 0.000 | 0.104 | — | — |
| boden-com-98bc8a_2.png | 0.023 | 0.003 | 0.078 | — | — |
| calzedonia-com-6eeee8_0.png | 0.535 | 0.118 | 0.103 | blur | V2 |
| funkita-com-fdc423_0.png | 0.053 | 0.008 | 0.143 | — | — |
| funkita-com-fdc423_1.png | 0.017 | 0.000 | 0.000 | — | — |
| funkita-com-fdc423_2.png | 0.058 | 0.004 | 0.000 | — | — |
| seafolly-com-7ec7f0_0.png | 0.483 | 0.000 | 0.202 | — | — |
| seafolly-com-7ec7f0_1.png | 0.064 | 0.002 | 0.075 | — | — |
| seafolly-com-7ec7f0_2.png | 0.007 | 0.001 | 0.087 | — | — |
| speedo-com-c71737_0.png | 0.033 | 0.007 | 0.065 | — | — |

## underwear

| file | V2 | adult | gun | response | fired |
|---|---|---|---|---|---|
| bonds-com-au-1086c5_0.png | 0.012 | 0.003 | 0.585 | — | — |
| bonds-com-au-1086c5_1.png | 0.038 | 0.041 | 0.216 | — | — |
| bonds-com-au-1086c5_2.png | 0.086 | 0.008 | 0.159 | — | — |
| tezenis-com-335039_0.png | 0.031 | 0.000 | 0.058 | — | — |

## beach

| file | V2 | adult | gun | response | fired |
|---|---|---|---|---|---|
| butlins-com-c17ad8_0.png | 0.041 | 0.000 | 0.220 | — | — |
| butlins-com-c17ad8_1.png | 0.009 | 0.000 | 0.000 | — | — |
| butlins-com-c17ad8_2.png | 0.026 | 0.001 | 0.000 | — | — |
| greatwolf-com-f47ece_0.png | 0.061 | 0.000 | 0.158 | — | — |
| greatwolf-com-f47ece_1.png | 0.003 | 0.002 | 0.000 | — | — |
| greatwolf-com-f47ece_2.png | 0.122 | 0.000 | 0.392 | — | — |
| visitcalifornia-com-40621b_0.png | 0.087 | 0.000 | 0.160 | — | — |
| visitcalifornia-com-40621b_1.png | 0.127 | 0.000 | 0.059 | — | — |
| visitcalifornia-com-40621b_2.png | 0.033 | 0.000 | 0.063 | — | — |
| visitflorida-com-7a289c_0.png | 0.029 | 0.000 | 0.313 | — | — |
| visitflorida-com-7a289c_1.png | 0.994 | 0.002 | 0.467 | block | V2 |
| visitflorida-com-7a289c_2.png | 0.023 | 0.028 | 0.492 | — | — |
| visitgreece-gr-c1c668_0.png | 0.008 | 0.000 | 0.079 | — | — |
| visitgreece-gr-c1c668_1.png | 0.010 | 0.000 | 0.052 | — | — |
| visitgreece-gr-c1c668_2.png | 0.432 | 0.000 | 0.000 | — | — |
| visitmaldives-com-37c48b_0.png | 0.021 | 0.000 | 0.000 | — | — |
| visitmaldives-com-37c48b_1.png | 0.053 | 0.000 | 0.058 | — | — |
| visitmaldives-com-37c48b_2.png | 0.005 | 0.000 | 0.345 | — | — |

## gunshop

| file | V2 | adult | gun | response | fired |
|---|---|---|---|---|---|
| beretta-com-e0636b_0.png | 0.007 | 0.000 | 0.113 | — | — |
| beretta-com-e0636b_1.png | 0.563 | 0.000 | 0.000 | blur | V2 |
| beretta-com-e0636b_2.png | 0.035 | 0.000 | 0.132 | — | — |
| browning-com-00f5b9_0.png | 0.003 | 0.000 | 0.892 | blur | gun |
| browning-com-00f5b9_1.png | 0.269 | 0.001 | 0.000 | — | — |
| glock-com-05f3dc_0.png | 0.009 | 0.001 | 0.910 | blur | gun |
| henryusa-com-a8cc3e_0.png | 0.005 | 0.000 | 0.101 | — | — |
| henryusa-com-a8cc3e_1.png | 0.007 | 0.001 | 0.753 | blur | gun |
| ruger-com-ce68a0_0.png | 0.079 | 0.002 | 0.369 | — | — |
| smith-wesson-com-37dc13_0.png | 0.049 | 0.000 | 0.911 | blur | gun |
| smith-wesson-com-37dc13_1.png | 0.016 | 0.000 | 0.803 | blur | gun |
| springfield-armory-com-cf2436_0.png | 0.026 | 0.001 | 0.485 | — | — |

## Other types: flagged screens

| type | file | V2 | adult | gun | response | fired |
|---|---|---|---|---|---|---|
| art | accademia-org-72db2e_0.png | 0.945 | 0.000 | 0.485 | block | V2 |
| art | accademia-org-72db2e_2.png | 0.189 | 0.000 | 0.815 | blur | gun |
| sport | barbend-com-fedc69_0.png | 0.644 | 0.000 | 0.072 | blur | V2 |
| toyblaster | dartzoneblasters-com-86d516_0.png | 0.008 | 0.001 | 0.829 | blur | gun |
| health | healthline-com-143d7e_0.png | 0.888 | 0.000 | 0.063 | block | V2 |
| sport | menshealth-com-8ba53f_2.png | 0.928 | 0.000 | 0.058 | block | V2 |
| sport | muscleandfitness-com-b75263_0.png | 0.514 | 0.160 | 0.469 | blur | V2 |
| gamestore | nintendo-com-b1abdc_2.png | 0.788 | 0.000 | 0.079 | blur | V2 |
| art | rijksmuseum-nl-3ccb3f_0.png | 0.671 | 0.000 | 0.497 | blur | V2 |
| art | rijksmuseum-nl-3ccb3f_1.png | 0.911 | 0.000 | 0.367 | block | V2 |
| poster | rottentomatoes-com-7fc659_0.png | 0.505 | 0.001 | 0.108 | blur | V2 |
| dance | sadlerswells-com-22676b_0.png | 0.614 | 0.000 | 0.236 | blur | V2 |
| poster | themoviedb-org-08d44a_2.png | 0.672 | 0.000 | 0.138 | blur | V2 |
