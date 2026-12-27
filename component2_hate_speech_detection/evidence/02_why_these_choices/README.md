# Why these choices

One file for each main choice. Each file gives the options, the numbers, the decision, the proof and the limits.

| | Choice | How I decided | Main number |
|---|---|---|---|
| [D01](D01_two_text_models.md) | Two text models, not one | Measured | They catch different kinds of harm |
| [D02](D02_corroboration_rule.md) | The two models must support each other | Measured | False alerts on Davidson 60 to 31 of 300 |
| [D03](D03_framing_check.md) | Protect a child who reports harm | Measured | Alerts on reporting messages 2 to 0 of 12 |
| [D04](D04_gaming_cap.md) | Limit the model scores in game talk | Worked out from another rule, then measured | Gaming alerts 1 to 0 of 16 |
| [D05](D05_age_thresholds.md) | Different thresholds for each age group | Design starting values, then checked | 0.55, 0.65 and 0.75 |
| [D06](D06_self_harm_model.md) | A separate self-harm model | Measured | 6 to 34 of 40 caught |
| [D07](D07_grooming_model.md) | A separate grooming model | Measured | 24 to 33 of 60 caught |
| [D08](D08_meme_model.md) | Frozen CLIP with a small trained head | Measured | AUROC 0.751 against 0.675 |
| [D09](D09_small_fast_models.md) | ONNX and INT8 | Measured | 0 decisions changed |
| [D10](D10_screen_reading.md) | Read only what changed on the screen | Measured | 1,049 ms to 243 ms |

Unless I say something else, the numbers are for age 12 and come from [step9.md](../../evaluation/results/step9.md).

**About papers.** The papers named in these files support the method. None of them gives my exact numbers.

**Earlier prototype.** Some choices were first measured in my own prototype, which is in a separate repository. I mark those numbers "prototype". Their raw files are not in this repository, so I also give the later measurement made here where there is one.
