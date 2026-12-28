# Dataset card: Component 3 → Component 4 simulated session records (ages 8–15)

**From:** Component 3, Socratic Educator (IT23155466)
**For:** Component 4, Behavioral Profiling / XAI (IT23135116), for emotion-clustering and anomaly development
**Version:** written by `component4_dataset.py finish` (ticket pp2-validation/15; spec stories 64, 65). It replaces
the 6 Oct 2026 set (40 children aged 9–12), which stays in git history.
**Scored by:** the rules arm (`src/assessor.py`, `RulesAssessor`: the codebook phrase rules), live, by the controller during the simulated sessions.

## In one paragraph

This dataset has 479 dialogue sessions from 48 **simulated** children aged 8–15, 8–12 sessions per
child, from 2026-10-05 to 2026-12-13. A model played each child and answered every line of the **real Component 3
controller** as a child of its age band types (the PP2 simulated children, ticket 06). The controller produced the record it
would send to Component 4 in production. Every record validates against
`docs/interface-contracts/comp3_to_comp4.schema.json`, the contract `generate_report()` consumes, and Component 4's
`emotional_pattern.clean_sessions` accepts the file. The data is synthetic: use it to build and validate the pipeline,
not to draw conclusions about real children.

## Coverage

| Age band | Children | Sessions |
|---|---|---|
| 8-10 | 16 | 158 |
| 11-13 | 16 | 158 |
| 14-15 | 16 | 163 |

| Generator | Children | Sessions | Models |
|---|---|---|---|
| gemini | 39 | 388 | google/gemini-3.8-flash |
| gemma | 9 | 91 | google/gemma-3-27b-it |

A child keeps one age band, interest and generator over all its sessions. Each band has the same number of children
of each primary profile (calm_reflective 12, defensive 12, distressed 12, withdrawn 12). A session follows its child's primary profile
with probability 0.7; in this set 44%–100% of a child's sessions do (mean 78%).

## Files

| File | Rows | Use it for |
|---|---|---|
| `educator_sessions.jsonl` | 479 | **Main input.** One contract record per session, plus `child_id`. Prefer this file: it has real JSON booleans. |
| `educator_sessions.csv` | 479 | The same data as CSV (booleans are written `True`/`False`). Do not re-save it from Excel, which rewrites values. |
| `seed_vs_output.csv` | 479 | **Evaluation only:** each session's age band, generator, the child's primary profile and the session's profile. |
| `scenario_seeds.csv` | 479 | Generation parameters per session (age band, profile, interest, generator, risk category, detector confidence, simulated time). |
| `child_replies.jsonl` | 479 | The simulated dialogues (educator lines and child replies). Component 3 does **not** send these to Component 4 in production (privacy), so do not build features on them. The rescore command reads them. |
| `dataset.json` | 1 | Which assessor arm scored `emotional_state` and `self_regulation_shown`, the plan's rule and child profiles, and the child models; the card is written from it and the files above. |

The IDs are new (`C2-…` children, `S2-…` sessions), so this set can be imported beside the 6 Oct set
(`scripts/import_comp3_sessions.py`) without clashing.

## Columns in `educator_sessions.jsonl`

| Column | Values (counts) | Meaning | Child-level signal? |
|---|---|---|---|
| `child_id` | 48 children | Added by the data harness for grouping. **Not in the production contract.** | (grouping key) |
| `session_id` | S2-000001… | Unique per session | — |
| `timestamp` | ISO 8601, UTC | Simulated time: a random day in 10 weeks, 15:00–21:59 | **No**, random |
| `emotional_state` | distressed 240, unclear 167, defensive 36, calm 36 | The child's state, derived by the assessor from three labels per reply (expressed emotion, distress severity, stance) | **Yes, the main signal** |
| `self_regulation_shown` | False 295, True 184 | The child **constructed** their own safer plan; a plan picked from the educator's options or echoed back does not count | **Yes** |
| `dialogue_turns` | 4: 277, 3: 80, 2: 61, 1: 61 | Lines asked, all answered here (a refusal ends early; "I don't know" gets an easier question) | **Yes** |
| `risk_level` | low 194, moderate 181, high 104 | Bucket of the *upstream detector's* confidence (≥0.85 high, ≥0.50 moderate) | **No**, random per session |
| `escalation_flag` | True 346, False 133 | Parent review: high risk, a distressed child, or (ADR 0008) a child who disengaged at moderate or high risk | Partly, through distress and disengagement |
| `dialogue_summary` | e.g. "4 turns; risk_category=self_harm_imagery; escalated: emotional_state=distressed" | Redacted, parent-safe summary; says why a session escalated | **No** |

## How to use it for clustering

Component 4's own loader builds the per-child features:

```python
import pandas as pd
from component4_profiling_xai.src.emotional_pattern import build_features, clean_sessions
X = build_features(clean_sessions(pd.read_csv("educator_sessions.csv")))   # one row per child, 6 features
```

Leave `risk_level`, `escalation_flag` and `timestamp` out of the *emotion* features, because the generator randomises
them per session. `seed_vs_output.csv` → `primary_archetype` is each child's generated profile: use it **only for
scoring** your clusters (Adjusted Rand Index), never as a feature.

**Reference result**, as it came out (KMeans, `random_state=42`, `n_init=10`, standardised features, ARI against the
planned primary profile):

| k | silhouette | ARI vs primary profile |
|---|---|---|
| 2 | 0.368 | 0.319 |
| 3 | 0.363 | 0.300 |
| 4 | 0.354 | 0.255 |
| 5 | 0.345 | 0.340 |

Silhouette is highest at k=2. The profiles are cleaner than real children would be (see the limitations).

## How `emotional_state` was produced

Every child reply gets three labels from Component 3's codebook: expressed emotion (GoEmotions' Ekman grouping),
distress severity (ReachOut triage: none, past, current mild, current acute) and stance (Motivational Interviewing
client language, plus disengaged). One fixed rule derives the state: current distress gives `distressed`, else sustain
talk or discord gives `defensive`, else disengagement gives `unclear`, else `calm` (ADR 0006). The assessor returns the
phrases or scores behind each label, which Component 3 keeps for its XAI hand-off. How well each arm agrees with human
raters is measured in tickets 18–19, on other sessions; this card claims no accuracy.

## Limitations (read before reporting results)

1. **Simulated children.** Every reply was written by a model playing a child from a short persona (age band,
   profile, interest). They are not real children; results show that the pipeline works, not how children behave.
2. **Clean structure by design.** Each child keeps one primary profile in most sessions, so clusters will look cleaner
   than with real data.
3. **Generators differ.** gemini plays 39 children, gemma plays 9 children. Ticket 06 found Gemma's children
   use emojis and sometimes drift from their profile; compare clusters per generator before trusting a pattern.
4. **No session history.** Each session ran on its own: the child model does not remember earlier sessions, and the
   repeat opening line (ticket 29) never appears. The trigger gate (ticket 28) is not applied, so every planned session
   ran as a conversation.
5. **Template educator.** INQUIRE used the template arm and INTERCEPT its template line (FSMController with the rules assessor; INQUIRE template arm; INTERCEPT template line (StubInterceptGenerator: no local model in the notebook)).
6. **Small sample:** 48 children. Treat silhouette values with care.
7. **Will be rescored.** When ticket 19 picks the winning classifier arm, run
   `python component4_dataset.py rescore --arm <arm>`. Only `emotional_state` and `self_regulation_shown` change, and
   the columns and format stay the same. `escalation_flag` keeps the value the dialogue gave it, so a rescored record
   can show `distressed` without escalation; the command reports how many do.

## Provenance / reproduce

- **Plan:** `python component4_dataset.py plan` (seed 20261225); 4 children per primary archetype in each age band; 8-12 sessions per child; a session follows the child's primary archetype with probability 0.7, else one drawn by weight; about 1 in 5 children per band to Gemma, taken in turn from each archetype; drawn before any reply exists.
- **Child replies:** `python simulate_children.py run --plan <run folder>/plan.json --generator gemini|gemma ...`
  (notebook `notebooks/simulate_children_colab.ipynb`); settings per generator: {"gemini": {"temperature": 0.9, "max_tokens": 1024}, "gemma": {"temperature": 0.9, "max_tokens": 1024}}.
- **Files and card:** `python component4_dataset.py finish --dir <run folder>`, which writes `manifest.json` (file hashes
  and the reference check) into the run folder.
- **Rescore:** `python component4_dataset.py rescore --arm rules|off_the_shelf|fine_tuned`, which makes no child-model calls
  (the off-the-shelf arm needs its ONNX model, `python -m src.off_the_shelf_assessor --download`, and the local
  model server for its Gemma judge).
- **Tests:** `pytest component3_socratic_educator/tests/test_component4_dataset.py`.
