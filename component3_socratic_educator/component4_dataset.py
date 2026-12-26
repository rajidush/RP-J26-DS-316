"""
component4_dataset.py

Component 4's session dataset, regenerated for ages 8-15 (ticket pp2-validation/15; spec stories 64, 65). It
replaces the 6 Oct set (40 children aged 9-12, four scripted replies a session) with the PP2 simulated children of
ticket 06: a model plays each child and answers every line of the real controller, as a child of its age band
types. Each child keeps one age band, interest and generator over all its sessions, and most sessions follow its
primary archetype, so Component 4 can cluster children, not sessions.

    plan     before any child exists: 48 children (16 per band, 4 per primary archetype in each band), 8-12
             sessions each, about 1 in 5 children per band to Gemma; every session's archetype, trigger and time
    (run)    simulate the planned sessions with `simulate_children.py run --plan <dir>/plan.json ...`
             (notebooks/simulate_children_colab.ipynb; resumable, a quota stops it cleanly)
    finish   check every planned session is there, then write Component 4's files and the dataset card into --out
    rescore  apply another assessor arm to the saved dialogues: only emotional_state and self_regulation_shown change

Run from component3_socratic_educator/:

    python component4_dataset.py plan [--seed N] [--tag x] [--out <dir>]
    python simulate_children.py run --plan <dir>/plan.json --generator gemini|gemma --model <id> --backend ...
    python component4_dataset.py finish --dir <dir> [--out out]
    python component4_dataset.py rescore --arm rules|off_the_shelf|fine_tuned [--out out]
"""
import argparse
import csv
import io
import json
import random
import sys
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from generate_educator_dataset import ARCH_WEIGHTS, ARCHETYPES, RISK_BANDS, RISK_WEIGHTS, SCHEMA_FILE, pick
from simulate_children import EDUCATOR_SETUP, INTERESTS, _refuse, _sha256, _spread_gemma, _write, check_sessions
from src import config
from src.schemas import RiskCategory, _validate_against_schema

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(REPO) not in sys.path:     # Component 4's loader, for the reference clustering check
    sys.path.insert(0, str(REPO))
DEFAULT_OUT = HERE / "out"
# The five files Component 4 receives, as in the 6 Oct set, plus the scoring note and the card.
SESSIONS_JSONL, SESSIONS_CSV = "educator_sessions.jsonl", "educator_sessions.csv"
SEEDS_CSV, COMPARISON_CSV, REPLIES_JSONL = "scenario_seeds.csv", "seed_vs_output.csv", "child_replies.jsonl"
META_JSON, CARD = "dataset.json", "DATASET_CARD.md"
SEED_FIELDS = ("session_id", "child_id", "age_band", "primary_archetype", "archetype", "interest", "generator",
               "risk_category", "risk_level", "confidence_score", "timestamp")
PLAN_SEED = 20261225                     # the date the plan rule was agreed
CHILDREN_PER_ARCHETYPE_PER_BAND = 4      # 16 children per band, 48 in all (owner, 25 Dec 2026)
SESSIONS_PER_CHILD = (8, 12)             # owner, 25 Dec 2026
PRIMARY_SHARE = 0.7                      # as the 6 Oct set: otherwise an archetype drawn by ARCH_WEIGHTS
WEEKS = 10                               # as the 6 Oct set
START = datetime(2026, 10, 5, tzinfo=timezone.utc)   # 10 weeks that end before the plan was drawn (25 Dec 2026)
# A rescore rewrites only these; escalation_flag keeps the dialogue's value (spec story 65; owner, 25 Dec 2026).
RESCORED_FIELDS = ("emotional_state", "self_regulation_shown")


# ---------------------------------------------------------------- plan
def plan_sessions(rng, per_archetype=CHILDREN_PER_ARCHETYPE_PER_BAND):
    """The children (their band, primary archetype, interest and generator) and every session of each.
    `per_archetype`: children per primary archetype in each band (fewer for a trial)."""
    profiles, number = [], 0
    for band in config.AGE_BANDS:
        primaries = [a for a in ARCHETYPES for _ in range(per_archetype)]
        rng.shuffle(primaries)
        group = []
        for primary in primaries:
            number += 1
            group.append({"child_id": f"C2-{number:03d}", "age_band": band, "primary_archetype": primary,
                          "interest": rng.choice(INTERESTS)})
        _spread_gemma(group, rng, key="primary_archetype")
        profiles += group

    sessions = []
    for p in profiles:
        for _ in range(rng.randint(*SESSIONS_PER_CHILD)):
            level = pick(rng, RISK_WEIGHTS)
            low, high = RISK_BANDS[level]
            when = START + timedelta(days=rng.randrange(WEEKS * 7), hours=rng.randint(15, 21),
                                     minutes=rng.randint(0, 59))
            sessions.append({
                "session_id": f"S2-{len(sessions) + 1:06d}", "child_id": p["child_id"], "age_band": p["age_band"],
                "archetype": p["primary_archetype"] if rng.random() < PRIMARY_SHARE else pick(rng, ARCH_WEIGHTS),
                "interest": p["interest"], "generator": p["generator"],
                "risk_category": rng.choice([c.value for c in RiskCategory]), "risk_level": level,
                "confidence_score": round(rng.uniform(low, high), 2),
                "timestamp": when.strftime("%Y-%m-%dT%H:%M:%SZ")})
    return profiles, sessions


def cmd_plan(args):
    name = f"component4_dataset_{date.today().isoformat()}" + (f"_{args.tag}" if args.tag else "")
    out = Path(args.out or HERE / "evidence" / "system" / name)
    if (out / "plan.json").exists():
        _refuse(f"{out} already holds a plan", ["pass --tag or a new --out; a recorded plan is never redrawn"], "plan")
    profiles, sessions = plan_sessions(random.Random(args.seed), args.per_archetype)
    plan = {
        "dataset": "component4-sessions-pp2",
        "planned": date.today().isoformat(),
        "seed": args.seed,
        "rule": (f"{args.per_archetype} children per primary archetype in each age band; "
                 f"{SESSIONS_PER_CHILD[0]}-{SESSIONS_PER_CHILD[1]} sessions per child; a session follows the "
                 f"child's primary archetype with probability {PRIMARY_SHARE}, else one drawn by weight; about 1 "
                 "in 5 children per band to Gemma, taken in turn from each archetype; drawn before any reply exists"),
        "child_profiles": profiles,
        # "children" is the list `simulate_children.py run` simulates: one entry per session.
        "children": sessions,
    }
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "plan.json", json.dumps(plan, ensure_ascii=False, indent=2) + "\n")
    print(f"wrote {out / 'plan.json'}: {len(profiles)} children, {len(sessions)} sessions, seed {args.seed}; "
          f"keep the run in evidence/system/{name}/")
    for generator, n in sorted(Counter(s["generator"] for s in sessions).items()):
        print(f"  {generator}: {n} sessions")


# ---------------------------------------------------------------- finish
def _csv_text(rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def _jsonl_text(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def comparison_rows(planned, records):
    """seed_vs_output.csv: each session's generated profile beside its output. Evaluation only, never a feature."""
    return [{"session_id": s["session_id"], "child_id": s["child_id"], "age_band": s["age_band"],
             "generator": s["generator"], "primary_archetype": s["primary_archetype"], "archetype": s["archetype"],
             "intended_state": ARCHETYPES[s["archetype"]][1], "output_state": records[s["session_id"]]["emotional_state"],
             "intended_risk": s["risk_level"], "output_risk": records[s["session_id"]]["risk_level"]}
            for s in planned]


def reference_check(sessions_csv_text, primary_of):
    """The card's reference clustering check, with Component 4's own loader and features: KMeans
    (random_state=42, n_init=10) on the standardised per-child features, for k = 2..5, scored by silhouette and by
    the Adjusted Rand Index against each child's planned primary archetype."""
    import pandas as pd
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    from sklearn.preprocessing import StandardScaler

    from component4_profiling_xai.src.emotional_pattern import build_features, clean_sessions

    features = build_features(clean_sessions(pd.read_csv(io.StringIO(sessions_csv_text))))
    X = StandardScaler().fit_transform(features)
    truth = [primary_of[child] for child in features.index]
    results = []
    for k in range(2, 6):
        if k >= len(features):
            break
        labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X)
        results.append({"k": k, "silhouette": round(float(silhouette_score(X, labels)), 3),
                        "ari": round(float(adjusted_rand_score(truth, labels)), 3)})
    return results


def _write_files(out, files):
    """Write the files only once all of them, the card included, are made: a failed check leaves out/ as it was."""
    out.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        _write(out / name, text)


def cmd_finish(args):
    folder, out = Path(args.dir), Path(args.out)
    plan = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
    if (folder / "manifest.json").exists():
        _refuse(f"{folder} is already finished", ["a finished run is never rewritten"], "finish")
    if (out / META_JSON).exists():
        held = json.loads((out / META_JSON).read_text(encoding="utf-8"))["plan"]
        _refuse(f"{out} already holds a Component 4 dataset (plan seed {held['seed']}, planned {held.get('planned')})",
                ["pass another --out", f"or delete {out / META_JSON} to replace it on purpose"], "finish")
    sessions, problems = check_sessions(folder, plan)
    if problems:
        _refuse(f"{len(problems)} problems in the simulated sessions", problems[:20], "finish")

    primary_of = {p["child_id"]: p["primary_archetype"] for p in plan["child_profiles"]}
    ordered = [{**s, "primary_archetype": primary_of[s["child_id"]]} for s in plan["children"]]
    by_id = {s["session_id"]: s for s in sessions}
    records = {s["session_id"]: by_id[s["session_id"]]["record"] for s in ordered}
    export = [{"child_id": s["child_id"], **records[s["session_id"]]} for s in ordered]
    files = {
        SESSIONS_JSONL: _jsonl_text(export),
        SESSIONS_CSV: _csv_text(export),
        SEEDS_CSV: _csv_text([{k: s[k] for k in SEED_FIELDS} for s in ordered]),
        COMPARISON_CSV: _csv_text(comparison_rows(ordered, records)),
        REPLIES_JSONL: _jsonl_text([
            {k: by_id[s["session_id"]][k] for k in ("session_id", "child_id", "age_band", "archetype", "generator",
                                                    "model_id")}
            | {"replies": [t["child_response"] for t in by_id[s["session_id"]]["turns"] if t["child_response"]],
               "turns": by_id[s["session_id"]]["turns"]} for s in ordered]),
    }
    runs = {g: json.loads((folder / f"run_{g}.json").read_text(encoding="utf-8"))
            for g in ("gemini", "gemma") if (folder / f"run_{g}.json").exists()}
    # What the card needs beyond the data files, so a rescore can write it again from out/ alone.
    meta = {"assessor_arm": "rules", "scored": "live, by the controller during the simulated sessions",
            "distressed_without_escalation": _distressed_without_escalation(export), "educator": EDUCATOR_SETUP,
            "plan": {k: plan.get(k) for k in ("dataset", "planned", "seed", "rule", "child_profiles")},
            "runs": {g: {"models": _models(r), "settings": r.get("settings", {})} for g, r in runs.items()},
            "rescores": []}
    files[META_JSON] = json.dumps(meta, ensure_ascii=False, indent=2) + "\n"
    files[CARD], clustering = card_and_check(files)
    _write_files(out, files)
    manifest = {"dataset": plan["dataset"], "plan_seed": plan["seed"], "sessions": len(export),
                "children": len(primary_of), "out": {name: _sha256(out / name) for name in files},
                "plan_sha256": _sha256(folder / "plan.json"), "sessions_sha256": _sha256(folder / "sessions.jsonl"),
                "reference_check": clustering}
    _write(folder / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"wrote {len(export)} sessions of {len(primary_of)} children to {out}/ and {folder / 'manifest.json'}")


# ---------------------------------------------------------------- the assessor arms
def _rules_arm():
    from src.assessor import RulesAssessor
    return RulesAssessor()


def _off_the_shelf_arm():
    from src.off_the_shelf_assessor import OffTheShelfAssessor
    return OffTheShelfAssessor()


def _fine_tuned_arm():
    from src.finetuned_assessor import FineTunedAssessor
    return FineTunedAssessor()


# Each arm by name: how the card names it, and how to build it (only when chosen: the off-the-shelf arm loads models).
ARMS = {"rules": ("the rules arm (`src/assessor.py`, `RulesAssessor`: the codebook phrase rules)", _rules_arm),
        "off_the_shelf": ("the off-the-shelf arm (`src/off_the_shelf_assessor.py`: the GoEmotions ONNX model and a "
                          "zero-shot Gemma judge on the local model server)", _off_the_shelf_arm),
        "fine_tuned": ("the fine-tuned arm (`src/finetuned_assessor.py`: DistilRoBERTa-base with three heads, trained "
                       "on GoEmotions and the owner's train/dev labels, ONNX in `models/finetuned_arm/`)",
                       _fine_tuned_arm)}


# ---------------------------------------------------------------- the dataset card


def _counts(values, sep=" "):
    """'distressed 244, calm 214, ...', most frequent first ('4: 86, 2: 40' with sep=': ' for numbers)."""
    return ", ".join(f"{value}{sep}{n}" for value, n in Counter(values).most_common())


def _models(run):
    """Every model a generator's runs used, the earlier runs included."""
    found = set()
    for r in [run, *run.get("earlier_runs", [])]:
        served = r.get("served_models")
        found |= set(served) if isinstance(served, list) else {r["model"]}
    return ", ".join(sorted(found))


def _distressed_without_escalation(export):
    """Records whose emotional state escalates by itself (ADR 0005) but whose flag is off: only a rescore makes
    these, because it keeps the flag the dialogue set (spec story 65)."""
    return sum(r["emotional_state"] in config.ESCALATION_EMOTIONAL_STATES and not r["escalation_flag"]
               for r in export)


def _parse_csv(text):
    return list(csv.DictReader(io.StringIO(text, newline="")))


def _parse_jsonl(text):
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def card_and_check(files):
    """The card and the reference check, made from the files' text (name -> text) before any is written."""
    meta = json.loads(files[META_JSON])
    primary_of = {p["child_id"]: p["primary_archetype"] for p in meta["plan"]["child_profiles"]}
    clustering = reference_check(files[SESSIONS_CSV], primary_of)
    return render_card(meta, _parse_csv(files[SEEDS_CSV]), _parse_jsonl(files[SESSIONS_JSONL]), clustering), clustering


def render_card(meta, ordered, export, clustering):
    """The dataset card, written from the data it describes, so its numbers are the dataset's."""
    plan, runs = meta["plan"], meta["runs"]
    n, children = len(export), {s["child_id"] for s in ordered}
    days = sorted(s["timestamp"][:10] for s in ordered)
    band_rows = "\n".join(
        f"| {band} | {len({s['child_id'] for s in ordered if s['age_band'] == band})} | "
        f"{sum(s['age_band'] == band for s in ordered)} |" for band in config.AGE_BANDS)
    generator_rows = "\n".join(
        f"| {g} | {len({s['child_id'] for s in ordered if s['generator'] == g})} | "
        f"{sum(s['generator'] == g for s in ordered)} | {runs[g]['models'] if g in runs else 'not recorded'} |"
        for g in sorted({s["generator"] for s in ordered}))
    per_child = Counter(s["child_id"] for s in ordered)
    shares = [sum(s["archetype"] == s["primary_archetype"] for s in ordered if s["child_id"] == c) / per_child[c]
              for c in children]
    profiles = Counter(p["primary_archetype"] for p in plan["child_profiles"])
    best = max(clustering, key=lambda r: r["silhouette"]) if clustering else None
    check_rows = "\n".join(f"| {r['k']} | {r['silhouette']:.3f} | {r['ari']:.3f} |" for r in clustering)
    settings = {g: r["settings"] for g, r in runs.items()}
    arm = ARMS.get(meta["assessor_arm"], (f"the {meta['assessor_arm']} arm",))[0]
    n_disagree = meta["distressed_without_escalation"]
    disagree = (f" {n_disagree} records are `distressed` without escalation: the rescore keeps the flag the dialogue "
                "set (limitation 7)." if n_disagree else "")
    rescores = meta.get("rescores", [])
    rescored = (f" Rescored {len(rescores)} time(s) since, last with the {rescores[-1]['arm']} arm on "
                f"{rescores[-1]['date']} ({rescores[-1]['field_changes']} field changes); `dataset.json` lists every "
                "rescore, and the run folder's `manifest.json` hashes the files as `finish` wrote them."
                if rescores else "")
    return f"""# Dataset card: Component 3 → Component 4 simulated session records (ages 8–15)

**From:** Component 3, Socratic Educator (IT23155466)
**For:** Component 4, Behavioral Profiling / XAI (IT23135116), for emotion-clustering and anomaly development
**Version:** written by `component4_dataset.py finish` (ticket pp2-validation/15; spec stories 64, 65). It replaces
the 6 Oct 2026 set (40 children aged 9–12), which stays in git history.{rescored}
**Scored by:** {arm}, {meta['scored']}.{disagree}

## In one paragraph

This dataset has {n} dialogue sessions from {len(children)} **simulated** children aged 8–15, {min(per_child.values())}–{max(per_child.values())} sessions per
child, from {days[0]} to {days[-1]}. A model played each child and answered every line of the **real Component 3
controller** as a child of its age band types (the PP2 simulated children, ticket 06). The controller produced the record it
would send to Component 4 in production. Every record validates against
`docs/interface-contracts/comp3_to_comp4.schema.json`, the contract `generate_report()` consumes, and Component 4's
`emotional_pattern.clean_sessions` accepts the file. The data is synthetic: use it to build and validate the pipeline,
not to draw conclusions about real children.

## Coverage

| Age band | Children | Sessions |
|---|---|---|
{band_rows}

| Generator | Children | Sessions | Models |
|---|---|---|---|
{generator_rows}

A child keeps one age band, interest and generator over all its sessions. Each band has the same number of children
of each primary profile ({', '.join(f'{a} {profiles[a]}' for a in ARCHETYPES)}). A session follows its child's primary profile
with probability {PRIMARY_SHARE}; in this set {min(shares):.0%}–{max(shares):.0%} of a child's sessions do (mean {sum(shares) / len(shares):.0%}).

## Files

| File | Rows | Use it for |
|---|---|---|
| `educator_sessions.jsonl` | {n} | **Main input.** One contract record per session, plus `child_id`. Prefer this file: it has real JSON booleans. |
| `educator_sessions.csv` | {n} | The same data as CSV (booleans are written `True`/`False`). Do not re-save it from Excel, which rewrites values. |
| `seed_vs_output.csv` | {n} | **Evaluation only:** each session's age band, generator, the child's primary profile and the session's profile. |
| `scenario_seeds.csv` | {n} | Generation parameters per session (age band, profile, interest, generator, risk category, detector confidence, simulated time). |
| `child_replies.jsonl` | {n} | The simulated dialogues (educator lines and child replies). Component 3 does **not** send these to Component 4 in production (privacy), so do not build features on them. The rescore command reads them. |
| `dataset.json` | 1 | Which assessor arm scored `emotional_state` and `self_regulation_shown`, the plan's rule and child profiles, and the child models; the card is written from it and the files above. |

The IDs are new (`C2-…` children, `S2-…` sessions), so this set can be imported beside the 6 Oct set
(`scripts/import_comp3_sessions.py`) without clashing.

## Columns in `educator_sessions.jsonl`

| Column | Values (counts) | Meaning | Child-level signal? |
|---|---|---|---|
| `child_id` | {len(children)} children | Added by the data harness for grouping. **Not in the production contract.** | (grouping key) |
| `session_id` | S2-000001… | Unique per session | — |
| `timestamp` | ISO 8601, UTC | Simulated time: a random day in {WEEKS} weeks, 15:00–21:59 | **No**, random |
| `emotional_state` | {_counts(r['emotional_state'] for r in export)} | The child's state, derived by the assessor from three labels per reply (expressed emotion, distress severity, stance) | **Yes, the main signal** |
| `self_regulation_shown` | {_counts(r['self_regulation_shown'] for r in export)} | The child **constructed** their own safer plan; a plan picked from the educator's options or echoed back does not count | **Yes** |
| `dialogue_turns` | {_counts((r['dialogue_turns'] for r in export), sep=': ')} | Child replies collected (a refusal ends early; "I don't know" gets an easier question) | **Yes** |
| `risk_level` | {_counts(r['risk_level'] for r in export)} | Bucket of the *upstream detector's* confidence (≥0.85 high, ≥0.50 moderate) | **No**, random per session |
| `escalation_flag` | {_counts(r['escalation_flag'] for r in export)} | Parent review: high risk, a distressed child, or (ADR 0008) a child who disengaged at moderate or high risk | Partly, through distress and disengagement |
| `dialogue_summary` | e.g. "{export[0]['dialogue_summary']}" | Redacted, parent-safe summary; says why a session escalated | **No** |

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
{check_rows}

{f"Silhouette is highest at k={best['k']}." if best else "Too few children for the check."} The profiles are cleaner than real children would be (see the limitations).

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
3. **Generators differ.** {', '.join(f'{g} plays {len({s["child_id"] for s in ordered if s["generator"] == g})} children' for g in sorted({s["generator"] for s in ordered}))}. Ticket 06 found Gemma's children
   use emojis and sometimes drift from their profile; compare clusters per generator before trusting a pattern.
4. **No session history.** Each session ran on its own: the child model does not remember earlier sessions, and the
   repeat opening line (ticket 29) never appears. The trigger gate (ticket 28) is not applied, so every planned session
   ran as a conversation.
5. **Template educator.** INQUIRE used the template arm and INTERCEPT its template line ({EDUCATOR_SETUP}).
6. **Small sample:** {len(children)} children. Treat silhouette values with care.
7. **Will be rescored.** When ticket 19 picks the winning classifier arm, run
   `python component4_dataset.py rescore --arm <arm>`. Only `emotional_state` and `self_regulation_shown` change, and
   the columns and format stay the same. `escalation_flag` keeps the value the dialogue gave it, so a rescored record
   can show `distressed` without escalation; the command reports how many do.

## Provenance / reproduce

- **Plan:** `python component4_dataset.py plan` (seed {plan['seed']}); {plan['rule']}.
- **Child replies:** `python simulate_children.py run --plan <run folder>/plan.json --generator gemini|gemma ...`
  (notebook `notebooks/simulate_children_colab.ipynb`); settings per generator: {json.dumps(settings)}.
- **Files and card:** `python component4_dataset.py finish --dir <run folder>`, which writes `manifest.json` (file hashes
  and the reference check) into the run folder.
- **Rescore:** `python component4_dataset.py rescore --arm rules|off_the_shelf|fine_tuned`, which makes no child-model calls
  (the off-the-shelf arm needs its ONNX model, `python -m src.off_the_shelf_assessor --download`, and the local
  model server for its Gemma judge).
- **Tests:** `pytest component3_socratic_educator/tests/test_component4_dataset.py`.
"""


# ---------------------------------------------------------------- rescore
def _dialogue_turns(saved):
    """The turns the assessor saw at EVALUATE: INTERCEPT's and INQUIRE's, rebuilt from child_replies.jsonl."""
    from src.fsm_controller import DialogueState, Turn
    return [Turn(**{**t, "state": DialogueState[t["state"]]})
            for t in saved if t["state"] in ("INTERCEPT", "INQUIRE")]


def cmd_rescore(args, arms=None):
    """Score the saved dialogues with another assessor arm (spec story 65). Only RESCORED_FIELDS are rewritten;
    every other field, the order and the format stay as they are."""
    out = Path(args.out)
    builders = {name: build for name, (_, build) in ARMS.items()} | (arms or {})
    if args.arm not in builders:
        _refuse(f"no assessor arm {args.arm!r}", [f"choose one of {', '.join(sorted(builders))}"], "rescore")
    assessor = builders[args.arm]()
    held = {name: (out / name).read_text(encoding="utf-8") for name in (SESSIONS_JSONL, SEEDS_CSV, COMPARISON_CSV,
                                                                         REPLIES_JSONL, META_JSON)}
    dialogues = {r["session_id"]: r["turns"] for r in _parse_jsonl(held[REPLIES_JSONL])}
    before = _parse_jsonl(held[SESSIONS_JSONL])
    after = []
    for record in before:
        assessment = assessor.assess(_dialogue_turns(dialogues[record["session_id"]]))
        scored = {"emotional_state": assessment.emotional_state.value,
                  "self_regulation_shown": bool(assessment.constructed_plan)}
        new = {**record, **{k: scored[k] for k in RESCORED_FIELDS}}
        _validate_against_schema({k: v for k, v in new.items() if k != "child_id"}, SCHEMA_FILE)
        after.append(new)
    changes = Counter(k for b, a in zip(before, after) for k in b if b[k] != a[k])
    state_of = {r["session_id"]: r["emotional_state"] for r in after}
    comparison = [{**row, "output_state": state_of[row["session_id"]]} for row in _parse_csv(held[COMPARISON_CSV])]
    today = date.today().isoformat()
    meta = json.loads(held[META_JSON])
    meta.update(assessor_arm=args.arm, scored=f"by `component4_dataset.py rescore` on {today}, from the saved dialogues",
                distressed_without_escalation=_distressed_without_escalation(after))
    meta["rescores"] = [*meta.get("rescores", []), {"arm": args.arm, "date": today,
                                                    "field_changes": sum(changes.values())}]
    files = {SESSIONS_JSONL: _jsonl_text(after), SESSIONS_CSV: _csv_text(after), COMPARISON_CSV: _csv_text(comparison),
             META_JSON: json.dumps(meta, ensure_ascii=False, indent=2) + "\n"}
    files[CARD], clustering = card_and_check({**held, **files})
    _write_files(out, files)
    print(f"rescored {len(after)} sessions with the {args.arm} arm (no child-model calls)")
    print(f"field changes: {sum(changes.values())}" + "".join(f"; {k} {n}" for k, n in sorted(changes.items())))
    print(f"distressed without escalation: {meta['distressed_without_escalation']}")
    print("reference check: " + ", ".join(f"k={r['k']} silhouette {r['silhouette']} ARI {r['ari']}"
                                          for r in clustering))


# ---------------------------------------------------------------- CLI
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1].strip())
    sub = ap.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="draw the children and their sessions, before any reply exists")
    plan.add_argument("--seed", type=int, default=PLAN_SEED)
    plan.add_argument("--tag", help="added to the default folder name, for a second plan on the same day")
    plan.add_argument("--out", help="default: evidence/system/component4_dataset_<date>[_<tag>]")
    plan.add_argument("--per-archetype", type=int, default=CHILDREN_PER_ARCHETYPE_PER_BAND,
                      help=f"children per primary archetype in each band (default {CHILDREN_PER_ARCHETYPE_PER_BAND}; fewer for a trial)")
    finish = sub.add_parser("finish", help="check the simulated sessions and write Component 4's files and card")
    finish.add_argument("--dir", required=True, help="the folder holding plan.json and sessions.jsonl")
    finish.add_argument("--out", default=str(DEFAULT_OUT), help="where Component 4's files go (default out/)")
    rescore = sub.add_parser("rescore", help="score the saved dialogues with another assessor arm")
    rescore.add_argument("--arm", required=True, help="rules, off_the_shelf or fine_tuned (ticket 19 picks the winner)")
    rescore.add_argument("--out", default=str(DEFAULT_OUT), help="the dataset folder (default out/)")
    return ap


def main(argv=None, arms=None):
    """`arms`: extra assessor arms by name, for tests."""
    args = build_parser().parse_args(argv)
    if args.command == "rescore":
        cmd_rescore(args, arms)
    else:
        {"plan": cmd_plan, "finish": cmd_finish}[args.command](args)


if __name__ == "__main__":
    main(sys.argv[1:])
