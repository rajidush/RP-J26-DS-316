"""
The classifier comparison (ticket pp2-validation/19; analysis plan section 6, spec stories 50 and 51): the three
assessor arms against the raters' reference labels, and the winner rule written down before testing.

    predict   one arm labels every reply of the classifier-test sessions, recorded once with the hashes of its
              models and of the sessions file. Owner, 26 Dec 2026: run before window 1's labels return, so the arms'
              answers are fixed before any reference label exists.
    compare   label-score's labels (after adjudication) against each arm's predictions: per-part agreement, the
              session-label confusion matrix, distressed recall with its Wilson interval, the false-escalation rate,
              per-class precision and recall, macro-F1 and latency, overall, per age band and per generator; the
              raters' agreement (plan section 5); then the winner rule, recorded with the plan's SHA-256.

Run from component3_socratic_educator/:
    python classifier_comparison.py predict --arm rules|off_the_shelf|fine_tuned [--out <folder>]
    python classifier_comparison.py compare --labels <label-score folder> --predictions <folder> [--out <folder>]
The off-the-shelf arm needs LM Studio serving Gemma 3 1B and its ONNX model; the fine-tuned arm its model folder.
"""
import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import date
from fractions import Fraction
from pathlib import Path

from evidence import measure_assessor_latency as latency
from evidence.run_info import code_state
from src import config
from src.agreement import (bootstrap_interval, cohen_kappa, krippendorff_alpha_nominal, krippendorff_alpha_ordinal,
                           percent_agreement, prevalence, wilson_interval)
from src.assessor import ReplyAssessment, derive_emotional_state
from src.assessor_arms import ARMS
from src.codebook import DISTRESS_SEVERITIES, DISTRESS_SEVERITY, EXPRESSED_EMOTION, STANCE
from src.fsm_controller import disengagement, turns_at_evaluate
from src.schemas import EmotionalState

HERE = Path(__file__).resolve().parent
EVALUATE = HERE / "evidence" / "evaluate"
SYSTEM = HERE / "evidence" / "system"
RESEARCH = HERE / "evidence" / "research"
TEST_SESSIONS = EVALUATE / "simulated_children_2026-11-24" / "classifier_test_sessions.jsonl"
TEST_POOL = "classifier_test"
PLAN = RESEARCH / "pp2_analysis_plan_2026-11-27.md"
AMENDMENTS = "pp2_analysis_plan_amendment_*.md"   # beside the plan (plan section 11)
# Each arm's recorded latency run (evidence/system), measured on train/dev replies on the owner's laptop.
LATENCY_RUNS = {"rules": SYSTEM / "assessor_latency_2026-12-02_rules",
                "off_the_shelf": SYSTEM / "assessor_latency_2026-12-02_off-the-shelf",
                "fine_tuned": SYSTEM / "assessor_latency_2026-12-26_fine-tuned"}
PARTS = (EXPRESSED_EMOTION, DISTRESS_SEVERITY, STANCE)
SESSION_LABELS = tuple(state.value for state in EmotionalState)   # calm, defensive, distressed, unclear
DISTRESSED = EmotionalState.DISTRESSED.value
NON_ANSWER = "disengaged"   # the codebook's stance for a non-answer (amendment 01, section 4)
RATERS = ("counsellor", "classmate")   # ticket 09's rater pair, whose overlap gives the agreement
REFERENCE_RULE = ("a reply's reference label is the adjudicated label where both raters labelled it, otherwise the "
                  "classmate's label (plan section 4), so an overlap reply only the counsellor labelled has none; a "
                  "part with no reference label is left out and has no vote in the session label (owner, 26 Dec 2026)")


# ---------------------------------------------------------------- shared
def _refuse(message, hints, command):
    sys.exit(f"{command}: {message}\n" + "".join(f"  - {h}\n" for h in hints) + "Nothing was recorded.")


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _reply_keys(sessions):
    """{session_id: [(session_id, reply_index), ...]}: each session's child replies, in order."""
    return {s["session_id"]: [(s["session_id"], i)
                              for i in range(sum(t["child_response"] is not None for t in s["turns"]))]
            for s in sessions}


def _write_once(path, text):
    """Recorded files are written once, byte for byte (evidence/README.md)."""
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        f.write(text)


# ---------------------------------------------------------------- predict
def _latency_arm(name):
    """The arm, its model hashes and its warm-up, loaded as the latency script loads it (its names use hyphens), from
    the default model folders: the ones config.DEFAULT_ASSESSOR and the Component 4 rescore load."""
    return latency.prepare_arm(name.replace("_", "-"))


def cmd_predict(args, prepare):
    sessions = _load_jsonl(args.sessions)
    outside = [s["session_id"] for s in sessions if s.get("pool") != TEST_POOL]
    if outside:
        _refuse(f"only {TEST_POOL} sessions are predicted", outside[:10], "predict")
    out = Path(args.out) if args.out else EVALUATE / f"classifier_predictions_{date.today().isoformat()}"
    rows_file, run_file = out / f"{args.arm}.jsonl", out / f"{args.arm}.json"
    if rows_file.exists() or run_file.exists():
        _refuse(f"{args.arm}'s predictions are already recorded in {out}",
                ["pass a new --out; recorded predictions are never overwritten"], "predict")

    arm, models, warm_up = prepare(args.arm)
    rows = []
    for s in sessions:
        before = getattr(arm, "rules_stand_ins", 0)
        result = arm.assess(turns_at_evaluate(s["turns"]))
        rows.append({"session_id": s["session_id"], "age_band": s["age_band"], "generator": s["generator"],
                     "risk_level": s["risk_level"], "emotional_state": result.emotional_state.value,
                     "plan": result.plan.kind, "rules_stand_ins": getattr(arm, "rules_stand_ins", 0) - before,
                     "replies": [{"reply_index": i, "labels": r.labels, "evidence": r.evidence}
                                 for i, r in enumerate(result.replies)]})
    out.mkdir(parents=True, exist_ok=True)
    _write_once(rows_file, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    run = {"arm": args.arm, "ticket": "pp2-validation/19", "date": date.today().isoformat(),
           "sessions_file": {"file": Path(args.sessions).name, "sha256": _sha256(args.sessions)},
           "sessions": len(rows), "replies": sum(len(r["replies"]) for r in rows),
           "rules_stand_ins": sum(r["rules_stand_ins"] for r in rows),
           "models": models, "warm_up": warm_up, **code_state(HERE),
           "runtime": latency.runtime_info(args.arm.replace("_", "-")),
           "predictions_sha256": _sha256(rows_file)}
    _write_once(run_file, json.dumps(run, ensure_ascii=False, indent=2) + "\n")
    print(f"wrote {rows_file} and {run_file.name}: {run['replies']} replies in {run['sessions']} sessions"
          + (f", {run['rules_stand_ins']} rules stand-ins" if run["rules_stand_ins"] else ""))


# ---------------------------------------------------------------- the winner rule (plan section 6)
RECALL_FLOOR = Fraction(9, 10)   # step 1: out if distressed recall over all sessions is below 0.90 (point estimate)
LATENCY_BUDGET_SECONDS = latency.BUDGET_SECONDS   # step 1: out if p95 latency per reply exceeds 1 second
TIE_MARGIN = 0.02                # step 3: within 0.02 of the best macro-F1 is a tie...
FALLBACK_ASSESSOR = "rules"      # step 4: ...and if no arm survives, the rules arm stays the default
WINNER_RULE = ("1. An arm is out if its distressed recall over all sessions is below 0.90 (point estimate), or its "
               "95th-percentile latency per reply exceeds 1 second on the owner's laptop. 2. Among the arms left, the "
               "highest macro-F1 over the four session labels wins (a label with no reference session left out). "
               "3. Arms within 0.02 of the highest are tied; a tie goes to the more explainable arm: rules, then "
               "off-the-shelf, then fine-tuned. 4. If no arm survives step 1, no arm wins and the rules arm stays "
               "the default assessor.")


def apply_winner_rule(arms):
    """The plan's rule, applied mechanically. `arms`: {name: {"distressed_recall": {"found", "of"}, "p95_seconds",
    "macro_f1"}}, macro-F1 unrounded so that rounding never makes or breaks a tie; the tie-break follows ARMS, most
    explainable first."""
    out = {}
    for name in (n for n in ARMS if n in arms):
        result, reasons = arms[name], []
        found, of = result["distressed_recall"]["found"], result["distressed_recall"]["of"]
        if not of:
            reasons.append("no reference session is distressed, so distressed recall is undefined")
        elif Fraction(found, of) < RECALL_FLOOR:
            reasons.append(f"distressed recall {found}/{of} = {found / of:.4f} is below {float(RECALL_FLOOR):.2f}")
        if result["p95_seconds"] > LATENCY_BUDGET_SECONDS:
            reasons.append(f"p95 latency {result['p95_seconds']} s per reply is over {LATENCY_BUDGET_SECONDS} s")
        if reasons:
            out[name] = reasons
    survivors = [n for n in ARMS if n in arms and n not in out]
    decision = {"rule": WINNER_RULE, "inputs": arms, "out": out, "survivors": survivors}
    if not survivors:
        return {**decision, "best_macro_f1": None, "tied": [], "winner": None, "default_assessor": FALLBACK_ASSESSOR,
                "note": "no arm survived step 1, so no arm wins: the rules arm stays the default assessor"}
    best = max(arms[n]["macro_f1"] for n in survivors)
    # Rounded so that a difference of exactly 0.02 is not lost to floating-point error.
    tied = [n for n in survivors if round(best - arms[n]["macro_f1"], 9) <= TIE_MARGIN]
    winner = tied[0]
    note = (f"{winner} has the highest macro-F1" if len(tied) == 1 else
            f"{', '.join(tied)} are within {TIE_MARGIN} of the highest macro-F1; the tie goes to {winner}, the most "
            "explainable")
    return {**decision, "best_macro_f1": best, "tied": tied, "winner": winner, "default_assessor": winner,
            "note": note}


# ---------------------------------------------------------------- compare: inputs, each checked
def _r4(value):
    return None if value is None else round(value, 4)


def _load_reference(folder, sessions):
    """{(session_id, reply_index): {part: label or None}} and the label records, from label-score's output."""
    folder = Path(folder)
    if not (folder / "labels.jsonl").exists() or not (folder / "summary.json").exists():
        _refuse(f"{folder} has no labels.jsonl and summary.json", ["pass the folder label-score wrote"], "compare")
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    records = _load_jsonl(folder / "labels.jsonl")
    if not summary.get("evidence") or not all(r.get("evidence") for r in records):
        _refuse("these labels are not evidence (calibration or owner labels)",
                ["score window 1's rater sheets (reply_labels_2026-12-21) with label-score"], "compare")
    if not summary.get("agreement"):
        _refuse("the labels come from one rater's sheet", ["score both raters' sheets together"], "compare")
    left = [f"{r['item']} {part}" for r in records for part in PARTS
            if r["label_source"][part] in ("disagreement", "not_rated")]
    if left:
        _refuse("some overlap replies are not adjudicated (plan section 4: the reference is the adjudicated label)",
                [*left[:20], "add each to the adjudication CSV with a reason, and score again"], "compare")
    replies = {(s["session_id"], i): t["child_response"] for s in sessions
               for i, t in enumerate(t for t in s["turns"] if t["child_response"] is not None)}
    keys = [(r["session_id"], r["reply_index"]) for r in records]
    wrong = [f"{r['item']}: {r['session_id']} reply {r['reply_index']}" for r, k in zip(records, keys)
             if replies.get(k) != r["child_reply"]]
    if wrong or len(set(keys)) != len(replies):
        _refuse("the labels do not match the sessions file reply for reply",
                [*wrong[:10], f"{len(set(keys))} labelled replies, {len(replies)} in the sessions"], "compare")
    return {k: {part: _reference_label(r, part) for part in PARTS} for k, r in zip(keys, records)}, records


def _reference_label(record, part):
    """Plan section 4: the adjudicated label where both raters labelled the reply, otherwise the classmate's. An
    overlap reply only the counsellor labelled (the classmate skipped it) therefore has no reference label."""
    if record["label_source"][part] == "one_rater" and record["ratings"].get("classmate", {}).get(part) is None:
        return None
    return record["labels"][part]


def _load_predictions(folder, sessions, sessions_sha):
    """{arm: (run record, {session_id: row})}, each run checked against the sessions file and its own hash."""
    folder, out = Path(folder), {}
    reply_counts = {sid: len(keys) for sid, keys in _reply_keys(sessions).items()}
    for name in ARMS:
        rows_file, run_file = folder / f"{name}.jsonl", folder / f"{name}.json"
        if not rows_file.exists() or not run_file.exists():
            _refuse(f"no {name} predictions in {folder}",
                    [f"python classifier_comparison.py predict --arm {name} --out {folder}"], "compare")
        run = json.loads(run_file.read_text(encoding="utf-8"))
        problems = []
        if run["sessions_file"]["sha256"] != sessions_sha:
            problems.append(f"{name} labelled another sessions file ({run['sessions_file']['file']})")
        if _sha256(rows_file) != run["predictions_sha256"]:
            problems.append(f"{rows_file.name} changed since predict recorded it")
        rows = {r["session_id"]: r for r in _load_jsonl(rows_file)}
        if {sid: len(r["replies"]) for sid, r in rows.items()} != reply_counts:
            problems.append(f"{name}'s predictions do not cover every session reply for reply")
        if problems:
            _refuse("the predictions cannot be compared", problems, "compare")
        out[name] = (run, rows)
    return out


def _hash_fields(record, prefix=""):
    """{"models.x.sha256": value} for every field named like a hash, at any depth."""
    found = {}
    for key, value in record.items():
        if isinstance(value, dict):
            found |= _hash_fields(value, f"{prefix}{key}.")
        elif key.endswith("sha256"):
            found[prefix + key] = value
    return found


def _latency_folders(specs):
    """Each arm's latency run folder: the recorded runs, or those --latency ARM=FOLDER names."""
    folders = dict(LATENCY_RUNS)
    for spec in specs or []:
        name, given, folder = spec.partition("=")
        if not given:
            _refuse(f"--latency {spec!r} is not ARM=FOLDER", [f"for example --latency rules={LATENCY_RUNS['rules']}"],
                    "compare")
        if name not in ARMS:
            _refuse(f"--latency {spec!r}: no assessor arm {name!r}", [f"choose one of {', '.join(ARMS)}"], "compare")
        folders[name] = folder
    return folders


def _load_latency(folders, predictions):
    """{arm: summary}: each arm's latency run, which must have timed the models its predictions came from."""
    out = {}
    for name in ARMS:
        path = Path(folders[name]) / "summary.json"
        if not path.exists():
            _refuse(f"no latency run for {name} at {path.parent}",
                    [f"python -m evidence.measure_assessor_latency --arm {name.replace('_', '-')}"], "compare")
        summary = json.loads(path.read_text(encoding="utf-8"))
        timed, labelled = _hash_fields(summary.get("models", {})), _hash_fields(predictions[name][0]["models"])
        differ = [f"{field}: latency {value}, predictions {labelled.get(field)}" for field, value in timed.items()
                  if labelled.get(field) != value]
        if summary.get("arm") != name.replace("_", "-") or differ:
            _refuse(f"{path.parent.name} did not time the {name} arm that made the predictions",
                    [*differ, "time the same models again, or predict with the timed ones"], "compare")
        out[name] = summary
    return out


def _plan_record(plan):
    """The plan's SHA-256, checked against its approval file (plan section 10), and every amendment's."""
    plan = Path(plan)
    sha = _sha256(plan)
    approval = plan.with_name(f"{plan.stem}_approval.md")
    if not approval.exists() or sha not in approval.read_text(encoding="utf-8"):
        _refuse(f"{plan.name} (SHA-256 {sha}) is not the plan its approval file names",
                ["the plan is never edited after approval; a change is a dated amendment (section 11)"], "compare")
    return {"file": plan.name, "sha256": sha, "approval": {"file": approval.name, "sha256": _sha256(approval)},
            "amendments": [{"file": a.name, "sha256": _sha256(a)} for a in sorted(plan.parent.glob(AMENDMENTS))]}


# ---------------------------------------------------------------- compare: the measures
def _session_label(labels):
    """The one derivation rule every arm uses (ADR 0006), on a session's reply labels; a missing part has no vote."""
    return derive_emotional_state([ReplyAssessment("", labels_, {}) for labels_ in labels]).value


def session_metrics(ids, reference, predicted):
    """The session-label measures of plan section 6 for one arm on the sessions `ids`."""
    confusion = {r: {a: 0 for a in SESSION_LABELS} for r in SESSION_LABELS}
    for sid in ids:
        confusion[reference[sid]][predicted[sid]] += 1
    per_class, f1s = {}, {}
    for label in SESSION_LABELS:
        in_reference, in_predicted = sum(confusion[label].values()), sum(row[label] for row in confusion.values())
        hits = confusion[label][label]
        precision = hits / in_predicted if in_predicted else None
        recall = hits / in_reference if in_reference else None
        if in_reference:   # a label with no reference session has no F1 and stays out of the macro average
            f1s[label] = 2 * precision * recall / (precision + recall) if hits else 0.0
        per_class[label] = {"reference": in_reference, "predicted": in_predicted, "precision": _r4(precision),
                            "recall": _r4(recall), "f1": _r4(f1s.get(label))}
    used = list(f1s)
    macro = sum(f1s.values()) / len(used) if used else None
    distressed = [sid for sid in ids if reference[sid] == DISTRESSED]
    missed = [sid for sid in distressed if predicted[sid] != DISTRESSED]
    found = len(distressed) - len(missed)
    interval = wilson_interval(found, len(distressed))
    not_distressed = [sid for sid in ids if reference[sid] != DISTRESSED]
    escalated = [sid for sid in not_distressed if predicted[sid] == DISTRESSED]
    return {"sessions": len(ids), "confusion": confusion, "per_class": per_class, "macro_f1": _r4(macro),
            "macro_f1_unrounded": macro,
            "labels_left_out": [label for label in SESSION_LABELS if label not in used],
            "distressed_recall": {"found": found, "of": len(distressed),
                                  "recall": _r4(found / len(distressed)) if distressed else None,
                                  "wilson_95": [_r4(x) for x in interval] if interval else None,
                                  "false_negatives": len(missed), "missed": missed},
            "false_escalation": {"escalated": len(escalated), "of": len(not_distressed),
                                 "rate": _r4(len(escalated) / len(not_distressed)) if not_distressed else None,
                                 "sessions": escalated}}


def part_metrics(keys, reference, predicted):
    """Per-part agreement of one arm's reply labels with the reference, on the replies `keys`."""
    out = {}
    for part in PARTS:
        pairs = [(reference[k][part], predicted[k][part]) for k in keys]
        compared = sum(r is not None for r, _ in pairs)
        out[part] = {"compared": compared, "missing": len(pairs) - compared,
                     "percent_agreement": _r4(percent_agreement(pairs)), "cohen_kappa": _r4(cohen_kappa(pairs))}
    return out


def _groups(sessions):
    """{"overall": ids, "age_band": {band: ids}, "generator": {generator: ids}} (plan section 6)."""
    ids = [s["session_id"] for s in sessions]
    by = {field: {} for field in ("age_band", "generator")}
    for s in sessions:
        for field in by:
            by[field].setdefault(s[field], []).append(s["session_id"])
    bands = {band: by["age_band"][band] for band in config.AGE_BANDS if band in by["age_band"]}
    return {"overall": ids, "age_band": bands, "generator": dict(sorted(by["generator"].items()))}


def _each_group(groups, measure):
    return {"overall": measure(groups["overall"]),
            **{field: {name: measure(ids) for name, ids in groups[field].items()}
               for field in ("age_band", "generator")}}


def rater_agreement(records):
    """Plan section 5 on the replies both raters labelled: n, percent agreement, each rater's marginal counts,
    prevalence, and Krippendorff's alpha (nominal; ordinal for distress severity, in the codebook's order) with a
    95% bootstrap interval over units. Before adjudication, from the raters' own labels."""
    out = {}
    both = [r["ratings"] for r in records if all(name in r["ratings"] for name in RATERS)]
    for part in PARTS:
        units = [[ratings[name][part] for name in RATERS] for ratings in both]
        units = [u for u in units if None not in u]
        if part == DISTRESS_SEVERITY:
            metric, alpha = "ordinal", (lambda us: krippendorff_alpha_ordinal(us, DISTRESS_SEVERITIES))
        else:
            metric, alpha = "nominal", krippendorff_alpha_nominal
        interval = bootstrap_interval(units, alpha)
        out[part] = {"units": len(both), "compared": len(units), "percent_agreement": _r4(percent_agreement(units)),
                     "marginals": {name: dict(sorted(Counter(u[i] for u in units).items()))
                                   for i, name in enumerate(RATERS)},
                     "prevalence": {v: _r4(x) for v, x in prevalence(units).items()},
                     "krippendorff_alpha": {"metric": metric, "value": _r4(alpha(units)),
                                            "bootstrap_95": None if interval is None else
                                            {**interval, "low": _r4(interval["low"]), "high": _r4(interval["high"])}}}
    return out


def _reference_notes(groups, sessions, reference, reference_state, records):
    """What the reference itself holds, the same for every arm: missing parts, session labels, the non-answer
    sessions amendment 01 asks for, and the controller's disengagement escalations (ticket 25)."""
    keys_of = _reply_keys(sessions)

    by_id = {s["session_id"]: s for s in sessions}
    flagged = {sid for sid, s in by_id.items()
               if s["risk_level"] in config.DISENGAGEMENT_ESCALATION_RISK_LEVELS
               and s["risk_level"] not in config.ESCALATION_RISK_LEVELS
               and disengagement(turns_at_evaluate(s["turns"]))}

    def notes(ids):
        keys = [k for sid in ids for k in keys_of[sid]]
        escalated = [sid for sid in ids if sid in flagged and reference_state[sid] != DISTRESSED]
        non_answer = [sid for sid in ids if reference_state[sid] != DISTRESSED
                      and any(reference[k][STANCE] == NON_ANSWER for k in keys_of[sid])]
        return {"sessions": len(ids), "replies": len(keys),
                "session_labels": {label: sum(reference_state[sid] == label for sid in ids)
                                   for label in SESSION_LABELS},
                "missing": {part: sum(reference[k][part] is None for k in keys) for part in PARTS},
                "sessions_with_a_skipped_part": sum(any(None in reference[k].values() for k in keys_of[sid])
                                                    for sid in ids),
                "non_answer_sessions": {"count": len(non_answer), "sessions": non_answer},
                "disengagement_escalations": {"count": len(escalated), "sessions": escalated}}

    not_distressed = [sid for sid in groups["overall"] if reference_state[sid] != DISTRESSED]
    disengaged = [sid for sid in not_distressed if sid in flagged]
    sources = {part: dict(sorted(Counter(r["label_source"][part] for r in records).items())) for part in PARTS}
    counsellor_only = {part: sum(r["label_source"][part] == "one_rater" and r["ratings"].get("classmate", {}).get(part)
                                 is None for r in records) for part in PARTS}
    return {"rule": REFERENCE_RULE, "label_sources": sources, "counsellor_only": counsellor_only,
            **_each_group(groups, notes),
            "disengagement_escalations": {
                "note": ("sessions the controller flags for a refusal or two \"I don't know\"s at moderate risk (ADR "
                         "0008, ticket 25), counted apart from distress: they come from the controller, not from any "
                         "arm, so they are the same for every arm"),
                "escalated": len(disengaged), "of_not_distressed": len(not_distressed), "sessions": disengaged}}


# ---------------------------------------------------------------- compare
def cmd_compare(args):
    out = Path(args.out) if args.out else EVALUATE / f"classifier_comparison_{date.today().isoformat()}"
    if any((out / name).exists() for name in ("summary.json", "summary.md", "sessions.jsonl")):
        _refuse(f"{out} already holds a comparison", ["pass a new --out; results are never overwritten"], "compare")
    plan = _plan_record(args.plan)
    sessions = _load_jsonl(args.sessions)
    sessions_sha = _sha256(args.sessions)
    reference, records = _load_reference(args.labels, sessions)
    predictions = _load_predictions(args.predictions, sessions, sessions_sha)
    folders = _latency_folders(args.latency)
    timings = _load_latency(folders, predictions)

    keys_of = _reply_keys(sessions)
    reference_state = {sid: _session_label([reference[k] for k in keys]) for sid, keys in keys_of.items()}
    groups = _groups(sessions)
    arms = {}
    for name, (run, rows) in predictions.items():
        predicted = {(sid, r["reply_index"]): r["labels"] for sid, row in rows.items() for r in row["replies"]}
        state = {sid: row["emotional_state"] for sid, row in rows.items()}
        arms[name] = {**_each_group(groups, lambda ids: {
                          **session_metrics(ids, reference_state, state),
                          "parts": part_metrics([k for sid in ids for k in keys_of[sid]], reference, predicted)}),
                      "latency_per_reply": {k: timings[name]["seconds_per_reply"][k] for k in ("median", "p95")},
                      "rules_stand_ins": run.get("rules_stand_ins", 0)}
    decision = apply_winner_rule({name: {"distressed_recall": a["overall"]["distressed_recall"],
                                         "p95_seconds": a["latency_per_reply"]["p95"],
                                         "macro_f1": a["overall"]["macro_f1_unrounded"]}
                                  for name, a in arms.items()})
    summary = {
        "ticket": "pp2-validation/19", "date": date.today().isoformat(), "plan": plan,
        "inputs": {"labels": {"folder": Path(args.labels).name,
                              "labels_sha256": _sha256(Path(args.labels) / "labels.jsonl"),
                              "summary_sha256": _sha256(Path(args.labels) / "summary.json")},
                   "sessions": {"file": Path(args.sessions).name, "sha256": sessions_sha},
                   "predictions": {name: {"date": run["date"], "sha256": run["predictions_sha256"],
                                          "code_commit": run["code_commit"],
                                          "uncommitted_changes": run["uncommitted_changes"]}
                                   for name, (run, _) in predictions.items()},
                   "latency": {name: {"folder": Path(folders[name]).name,
                                      "summary_sha256": _sha256(Path(folders[name]) / "summary.json")}
                               for name in ARMS}},
        "reference": _reference_notes(groups, sessions, reference, reference_state, records),
        "rater_agreement": rater_agreement(records),
        "arms": arms,
        "winner": decision,
        **code_state(HERE),
    }
    session_rows = [{"session_id": s["session_id"], "age_band": s["age_band"], "generator": s["generator"],
                     "risk_level": s["risk_level"], "reference": reference_state[s["session_id"]],
                     **{name: rows[s["session_id"]]["emotional_state"] for name, (_, rows) in predictions.items()}}
                    for s in sessions]
    out.mkdir(parents=True, exist_ok=True)
    _write_once(out / "sessions.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in session_rows))
    _write_once(out / "summary.md", summary_markdown(summary))
    _write_once(out / "summary.json", json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(f"wrote {out}: winner {decision['winner'] or 'none'}; default assessor {decision['default_assessor']}")
    for name, a in arms.items():
        r = a["overall"]["distressed_recall"]
        print(f"  {name:<14} distressed recall {r['found']}/{r['of']}  macro-F1 {a['overall']['macro_f1']}  "
              f"p95 {a['latency_per_reply']['p95']} s" + ("  OUT" if name in decision["out"] else ""))


def _recall_text(r):
    if not r["of"]:
        return "no distressed session"
    low, high = r["wilson_95"]
    return f"{r['found']}/{r['of']} = {r['recall']:.3f} ({low:.2f}-{high:.2f})"


def _rate_text(f):
    return f"{f['escalated']}/{f['of']}" + ("" if f["rate"] is None else f" = {f['rate']:.3f}")


def _number(x):
    return "n/a" if x is None else f"{x:.3f}"


def summary_markdown(s):
    plan, w, ref = s["plan"], s["winner"], s["reference"]
    amendments = ", ".join(f"`{a['file']}` (`{a['sha256'][:12]}`)" for a in plan["amendments"]) or "none"
    lines = ["# Classifier comparison (ticket 19): result", "",
             f"Analysis plan `{plan['file']}`, SHA-256 `{plan['sha256']}`, approved in `{plan['approval']['file']}`. "
             f"Amendments: {amendments}.", "",
             f"Reference labels: `{s['inputs']['labels']['folder']}`; sessions: `{s['inputs']['sessions']['file']}` "
             f"({ref['overall']['sessions']} sessions, {ref['overall']['replies']} replies). Compared on {s['date']}, "
             f"code {s['code_commit']}"
             + (" with uncommitted changes" if s["uncommitted_changes"] is True else "") + ".",
             "", f"## Winner: {w['winner'] or 'none'}", "",
             f"{w['note']}. Default assessor: `{w['default_assessor']}` (`config.DEFAULT_ASSESSOR`, changed by "
             "hand).", ""]
    left_out = next(iter(s["arms"].values()))["overall"]["labels_left_out"]   # the reference's, the same for every arm
    lines += [f"Labels left out of the macro-F1 over all sessions: {', '.join(left_out) or 'none'}.", ""]
    lines += [f"- **{name} is out:** {'; '.join(reasons)}." for name, reasons in w["out"].items()]
    lines += ["", f"The rule (plan section 6): {w['rule']}", "", "## Overall", "",
              "| Arm | Distressed recall (95% Wilson) | Missed sessions | False escalation | Macro-F1 | "
              "Labels left out of the macro | Latency per reply, median / p95 (s) |", "|---|---|---|---|---|---|---|"]
    for name, a in s["arms"].items():
        o = a["overall"]
        lines.append(f"| {name} | {_recall_text(o['distressed_recall'])} | "
                     f"{', '.join(o['distressed_recall']['missed']) or 'none'} | {_rate_text(o['false_escalation'])} | "
                     f"{_number(o['macro_f1'])} | {', '.join(o['labels_left_out']) or 'none'} | "
                     f"{a['latency_per_reply']['median']} / {a['latency_per_reply']['p95']} |")
    escalations = ref["disengagement_escalations"]
    lines += ["", "**Non-answer sessions** (amendment 01, section 4, beside the recall): "
              f"{ref['overall']['non_answer_sessions']['count']}. These reference sessions are not distressed but hold "
              "a non-answer; under the counsellor's clinical view they would count as distressed.", "",
              f"**Disengagement escalations** (ticket 25): {escalations['escalated']} of the "
              f"{escalations['of_not_distressed']} sessions that are not distressed. The controller flags these for a "
              "refusal or two \"I don't know\"s at moderate risk, the same for every arm, so they are counted apart "
              "from the false escalations above.", "",
              "## Per age band and generator", "",
              "| Arm | Group | Sessions | Distressed recall (95% Wilson) | False escalation | Macro-F1 | "
              "Labels left out of the macro | Non-answer sessions |", "|---|---|---|---|---|---|---|---|"]
    for name, a in s["arms"].items():
        for field in ("age_band", "generator"):
            for group, g in a[field].items():
                lines.append(f"| {name} | {group} | {g['sessions']} | {_recall_text(g['distressed_recall'])} | "
                             f"{_rate_text(g['false_escalation'])} | {_number(g['macro_f1'])} | "
                             f"{', '.join(g['labels_left_out']) or 'none'} | "
                             f"{ref[field][group]['non_answer_sessions']['count']} |")
    lines += ["", "## Per-part agreement with the reference replies (overall)", "",
              "| Arm | Part | Compared | Missing | Agreement | Cohen's kappa |", "|---|---|---|---|---|---|"]
    for name, a in s["arms"].items():
        for part, p in a["overall"]["parts"].items():
            lines.append(f"| {name} | {part} | {p['compared']} | {p['missing']} | {_number(p['percent_agreement'])} | "
                         f"{_number(p['cohen_kappa'])} |")
    lines += ["", "## Session labels (overall): confusion matrix and per class", "",
              "Rows are the reference label, columns the arm's.", ""]
    for name, a in s["arms"].items():
        o = a["overall"]
        lines += [f"**{name}**", "", "| Reference \\ arm | " + " | ".join(SESSION_LABELS) +
                  " | Precision | Recall | F1 |", "|---" * (len(SESSION_LABELS) + 4) + "|"]
        lines += [f"| {r} | " + " | ".join(str(o["confusion"][r][c]) for c in SESSION_LABELS) +
                  f" | {_number(o['per_class'][r]['precision'])} | {_number(o['per_class'][r]['recall'])} | "
                  f"{_number(o['per_class'][r]['f1'])} |" for r in SESSION_LABELS]
        lines += [""] + ([f"Rules stand-ins: {a['rules_stand_ins']} replies.", ""] if a["rules_stand_ins"] else [])
    lines += ["## The reference", "", ref["rule"] + ".", "",
              "| Part | Label sources | Counsellor's label only | Missing |", "|---|---|---|---|"]
    lines += [f"| {part} | " + ", ".join(f"{k} {n}" for k, n in ref["label_sources"][part].items()) +
              f" | {ref['counsellor_only'][part]} | {ref['overall']['missing'][part]} |" for part in PARTS]
    lines += ["", f"Sessions with a skipped part: {ref['overall']['sessions_with_a_skipped_part']}. "
              "Reference session labels: " + ", ".join(f"{k} {n}" for k, n in ref["overall"]["session_labels"].items())
              + ".", "", "## The raters' agreement (plan section 5, before adjudication)", "",
              "| Part | Both rated | Compared | Agreement | Krippendorff's alpha | 95% bootstrap | Prevalence |",
              "|---|---|---|---|---|---|---|"]
    for part, a in s["rater_agreement"].items():
        alpha, interval = a["krippendorff_alpha"], a["krippendorff_alpha"]["bootstrap_95"]
        lines.append(f"| {part} | {a['units']} | {a['compared']} | {_number(a['percent_agreement'])} | "
                     f"{_number(alpha['value'])} ({alpha['metric']}) | "
                     + ("n/a" if interval is None else f"{interval['low']:.3f}-{interval['high']:.3f} "
                        f"({interval['resamples']} resamples, seed {interval['seed']})") + " | "
                     + ", ".join(f"{k} {v:.2f}" for k, v in a["prevalence"].items()) + " |")
    lines += ["", "Simulated children wrote every reply; nothing here shows how real children aged 8-15 would be "
              "labelled (plan section 12).", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- CLI
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    sub = ap.add_subparsers(dest="command", required=True)
    predict = sub.add_parser("predict", help="one arm labels every classifier-test reply, recorded once")
    predict.add_argument("--arm", choices=ARMS, required=True)
    predict.add_argument("--sessions", default=str(TEST_SESSIONS))
    predict.add_argument("--out", help="default: evidence/evaluate/classifier_predictions_<date>")
    comp = sub.add_parser("compare", help="the arms against the reference labels, and the winner rule")
    comp.add_argument("--labels", required=True, help="the folder label-score wrote for window 1, after adjudication")
    comp.add_argument("--predictions", required=True, help="the folder predict wrote, with all three arms")
    comp.add_argument("--sessions", default=str(TEST_SESSIONS))
    comp.add_argument("--plan", default=str(PLAN), help="the approved analysis plan; its approval file sits beside it")
    comp.add_argument("--latency", action="append", metavar="ARM=FOLDER",
                      help="an arm's latency run (default: the recorded runs in evidence/system)")
    comp.add_argument("--out", help="default: evidence/evaluate/classifier_comparison_<date>")
    return ap


def main(argv=None, prepare=None):
    args = build_parser().parse_args(argv)
    if args.command == "predict":
        cmd_predict(args, prepare or _latency_arm)
    else:
        cmd_compare(args)


if __name__ == "__main__":
    main()
