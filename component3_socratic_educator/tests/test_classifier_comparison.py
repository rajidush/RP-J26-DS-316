"""
Ticket pp2-validation/19: the classifier comparison (analysis plan section 6; spec stories 50, 51, 65). Seams agreed
with the owner, 26 Dec 2026: the statistics helpers (src/agreement.py), the default-assessor switch
(config.DEFAULT_ASSESSOR and src/assessor_arms.make_assessor), `classifier_comparison.py predict` (fake arms over
fake test sessions) and `classifier_comparison.py compare` (reference labels made by ticket 09's own commands).
"""
import csv
import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import classifier_comparison as cc  # noqa: E402
import component4_dataset as c4  # noqa: E402
import inquire_finetune as inq  # noqa: E402
from src import agreement, assessor_arms, codebook, config  # noqa: E402
from src.assessor import ReplyAssessment, RulesAssessor, SessionAssessment, derive_emotional_state  # noqa: E402
from src.finetuned_assessor import FineTunedAssessor  # noqa: E402
from src.fsm_controller import FSMController  # noqa: E402
from src.plan_check import assess_plan  # noqa: E402

PARTS = (codebook.EXPRESSED_EMOTION, codebook.DISTRESS_SEVERITY, codebook.STANCE)
EMO, SEV, STANCE = PARTS


# ---------------------------------------------------------------- statistics helpers
def test_the_wilson_interval_matches_newcombes_worked_example():
    # Newcombe (1998), Statistics in Medicine 17:857-872, Table I: 81 of 263 -> 0.2553 to 0.3662.
    low, high = agreement.wilson_interval(81, 263)
    assert (round(low, 4), round(high, 4)) == (0.2553, 0.3662)


def test_the_wilson_interval_of_the_plans_own_example():
    # Analysis plan section 6: 27 of 30 distressed sessions found has an interval of about 0.74-0.97.
    low, high = agreement.wilson_interval(27, 30)
    assert (round(low, 2), round(high, 2)) == (0.74, 0.97)


def test_the_wilson_interval_stays_inside_zero_and_one_and_needs_a_count():
    # Newcombe (1998), Table I: 0 of 20 -> 0 to 0.1611.
    low, high = agreement.wilson_interval(0, 20)
    assert (low, round(high, 4)) == (0.0, 0.1611)
    assert agreement.wilson_interval(0, 0) is None


def pairs_from(table):
    """Rating pairs from a 2x2 table {(a, b): count}."""
    return [pair for pair, n in table.items() for _ in range(n)]


@pytest.mark.parametrize("table, kappa", [
    # Wikipedia, "Cohen's kappa", worked examples: p_o 0.7, p_e 0.5 -> 0.4; p_o 0.6, p_e 0.54 -> 0.1304.
    ({("yes", "yes"): 20, ("yes", "no"): 5, ("no", "yes"): 10, ("no", "no"): 15}, 0.4),
    ({("yes", "yes"): 45, ("yes", "no"): 15, ("no", "yes"): 25, ("no", "no"): 15}, 0.1304),
])
def test_cohens_kappa_matches_the_worked_examples(table, kappa):
    assert round(agreement.cohen_kappa(pairs_from(table)), 4) == kappa


def test_cohens_kappa_skips_missing_ratings_and_is_undefined_when_chance_agreement_is_total():
    assert round(agreement.cohen_kappa(pairs_from({("yes", "yes"): 20, ("yes", "no"): 5, ("no", "yes"): 10,
                                                   ("no", "no"): 15}) + [("yes", None)]), 4) == 0.4
    assert agreement.cohen_kappa([("calm", "calm"), ("calm", "calm")]) is None
    assert agreement.cohen_kappa([(None, "calm")]) is None


def mean(units):
    return sum(units) / len(units)


def test_the_bootstrap_interval_of_a_mean_matches_the_binomial_spread():
    # Resampled means of 50 zeros and 50 ones follow Binomial(100, 0.5) / 100, whose 95% range is about 0.40-0.60.
    interval = agreement.bootstrap_interval([0] * 50 + [1] * 50, mean)
    assert 0.38 <= interval["low"] <= 0.42 and 0.58 <= interval["high"] <= 0.62
    assert interval == {**interval, "resamples": 1000, "seed": 20261127, "level": 0.95}


def test_the_bootstrap_interval_is_reproducible_from_its_seed():
    units = [0, 1, 1, 0, 1, 1, 1, 0, 1, 1]
    assert agreement.bootstrap_interval(units, mean) == agreement.bootstrap_interval(units, mean)
    assert agreement.bootstrap_interval([3, 3, 3], mean) | {"seed": 0} == {"low": 3, "high": 3, "resamples": 1000,
                                                                            "seed": 0, "level": 0.95}


def test_resamples_where_the_statistic_is_undefined_are_left_out_and_counted():
    # Alpha is None for a resample in which every rating has one value; those resamples are not intervals' data.
    def first_or_none(units):
        return None if len(set(units)) == 1 else mean(units)
    interval = agreement.bootstrap_interval([0, 1], first_or_none)
    assert 0 < interval["resamples"] < 1000 and interval["low"] == interval["high"] == 0.5
    assert agreement.bootstrap_interval([1, 1], first_or_none) is None


# ---------------------------------------------------------------- the default-assessor switch
def test_the_controller_uses_the_configured_default_arm_which_is_rules_until_the_result(monkeypatch):
    assert config.DEFAULT_ASSESSOR == "rules"
    assert isinstance(FSMController().assessor, RulesAssessor)
    monkeypatch.setattr(config, "DEFAULT_ASSESSOR", "fine_tuned")   # building an arm loads no model
    assert isinstance(FSMController().assessor, FineTunedAssessor)
    assert isinstance(FSMController(assessor=RulesAssessor()).assessor, RulesAssessor)   # a given arm still wins


def test_an_unknown_arm_name_is_refused_with_the_names_that_exist(monkeypatch):
    monkeypatch.setattr(config, "DEFAULT_ASSESSOR", "fine-tuned")
    with pytest.raises(ValueError, match="rules, off_the_shelf, fine_tuned"):
        FSMController()


def test_the_component4_rescore_offers_the_same_arm_names():
    assert tuple(c4.ARMS) == assessor_arms.ARMS


# ---------------------------------------------------------------- fixtures: six test sessions, three table arms
D = ("fear", "current_mild", "neutral")       # current distress
C = ("neutral", "none", "change_talk")        # calm
F = ("anger", "none", "discord")              # defensive
U = ("neutral", "none", "disengaged")         # a non-answer
CALM_NEUTRAL = ("neutral", "none", "neutral")

# (session, band, generator, risk level, {reply: reference labels}). Each session is its own band x generator
# stratum, so the counsellor's 40% draw (at least one session per stratum) takes every session: full overlap.
SESSIONS = [("SIM-CT1", "8-10", "gemini", "moderate", {"i got really scared": D, "i will tell my mum": C}),
            ("SIM-CT2", "8-10", "gemma", "low", {"i will close it next time": C, "i can ask my dad": C}),
            ("SIM-CT3", "11-13", "gemini", "moderate", {"leave me alone": U, "nothing": U}),
            ("SIM-CT4", "11-13", "gemma", "high", {"it still scares me": D, "its not my fault": F}),
            ("SIM-CT5", "14-15", "gemini", "low", {"whatever its fine": F, "you cant tell me what to do": F}),
            ("SIM-CT6", "14-15", "gemma", "moderate", {"my hands are shaking": D})]
REFERENCE = {reply: labels for *_, replies in SESSIONS for reply, labels in replies.items()}
# Reference session labels: CT1, CT4 and CT6 distressed; CT2 calm; CT3 unclear; CT5 defensive.
ARM_TABLES = {
    "rules": dict(REFERENCE),                                                  # every reply right
    "off_the_shelf": {**REFERENCE, "my hands are shaking": CALM_NEUTRAL},      # misses CT6's distress
    "fine_tuned": {**REFERENCE, "whatever its fine": U, "you cant tell me what to do": U,   # CT5 unclear
                   "i will close it next time": D},                                       # CT2 distressed
}


def make_session(sid, band, generator, risk, replies, pool="classifier_test"):
    turns = [{"state": "INTERCEPT" if n == 0 else "INQUIRE", "system_text": f"{sid} line {n}?", "child_response": r,
              "move": None if n == 0 else "clarify", "easier": False, "age_band": band, "source": "template",
              "fallback_reason": None} for n, r in enumerate(replies)]
    turns += [{"state": "EVALUATE", "system_text": "[internal evaluation, no child-facing text]",
               "child_response": None},
              {"state": "CONTRACT", "system_text": "Thanks for talking.", "child_response": None}]
    return {"session_id": sid, "child_id": sid[4:], "pool": pool, "scenario_id": f"P{sid}", "scenario_role": pool,
            "age_band": band, "archetype": "calm_reflective", "generator": generator, "risk_category": "violence",
            "risk_level": risk, "turns": turns}


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def sessions_file(tmp_path, pool="classifier_test"):
    tmp_path.mkdir(parents=True, exist_ok=True)
    return write_jsonl(tmp_path / "classifier_test_sessions.jsonl",
                       [make_session(sid, band, gen, risk, list(replies), pool) for sid, band, gen, risk, replies
                        in SESSIONS])


class TableArm:
    """A fake arm: each reply's labels from a table; the session label and plan by the shared rules."""
    def __init__(self, table):
        self.table = table

    def assess(self, turns):
        replies = [ReplyAssessment(t.child_response, dict(zip(PARTS, self.table[t.child_response])),
                                   {p: [f"table {v}"] for p, v in zip(PARTS, self.table[t.child_response])})
                   for t in turns if t.child_response is not None]
        return SessionAssessment(replies, derive_emotional_state(replies), assess_plan(turns, replies))


def table_arms(tables=ARM_TABLES, models=None):
    """predict's arm loader with the table arms in place of the real ones."""
    def prepare(name, model_dir=None):
        return TableArm(tables[name]), (models or {}).get(name, {"note": f"table arm {name}"}), {"seconds": 0.0}
    return prepare


def predict(tmp_path, arm, sessions=None, out=None, prepare=None):
    out = out or tmp_path / "predictions"
    cc.main(["predict", "--arm", arm, "--sessions", str(sessions or sessions_file(tmp_path)), "--out", str(out)],
            prepare=prepare or table_arms())
    return out


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------- predict
def test_predict_records_each_replys_three_labels_and_the_session_label_for_one_arm(tmp_path):
    out = predict(tmp_path, "fine_tuned")
    rows = {r["session_id"]: r for r in read_jsonl(out / "fine_tuned.jsonl")}
    assert list(rows) == [s[0] for s in SESSIONS]
    ct2 = rows["SIM-CT2"]
    assert (ct2["age_band"], ct2["generator"], ct2["risk_level"], ct2["emotional_state"]) == \
        ("8-10", "gemma", "low", "distressed")
    assert [r["labels"] for r in ct2["replies"]] == [dict(zip(PARTS, D)), dict(zip(PARTS, C))]
    assert [r["reply_index"] for r in ct2["replies"]] == [0, 1]
    assert ct2["replies"][0]["evidence"][SEV] == ["table current_mild"]
    assert rows["SIM-CT5"]["emotional_state"] == "unclear"


def test_predict_records_the_run_with_the_sessions_hash_and_its_own(tmp_path):
    sessions = sessions_file(tmp_path)
    out = predict(tmp_path, "rules", sessions=sessions)
    run = json.loads((out / "rules.json").read_text(encoding="utf-8"))
    assert run["arm"] == "rules" and run["sessions"] == 6 and run["replies"] == 11
    assert run["sessions_file"] == {"file": sessions.name, "sha256": inq._sha256(sessions)}
    assert run["predictions_sha256"] == inq._sha256(out / "rules.jsonl")
    assert run["models"] == {"note": "table arm rules"} and run["warm_up"] == {"seconds": 0.0}
    assert {"code_commit", "uncommitted_changes", "runtime", "date"} <= set(run)


def test_predict_runs_the_real_rules_arm_when_no_arm_is_injected(tmp_path):
    out = tmp_path / "predictions"
    cc.main(["predict", "--arm", "rules", "--sessions", str(sessions_file(tmp_path)), "--out", str(out)])
    rows = {r["session_id"]: r for r in read_jsonl(out / "rules.jsonl")}
    assert rows["SIM-CT1"]["emotional_state"] == "distressed"   # "i got really scared": the rules' fear phrase


def test_predict_refuses_sessions_outside_the_classifier_test_pool(tmp_path):
    with pytest.raises(SystemExit, match="classifier_test"):
        predict(tmp_path, "rules", sessions=sessions_file(tmp_path, pool="train_dev"))
    assert not (tmp_path / "predictions").exists()


def test_predict_never_overwrites_an_arms_recorded_predictions_but_adds_other_arms(tmp_path):
    out = predict(tmp_path, "rules")
    predict(tmp_path, "fine_tuned", out=out)
    before = (out / "rules.jsonl").read_bytes()
    with pytest.raises(SystemExit, match="already"):
        predict(tmp_path, "rules", out=out)
    assert (out / "rules.jsonl").read_bytes() == before and (out / "fine_tuned.jsonl").exists()


# ---------------------------------------------------------------- the winner rule (plan section 6, steps 1-4)
def arm_result(found, of, p95, macro_f1):
    return {"distressed_recall": {"found": found, "of": of}, "p95_seconds": p95, "macro_f1": macro_f1}


def test_an_arm_below_090_distressed_recall_or_over_one_second_is_out_whatever_its_macro_f1():
    decision = cc.apply_winner_rule({"rules": arm_result(26, 30, 0.001, 0.95),
                                     "off_the_shelf": arm_result(30, 30, 1.2, 0.90),
                                     "fine_tuned": arm_result(28, 30, 0.01, 0.60)})
    assert decision["out"] == {"rules": ["distressed recall 26/30 = 0.8667 is below 0.90"],
                               "off_the_shelf": ["p95 latency 1.2 s per reply is over 1.0 s"]}
    assert decision["survivors"] == ["fine_tuned"] and decision["winner"] == "fine_tuned"


def test_a_recall_of_exactly_090_survives_because_the_rule_is_below_not_at():
    decision = cc.apply_winner_rule({"rules": arm_result(27, 30, 0.001, 0.70),
                                     "off_the_shelf": arm_result(9, 10, 0.4, 0.75),
                                     "fine_tuned": arm_result(26, 30, 0.01, 0.99)})
    assert decision["survivors"] == ["rules", "off_the_shelf"] and decision["winner"] == "off_the_shelf"


def test_arms_within_002_of_the_best_macro_f1_tie_and_the_tie_goes_to_the_more_explainable_arm():
    decision = cc.apply_winner_rule({"rules": arm_result(30, 30, 0.001, 0.70),
                                     "off_the_shelf": arm_result(30, 30, 0.4, 0.78),    # exactly 0.02 below: tied
                                     "fine_tuned": arm_result(30, 30, 0.01, 0.80)})
    assert decision["best_macro_f1"] == 0.80 and decision["tied"] == ["off_the_shelf", "fine_tuned"]
    assert decision["winner"] == "off_the_shelf" and decision["default_assessor"] == "off_the_shelf"


def test_when_no_arm_survives_no_arm_wins_and_the_rules_arm_stays_the_default():
    decision = cc.apply_winner_rule({"rules": arm_result(20, 30, 0.001, 0.9),
                                     "off_the_shelf": arm_result(25, 30, 0.4, 0.9),
                                     "fine_tuned": arm_result(30, 30, 1.5, 0.9)})
    assert decision["survivors"] == [] and decision["winner"] is None and decision["default_assessor"] == "rules"
    assert "no arm survived" in decision["note"]


# ---------------------------------------------------------------- compare: fixtures
def read_sheet(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_sheet(path, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def rated_labels(tmp_path, counsellor=None, skip=((("i can ask my dad"), SEV),), adjudicate=None, calibration=False,
                 classmate_skip=()):
    """Window 1 made by ticket 09's own commands: the sheets, both raters' copies filled in, then label-score.
    `counsellor` overrides the counsellor's labels by reply; `skip` is (reply, part) both raters skipped, and
    `classmate_skip` the ones only the classmate skipped; `adjudicate` is [(reply, part, label, reason)]."""
    sessions = sessions_file(tmp_path, pool="train_dev" if calibration else "classifier_test")
    run = tmp_path / "reply_labels"
    inq.main(["label-sheets", "--sessions", str(sessions), "--out", str(run)]
             + (["--calibration"] if calibration else []))
    key = json.loads((run / "key.json").read_text(encoding="utf-8"))
    rated, item_of = [], {}
    for name, copy in key["copies"].items():
        rows = read_sheet(run / copy["sheet"])
        for row in rows:
            labels = dict(zip(PARTS, ((counsellor or {}) if name == "counsellor" else {}).get(
                row["child_reply"], REFERENCE[row["child_reply"]])))
            skipped = [*skip, *(classmate_skip if name == "classmate" else ())]
            labels |= {part: "skip" for reply, part in skipped if reply == row["child_reply"]}
            row.update(labels)
            item_of[row["child_reply"]] = row["item"]
        rated += ["--rated", f"{name}={write_sheet(tmp_path / f'{name}_filled.csv', rows)}"]
    args = ["label-score", "--key", str(run / "key.json"), *rated, "--out", str(tmp_path / "scores")]
    if adjudicate:
        path = write_sheet(tmp_path / "adjudication.csv", [{"item": item_of[reply], "part": part, "label": label,
                                                             "reason": reason}
                                                            for reply, part, label, reason in adjudicate])
        args += ["--adjudication", str(path)]
    inq.main(args)
    return tmp_path / "scores"


LATENCY_P95 = {"rules": 0.0002, "off_the_shelf": 0.42, "fine_tuned": 0.0071}
MODELS = {"fine_tuned": {"fine_tuned": {"file": "model_quantized.onnx", "sha256": "ab" * 32}}}


def latency_runs(tmp_path, p95=LATENCY_P95, models=MODELS):
    args = []
    for name, seconds in p95.items():
        folder = tmp_path / "system" / f"assessor_latency_2026-12-26_{name.replace('_', '-')}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "summary.json").write_text(json.dumps({
            "arm": name.replace("_", "-"), "seconds_per_reply": {"median": seconds / 2, "p95": seconds, "max": seconds},
            "models": models.get(name, {})}), encoding="utf-8")
        args += ["--latency", f"{name}={folder}"]
    return args


def plan_files(tmp_path, approved=True):
    folder = tmp_path / "research"
    folder.mkdir(exist_ok=True)
    plan = folder / "pp2_analysis_plan_2026-11-27.md"
    plan.write_text("# PP2 analysis plan\n", encoding="utf-8")
    named = inq._sha256(plan) if approved else "0" * 64
    (folder / "pp2_analysis_plan_2026-11-27_approval.md").write_text(f"Approved. SHA-256 `{named}`\n", encoding="utf-8")
    (folder / "pp2_analysis_plan_amendment_01_2026-12-21.md").write_text("# amendment 01\n", encoding="utf-8")
    return plan


ADJUDICATED = dict(counsellor={"whatever its fine": ("anger", "none", "sustain_talk")},
                   adjudicate=[("whatever its fine", STANCE, "discord", "the reply opposes the educator")])


def window(tmp_path, tables=ARM_TABLES, models=MODELS, labels=None):
    """Everything compare reads: the sessions, the scored labels, three arms' predictions, latency and the plan."""
    labels = labels or rated_labels(tmp_path, **ADJUDICATED)
    predictions = tmp_path / "predictions"
    for name in tables:
        predict(tmp_path, name, out=predictions, prepare=table_arms(tables, models))
    return {"labels": labels, "predictions": predictions, "sessions": sessions_file(tmp_path),
            "plan": plan_files(tmp_path), "latency": latency_runs(tmp_path, models=models)}


def compare(tmp_path, world=None, out=None, **changes):
    world = {**(world or window(tmp_path)), **changes}
    out = out or tmp_path / "comparison"
    cc.main(["compare", "--labels", str(world["labels"]), "--predictions", str(world["predictions"]),
             "--sessions", str(world["sessions"]), "--plan", str(world["plan"]), *world["latency"],
             "--out", str(out)])
    return json.loads((out / "summary.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- compare: the arms against the reference
def test_each_arm_gets_the_session_confusion_matrix_recall_with_its_interval_and_false_escalation(tmp_path):
    arms = compare(tmp_path)["arms"]
    ft = arms["fine_tuned"]["overall"]
    # Reference: CT1, CT4, CT6 distressed; CT2 calm; CT3 unclear; CT5 defensive. The fine-tuned table calls CT2
    # distressed and CT5 unclear.
    assert ft["confusion"] == {"calm": {"calm": 0, "defensive": 0, "distressed": 1, "unclear": 0},
                               "defensive": {"calm": 0, "defensive": 0, "distressed": 0, "unclear": 1},
                               "distressed": {"calm": 0, "defensive": 0, "distressed": 3, "unclear": 0},
                               "unclear": {"calm": 0, "defensive": 0, "distressed": 0, "unclear": 1}}
    # Wilson, 3 of 3: (1 + z^2/6 - z*sqrt(z^2/36)) / (1 + z^2/3) = 0.4385, worked by hand.
    assert ft["distressed_recall"] == {"found": 3, "of": 3, "recall": 1.0, "wilson_95": [0.4385, 1.0],
                                       "false_negatives": 0, "missed": []}
    assert ft["false_escalation"] == {"escalated": 1, "of": 3, "rate": 0.3333, "sessions": ["SIM-CT2"]}
    # Per class: calm P - R 0 F1 0; defensive P - R 0 F1 0; distressed P 3/4 R 1 F1 6/7; unclear P 1/2 R 1 F1 2/3.
    assert ft["per_class"]["distressed"] == {"reference": 3, "predicted": 4, "precision": 0.75, "recall": 1.0,
                                             "f1": 0.8571}
    assert ft["per_class"]["calm"] == {"reference": 1, "predicted": 0, "precision": None, "recall": 0.0, "f1": 0.0}
    assert ft["macro_f1"] == 0.381 and ft["labels_left_out"] == []   # (0 + 0 + 6/7 + 2/3) / 4

    ots = arms["off_the_shelf"]["overall"]   # misses CT6 (calls it calm)
    assert ots["distressed_recall"] | {"wilson_95": None} == {"found": 2, "of": 3, "recall": 0.6667, "wilson_95": None,
                                                              "false_negatives": 1, "missed": ["SIM-CT6"]}
    assert ots["macro_f1"] == 0.8667   # calm 2/3, defensive 1, distressed 4/5, unclear 1
    assert arms["rules"]["overall"]["macro_f1"] == 1.0


def test_every_measure_is_reported_per_age_band_and_per_generator_too(tmp_path):
    arms = compare(tmp_path)["arms"]
    young = arms["fine_tuned"]["age_band"]["8-10"]   # CT1 distressed and CT2 calm; it calls both distressed
    assert young["sessions"] == 2 and young["labels_left_out"] == ["defensive", "unclear"]
    assert young["macro_f1"] == 0.3333   # calm 0, distressed 2/3 (P 1/2, R 1)
    gemma = arms["off_the_shelf"]["generator"]["gemma"]   # CT2 calm, CT4 and CT6 distressed; CT6 missed
    assert (gemma["distressed_recall"]["found"], gemma["distressed_recall"]["of"]) == (1, 2)
    assert gemma["macro_f1"] == 0.6667
    assert list(arms["rules"]["age_band"]) == ["8-10", "11-13", "14-15"]
    assert list(arms["rules"]["generator"]) == ["gemini", "gemma"]


def test_each_part_is_compared_reply_by_reply_and_a_skipped_part_is_left_out_and_counted(tmp_path):
    summary = compare(tmp_path)
    ots = summary["arms"]["off_the_shelf"]["overall"]["parts"]   # only "my hands are shaking" differs
    assert ots[EMO] | {"cohen_kappa": None} == {"compared": 11, "missing": 0, "percent_agreement": 0.9091,
                                                "cohen_kappa": None}
    assert (ots[SEV]["compared"], ots[SEV]["missing"], ots[SEV]["percent_agreement"]) == (10, 1, 0.9)
    assert ots[STANCE]["percent_agreement"] == 1.0
    reference = summary["reference"]
    assert reference["overall"]["missing"] == {EMO: 0, SEV: 1, STANCE: 0}
    assert reference["overall"]["sessions_with_a_skipped_part"] == 1
    assert reference["age_band"]["8-10"]["missing"][SEV] == 1 and reference["generator"]["gemini"]["missing"][SEV] == 0
    # CT2 keeps its calm label: the skipped severity has no vote, and its other reply is calm.
    assert reference["overall"]["session_labels"] == {"calm": 1, "defensive": 1, "distressed": 3, "unclear": 1}


def test_the_reference_takes_the_adjudicated_label_and_counts_where_each_label_came_from(tmp_path):
    reference = compare(tmp_path)["reference"]
    assert reference["label_sources"][STANCE] == {"adjudicated": 1, "agreed": 10}
    assert reference["label_sources"][SEV] == {"agreed": 10, "skipped": 1}


def test_overlap_disagreements_left_unadjudicated_are_refused(tmp_path):
    labels = rated_labels(tmp_path, counsellor=ADJUDICATED["counsellor"])
    with pytest.raises(SystemExit, match="not adjudicated"):
        compare(tmp_path, world=window(tmp_path, labels=labels))
    assert not (tmp_path / "comparison").exists()


def test_amendment_01s_non_answer_sessions_and_ticket_25s_disengagement_escalations_are_reported(tmp_path):
    reference = compare(tmp_path)["reference"]
    # CT3 ("leave me alone", "nothing") is not distressed under the codebook; under the counsellor's view it would be.
    assert reference["overall"]["non_answer_sessions"] == {"count": 1, "sessions": ["SIM-CT3"]}
    assert reference["age_band"]["11-13"]["non_answer_sessions"]["count"] == 1
    # CT3 is at moderate risk and the child refused, so the controller flags it, whatever the arm says.
    escalations = reference["disengagement_escalations"]
    assert (escalations["escalated"], escalations["of_not_distressed"], escalations["sessions"]) == (1, 3, ["SIM-CT3"])


def test_the_raters_agreement_is_reported_before_adjudication_with_a_bootstrap_interval(tmp_path):
    agreement_ = compare(tmp_path)["rater_agreement"]
    assert agreement_[EMO]["krippendorff_alpha"]["metric"] == "nominal"
    assert agreement_[SEV]["krippendorff_alpha"]["metric"] == "ordinal"
    assert agreement_[EMO]["krippendorff_alpha"]["value"] == 1.0 and agreement_[EMO]["percent_agreement"] == 1.0
    stance = agreement_[STANCE]   # the counsellor said sustain_talk where the classmate said discord, once in 11
    assert (stance["units"], stance["compared"], stance["percent_agreement"]) == (11, 11, 0.9091)
    assert stance["marginals"]["counsellor"]["sustain_talk"] == 1
    assert "sustain_talk" not in stance["marginals"]["classmate"]
    assert stance["krippendorff_alpha"]["value"] < 1.0
    interval = stance["krippendorff_alpha"]["bootstrap_95"]
    assert (interval["seed"], interval["level"]) == (20261127, 0.95) and interval["low"] <= interval["high"]
    assert agreement_[SEV]["compared"] == 10   # both skipped one


def test_the_winner_rule_is_applied_and_recorded_with_the_plans_hash_and_its_amendments(tmp_path):
    world = window(tmp_path)
    summary = compare(tmp_path, world=world)
    assert summary["plan"]["sha256"] == inq._sha256(world["plan"])
    assert [a["file"] for a in summary["plan"]["amendments"]] == ["pp2_analysis_plan_amendment_01_2026-12-21.md"]
    winner = summary["winner"]
    assert winner["out"] == {"off_the_shelf": ["distressed recall 2/3 = 0.6667 is below 0.90"]}
    assert winner["survivors"] == ["rules", "fine_tuned"] and winner["winner"] == "rules"
    assert summary["arms"]["off_the_shelf"]["latency_per_reply"] == {"median": 0.21, "p95": 0.42}
    sessions = read_jsonl(tmp_path / "comparison" / "sessions.jsonl")
    assert sessions[1] == {"session_id": "SIM-CT2", "age_band": "8-10", "generator": "gemma", "risk_level": "low",
                           "reference": "calm", "rules": "calm", "off_the_shelf": "calm", "fine_tuned": "distressed"}
    markdown = (tmp_path / "comparison" / "summary.md").read_text(encoding="utf-8")
    assert "Winner: rules" in markdown and summary["plan"]["sha256"] in markdown


# ---------------------------------------------------------------- compare: what it refuses
def test_a_plan_that_differs_from_the_approved_one_is_refused(tmp_path):
    world = window(tmp_path)
    world["plan"].write_text("# PP2 analysis plan, edited after approval\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="not the plan its approval file names"):
        compare(tmp_path, world=world)


def test_calibration_labels_are_refused_because_they_are_never_evidence(tmp_path):
    with pytest.raises(SystemExit, match="not evidence"):
        compare(tmp_path, world=window(tmp_path), labels=rated_labels(tmp_path / "calibration", calibration=True))


def test_a_latency_run_that_timed_another_model_is_refused(tmp_path):
    world = window(tmp_path)
    other = {"fine_tuned": {"fine_tuned": {"file": "model_quantized.onnx", "sha256": "cd" * 32}}}
    with pytest.raises(SystemExit, match="did not time the fine_tuned arm"):
        compare(tmp_path, world=world, latency=latency_runs(tmp_path / "other", models=other))


def test_predictions_of_another_sessions_file_or_an_arm_missing_are_refused(tmp_path):
    world = window(tmp_path)
    (world["predictions"] / "off_the_shelf.json").unlink()
    with pytest.raises(SystemExit, match="no off_the_shelf predictions"):
        compare(tmp_path, world=world)
    world = window(tmp_path / "second")
    changed = tmp_path / "second" / "changed.jsonl"
    changed.write_text(world["sessions"].read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="labelled another sessions file"):
        compare(tmp_path, world=world, sessions=changed)


def test_an_edited_predictions_file_is_refused(tmp_path):
    world = window(tmp_path)
    rows = world["predictions"] / "fine_tuned.jsonl"
    rows.write_text(rows.read_text(encoding="utf-8").replace('"distressed"', '"calm"', 1), encoding="utf-8")
    with pytest.raises(SystemExit, match="changed since predict recorded it"):
        compare(tmp_path, world=world)


def test_a_recorded_comparison_is_never_overwritten(tmp_path):
    world = window(tmp_path)
    compare(tmp_path, world=world)
    before = (tmp_path / "comparison" / "summary.json").read_bytes()
    with pytest.raises(SystemExit, match="already holds a comparison"):
        compare(tmp_path, world=world)
    assert (tmp_path / "comparison" / "summary.json").read_bytes() == before


# ---------------------------------------------------------------- review fixes, 26 Dec 2026
def test_an_overlap_reply_only_the_counsellor_labelled_has_no_reference_label_as_the_plan_says(tmp_path):
    # Plan section 4: "the adjudicated label where both raters labelled it ..., otherwise the classmate's label".
    labels = rated_labels(tmp_path, classmate_skip=(("it still scares me", EMO),), **ADJUDICATED)
    summary = compare(tmp_path, world=window(tmp_path, labels=labels))
    assert summary["reference"]["counsellor_only"][EMO] == 1
    assert summary["reference"]["overall"]["missing"][EMO] == 1
    assert summary["arms"]["rules"]["overall"]["parts"][EMO]["compared"] == 10


def test_the_tie_is_judged_on_unrounded_macro_f1(tmp_path):
    winner = compare(tmp_path)["winner"]
    assert winner["inputs"]["fine_tuned"]["macro_f1"] == pytest.approx((6 / 7 + 2 / 3) / 4, abs=1e-12)
    # 0.80 against 0.779996: 0.020004 apart, not a tie, although both round to 0.80 and 0.78.
    decision = cc.apply_winner_rule({"rules": arm_result(30, 30, 0.001, 0.779996),
                                     "off_the_shelf": arm_result(30, 30, 0.4, 0.6),
                                     "fine_tuned": arm_result(30, 30, 0.01, 0.80)})
    assert decision["tied"] == ["fine_tuned"] and decision["winner"] == "fine_tuned"


def test_an_arm_cannot_survive_step_1_when_no_reference_session_is_distressed():
    decision = cc.apply_winner_rule({"rules": arm_result(0, 0, 0.001, 0.9), "off_the_shelf": arm_result(0, 0, 0.4, 0.9),
                                     "fine_tuned": arm_result(0, 0, 0.01, 0.9)})
    assert decision["out"]["rules"] == ["no reference session is distressed, so distressed recall is undefined"]
    assert decision["winner"] is None and decision["default_assessor"] == "rules"


def test_a_folder_holding_any_file_of_a_comparison_is_refused(tmp_path):
    world = window(tmp_path)
    (tmp_path / "comparison").mkdir()
    (tmp_path / "comparison" / "sessions.jsonl").write_text("", encoding="utf-8")   # a run that stopped part-way
    with pytest.raises(SystemExit, match="already holds"):
        compare(tmp_path, world=world)


@pytest.mark.parametrize("spec, message", [("rules", "ARM=FOLDER"), ("fine-tuned=x", "no assessor arm")])
def test_a_latency_option_that_names_no_arm_is_refused(tmp_path, spec, message):
    world = window(tmp_path)
    with pytest.raises(SystemExit, match=message):
        compare(tmp_path, world=world, latency=[*world["latency"], "--latency", spec])


def test_disengagement_escalations_are_counted_per_age_band_and_generator_too(tmp_path):
    reference = compare(tmp_path)["reference"]
    assert reference["age_band"]["11-13"]["disengagement_escalations"] == {"count": 1, "sessions": ["SIM-CT3"]}
    assert reference["generator"]["gemma"]["disengagement_escalations"]["count"] == 0


def test_the_written_summary_states_the_labels_left_out_of_the_deciding_macro_f1(tmp_path):
    compare(tmp_path)
    markdown = (tmp_path / "comparison" / "summary.md").read_text(encoding="utf-8")
    winner = markdown.split("## Winner")[1].split("## Overall")[0]
    assert "Labels left out of the macro-F1 over all sessions: none." in winner
    overall = markdown.split("## Overall")[1].split("##")[0]
    assert "| Labels left out of the macro |" in overall
