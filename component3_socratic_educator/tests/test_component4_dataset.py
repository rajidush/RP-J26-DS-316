"""
Ticket pp2-validation/15: Component 4's session dataset, regenerated for ages 8-15 with the PP2 simulated children
(spec stories 64, 65). `component4_dataset.py plan / finish / rescore` through main(argv); the sessions are simulated
by `simulate_children.py run` with a fake child model, through the real FSMController.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import component4_dataset as c4  # noqa: E402
import simulate_children as sc  # noqa: E402

BANDS = ("8-10", "11-13", "14-15")
ARCHETYPES = ("calm_reflective", "defensive", "distressed", "withdrawn")


def plan(tmp_path, *extra, out="c4"):
    c4.main(["plan", "--out", str(tmp_path / out), *extra])
    return json.loads((tmp_path / out / "plan.json").read_text(encoding="utf-8"))


def children_of(p):
    by_child = {}
    for s in p["children"]:
        by_child.setdefault(s["child_id"], []).append(s)
    return by_child


def test_the_plan_has_16_children_per_band_with_balanced_primary_archetypes_and_8_to_12_sessions_each(tmp_path):
    p = plan(tmp_path)
    profiles = {c["child_id"]: c for c in p["child_profiles"]}
    assert len(profiles) == 48
    assert Counter(c["age_band"] for c in profiles.values()) == {band: 16 for band in BANDS}
    for band in BANDS:
        assert Counter(c["primary_archetype"] for c in profiles.values() if c["age_band"] == band) == {
            a: 4 for a in ARCHETYPES}
    by_child = children_of(p)
    assert set(by_child) == set(profiles)
    assert all(8 <= len(s) <= 12 for s in by_child.values())


def test_each_child_keeps_one_band_interest_and_generator_across_its_sessions(tmp_path):
    p = plan(tmp_path)
    profiles = {c["child_id"]: c for c in p["child_profiles"]}
    for child_id, sessions in children_of(p).items():
        for key in ("age_band", "interest", "generator"):
            assert {s[key] for s in sessions} == {profiles[child_id][key]}, (child_id, key)


def test_about_one_child_in_five_per_band_is_played_by_gemma_over_different_archetypes(tmp_path):
    profiles = plan(tmp_path)["child_profiles"]
    for band in BANDS:
        gemma = [c for c in profiles if c["age_band"] == band and c["generator"] == "gemma"]
        assert len(gemma) == 3
        assert len({c["primary_archetype"] for c in gemma}) == 3
    assert {c["generator"] for c in profiles} == {"gemini", "gemma"}


def test_most_sessions_follow_the_childs_primary_archetype(tmp_path):
    p = plan(tmp_path)
    primary = {c["child_id"]: c["primary_archetype"] for c in p["child_profiles"]}
    share = sum(s["archetype"] == primary[s["child_id"]] for s in p["children"]) / len(p["children"])
    assert 0.65 <= share <= 0.9


def test_ids_are_new_so_the_set_can_sit_beside_the_6_october_set_in_one_database(tmp_path):
    p = plan(tmp_path)
    assert sorted(c["child_id"] for c in p["child_profiles"])[:2] == ["C2-001", "C2-002"]
    ids = [s["session_id"] for s in p["children"]]
    assert len(set(ids)) == len(ids) and ids[0] == "S2-000001"


def test_every_session_has_a_trigger_inside_its_risk_band(tmp_path):
    p = plan(tmp_path)
    bands = {"low": (0.30, 0.49), "moderate": (0.50, 0.84), "high": (0.85, 0.99)}
    for s in p["children"]:
        low, high = bands[s["risk_level"]]
        assert low <= s["confidence_score"] <= high
        assert s["timestamp"].endswith("Z")
    assert len({s["risk_category"] for s in p["children"]}) == 8


REPLIES = {"calm_reflective": "I was just watching stuff and it popped up, next time I will close it and tell my mum",
           "defensive": "it was nothing, not my fault",
           "distressed": "it made me really scared and I can't stop thinking about it",
           "withdrawn": "idk"}


class FakeChild:
    """Answers as the archetype named in the child's prompt (no network)."""

    def __init__(self):
        self.calls = 0

    def __call__(self, messages):
        self.calls += 1
        prompt = messages[0]["content"]
        return next(text for archetype, text in REPLIES.items() if sc.ARCHETYPES[archetype][0] in prompt)


def simulate(tmp_path, out="c4"):
    """Every planned session, both generators, through ticket 06's `run`."""
    for generator in ("gemini", "gemma"):
        sc.main(["run", "--plan", str(tmp_path / out / "plan.json"), "--generator", generator,
                 "--model", f"{generator}-test-model", "--backend", "hf"], ask=FakeChild())
    return [json.loads(line) for line in (tmp_path / out / "sessions.jsonl").read_text(encoding="utf-8").splitlines()]


def test_ticket_06s_run_simulates_the_planned_sessions_through_the_real_controller(tmp_path):
    p = plan(tmp_path, "--per-archetype", "1")
    done = simulate(tmp_path)
    assert sorted(s["session_id"] for s in done) == sorted(s["session_id"] for s in p["children"])
    first = done[0]
    assert {"child_id", "age_band", "archetype", "generator", "model_id", "turns", "record"} <= set(first)
    assert "scenario_id" not in first and "pool" not in first
    assert first["record"]["session_id"] == first["session_id"]


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    """A small plan (1 child per archetype per band), simulated and finished into out/."""
    tmp_path = tmp_path_factory.mktemp("c4")
    p = plan(tmp_path, "--per-archetype", "1")
    done = simulate(tmp_path)
    c4.main(["finish", "--dir", str(tmp_path / "c4"), "--out", str(tmp_path / "out")])
    return {"plan": p, "sessions": done, "run": tmp_path / "c4", "out": tmp_path / "out"}


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def test_finish_writes_component_4s_files_with_every_planned_session(dataset):
    out = dataset["out"]
    for name in ("educator_sessions.jsonl", "educator_sessions.csv", "seed_vs_output.csv", "scenario_seeds.csv",
                 "child_replies.jsonl", "dataset.json", "DATASET_CARD.md"):
        assert (out / name).exists(), name
    records = rows(out / "educator_sessions.jsonl")
    assert sorted(r["session_id"] for r in records) == sorted(s["session_id"] for s in dataset["plan"]["children"])
    child_of = {s["session_id"]: s["child_id"] for s in dataset["plan"]["children"]}
    assert all(r["child_id"] == child_of[r["session_id"]] for r in records)


def test_the_records_keep_the_contract_and_component_4s_loader_accepts_them(dataset):
    import pandas as pd
    from component4_profiling_xai.src.emotional_pattern import FEATURES, build_features, clean_sessions
    from src.schemas import _validate_against_schema

    for r in rows(dataset["out"] / "educator_sessions.jsonl"):
        _validate_against_schema({k: v for k, v in r.items() if k != "child_id"}, "comp3_to_comp4.schema.json")
        assert set(r) == {"child_id", "session_id", "timestamp", "risk_level", "emotional_state",
                          "self_regulation_shown", "escalation_flag", "dialogue_turns", "dialogue_summary"}
    sessions = clean_sessions(pd.read_csv(dataset["out"] / "educator_sessions.csv"))
    features = build_features(sessions)
    assert list(features.columns) == FEATURES and len(features) == 12


def test_component_4s_importer_accepts_every_record(dataset, tmp_path):
    import importlib.util
    import db
    spec = importlib.util.spec_from_file_location(
        "import_comp3_sessions", PROJECT_ROOT.parent / "scripts" / "import_comp3_sessions.py")
    importer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(importer)
    result = importer.import_jsonl(dataset["out"] / "educator_sessions.jsonl", f"sqlite:///{tmp_path / 'c4.db'}")
    db.get_engine().dispose()
    assert result["invalid"] == 0, result["errors"][:3]
    assert result["inserted"] == len(dataset["plan"]["children"])


def test_no_child_reply_reaches_component_4s_records(dataset):
    said = {t["child_response"] for s in dataset["sessions"] for t in s["turns"]
            if t["child_response"] and " " in t["child_response"]}
    text = (dataset["out"] / "educator_sessions.jsonl").read_text(encoding="utf-8")
    text += (dataset["out"] / "educator_sessions.csv").read_text(encoding="utf-8")
    assert said and not [reply for reply in said if reply in text]


def test_the_evaluation_files_carry_the_band_the_generator_and_the_archetypes(dataset):
    import csv
    with open(dataset["out"] / "seed_vs_output.csv", newline="", encoding="utf-8") as f:
        cmp_rows = list(csv.DictReader(f))
    assert {"age_band", "generator", "primary_archetype", "archetype", "intended_state", "output_state"} <= set(
        cmp_rows[0])
    assert Counter(r["age_band"] for r in cmp_rows) == Counter(s["age_band"] for s in dataset["plan"]["children"])
    replies = rows(dataset["out"] / "child_replies.jsonl")
    assert all(r["turns"] and r["replies"] for r in replies)


def card(dataset):
    return (dataset["out"] / "DATASET_CARD.md").read_text(encoding="utf-8")


def test_the_card_states_the_band_coverage(dataset):
    text = card(dataset)
    for band in BANDS:
        n = sum(s["age_band"] == band for s in dataset["plan"]["children"])
        assert f"| {band} | 4 | {n} |" in text, band


def test_the_card_states_the_generator_mix_and_the_models_that_answered(dataset):
    text = card(dataset)
    for generator in ("gemini", "gemma"):
        children = {s["child_id"] for s in dataset["plan"]["children"] if s["generator"] == generator}
        n = sum(s["generator"] == generator for s in dataset["plan"]["children"])
        assert f"| {generator} | {len(children)} | {n} | {generator}-test-model |" in text, generator


def test_the_card_states_which_assessor_arm_scored_it(dataset):
    assert "**Scored by:** the rules arm" in card(dataset)
    assert json.loads((dataset["out"] / "dataset.json").read_text(encoding="utf-8"))["assessor_arm"] == "rules"


def test_the_card_reports_the_reference_check_as_it_came_out(dataset):
    text = card(dataset)
    manifest = json.loads((dataset["run"] / "manifest.json").read_text(encoding="utf-8"))
    assert [r["k"] for r in manifest["reference_check"]] == [2, 3, 4, 5]
    for r in manifest["reference_check"]:
        assert f"| {r['k']} | {r['silhouette']:.3f} | {r['ari']:.3f} |" in text


def test_the_card_counts_the_output_labels_and_lists_its_limitations(dataset):
    text = card(dataset)
    states = Counter(r["emotional_state"] for r in rows(dataset["out"] / "educator_sessions.jsonl"))
    for state, n in states.items():
        assert f"{state} {n}" in text
    assert "## Limitations" in text
    for phrase in ("Simulated children", "repeat", "rescore"):
        assert phrase in text, phrase


class ContraryArm:
    """A stand-in for another assessor arm: every child distressed, and the opposite of the rules arm's plan."""

    def assess(self, turns):
        import dataclasses
        from src.assessor import RulesAssessor
        from src.schemas import EmotionalState
        rules = RulesAssessor().assess(turns)
        plan = dataclasses.replace(rules.plan, kind="none" if rules.constructed_plan else "constructed")
        return dataclasses.replace(rules, emotional_state=EmotionalState.DISTRESSED, plan=plan)


@pytest.fixture
def copied(dataset, tmp_path):
    """The finished out/ folder copied, so a rescore never touches the module's dataset."""
    import shutil
    shutil.copytree(dataset["out"], tmp_path / "out")
    return tmp_path / "out"


def csv_rows(path):
    import csv
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_rescoring_with_the_arm_that_scored_it_changes_nothing(copied, capsys):
    before = {name: (copied / name).read_bytes() for name in ("educator_sessions.jsonl", "educator_sessions.csv",
                                                               "seed_vs_output.csv")}
    c4.main(["rescore", "--arm", "rules", "--out", str(copied)])
    assert {name: (copied / name).read_bytes() for name in before} == before
    assert "field changes: 0" in capsys.readouterr().out


def test_rescoring_with_another_arm_changes_only_emotional_state_and_self_regulation_shown(copied, capsys):
    before = rows(copied / "educator_sessions.jsonl")
    before_csv = csv_rows(copied / "educator_sessions.csv")
    c4.main(["rescore", "--arm", "contrary", "--out", str(copied)], arms={"contrary": ContraryArm})
    after = rows(copied / "educator_sessions.jsonl")
    assert [r["session_id"] for r in after] == [r["session_id"] for r in before]
    changed = {k for b, a in zip(before, after) for k in b if b[k] != a[k]}
    assert changed == {"emotional_state", "self_regulation_shown"}
    assert all(a["emotional_state"] == "distressed" for a in after)
    assert all(a["self_regulation_shown"] != b["self_regulation_shown"] for b, a in zip(before, after))
    changed_csv = {k for b, a in zip(before_csv, csv_rows(copied / "educator_sessions.csv")) for k in b if b[k] != a[k]}
    assert changed_csv == {"emotional_state", "self_regulation_shown"}
    assert {r["output_state"] for r in csv_rows(copied / "seed_vs_output.csv")} == {"distressed"}


def test_a_rescore_records_the_new_arm_and_counts_records_whose_flag_now_disagrees(copied, capsys):
    before = rows(copied / "educator_sessions.jsonl")
    c4.main(["rescore", "--arm", "contrary", "--out", str(copied)], arms={"contrary": ContraryArm})
    unflagged = sum(not r["escalation_flag"] for r in before)    # distressed now, but the dialogue did not escalate
    assert unflagged and f"distressed without escalation: {unflagged}" in capsys.readouterr().out
    scoring = json.loads((copied / "dataset.json").read_text(encoding="utf-8"))
    assert scoring["assessor_arm"] == "contrary" and scoring["distressed_without_escalation"] == unflagged
    assert "**Scored by:** the contrary arm" in (copied / "DATASET_CARD.md").read_text(encoding="utf-8")


def test_an_unknown_arm_is_refused(copied):
    with pytest.raises(SystemExit):
        c4.main(["rescore", "--arm", "nonsense", "--out", str(copied)])


def test_a_rescore_is_listed_in_dataset_json_and_on_the_card(copied):
    c4.main(["rescore", "--arm", "contrary", "--out", str(copied)], arms={"contrary": ContraryArm})
    rescores = json.loads((copied / "dataset.json").read_text(encoding="utf-8"))["rescores"]
    assert [r["arm"] for r in rescores] == ["contrary"] and rescores[0]["field_changes"] > 0
    assert "Rescored 1 time(s) since, last with the contrary arm" in (copied / "DATASET_CARD.md").read_text(
        encoding="utf-8")


def snapshot(folder):
    return {p.name: p.read_bytes() for p in Path(folder).iterdir()}


def failing_check(*_):
    raise ImportError("no sklearn here")


def test_a_failed_reference_check_leaves_a_rescored_folder_as_it_was(copied, monkeypatch):
    before = snapshot(copied)
    monkeypatch.setattr(c4, "reference_check", failing_check)
    with pytest.raises(ImportError):
        c4.main(["rescore", "--arm", "contrary", "--out", str(copied)], arms={"contrary": ContraryArm})
    assert snapshot(copied) == before


def unfinished_copy(dataset, tmp_path):
    """The dataset's run folder without its manifest, as if it had never been finished."""
    import shutil
    shutil.copytree(dataset["run"], tmp_path / "run", ignore=shutil.ignore_patterns("manifest.json"))
    return tmp_path / "run"


def test_a_failed_reference_check_leaves_out_as_it_was(dataset, copied, tmp_path, monkeypatch):
    (copied / "dataset.json").unlink()          # out/ holds an older set, as the 6 Oct one has no dataset.json
    before = snapshot(copied)
    monkeypatch.setattr(c4, "reference_check", failing_check)
    with pytest.raises(ImportError):
        c4.main(["finish", "--dir", str(unfinished_copy(dataset, tmp_path)), "--out", str(copied)])
    assert snapshot(copied) == before
    assert not (tmp_path / "run" / "manifest.json").exists()


def test_finish_refuses_to_replace_a_dataset_already_in_out(dataset, copied, tmp_path):
    before = snapshot(copied)
    with pytest.raises(SystemExit) as e:
        c4.main(["finish", "--dir", str(unfinished_copy(dataset, tmp_path)), "--out", str(copied)])
    assert "already holds a Component 4 dataset" in str(e.value.code)
    assert snapshot(copied) == before


def test_finish_refuses_while_planned_sessions_are_missing(tmp_path):
    plan(tmp_path, "--per-archetype", "1")
    sc.main(["run", "--plan", str(tmp_path / "c4" / "plan.json"), "--generator", "gemini", "--model", "m",
             "--backend", "hf"], ask=FakeChild())                        # the Gemma slice is not simulated
    with pytest.raises(SystemExit):
        c4.main(["finish", "--dir", str(tmp_path / "c4"), "--out", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


def test_the_plan_is_reproducible_from_its_seed_and_never_redrawn(tmp_path):
    from datetime import date
    a = plan(tmp_path, out="a")
    assert a == plan(tmp_path, out="b") and a["planned"] == date.today().isoformat()
    with pytest.raises(SystemExit):
        plan(tmp_path, out="a")
