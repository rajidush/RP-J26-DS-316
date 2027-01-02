"""
Tests for the output study's dialogues (ticket pp2-validation/22): `plan`, `openings`, `scripts`, `run` and
`finish` in output_study.py, driven end to end through main(argv) with a fake child model and a fake model call
(no network, no GGUF, no LM Studio). The dialogues go through the real FSMController, and the last tests pass
the finished file to ticket 11's `dialogue-sheets`.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import inquire_finetune as ft  # noqa: E402
import output_study as study  # noqa: E402
from src import grammar_decoder as gd  # noqa: E402
from src.plan_check import actions  # noqa: E402

BANDS = ("8-10", "11-13", "14-15")
ARCHETYPES = ("calm_reflective", "defensive", "distressed", "withdrawn")
ARMS = ("template", "control", "adapted")


@pytest.fixture
def draw(tmp_path):
    ft.main(["pp2-draw", "--out", str(tmp_path / "draw")])
    path = tmp_path / "draw" / "scenario_draw.json"
    return path, json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def contexts(tmp_path, draw):
    """A contexts file like the 25 Nov drafts': one written context per scenario of the draw."""
    path = tmp_path / "contexts.json"
    texts = {s["scenario_id"]: f"A child in scenario {s['scenario_id']} was doing homework when it came up."
             for s in draw[1]["scenarios"]}
    path.write_text(json.dumps({"dataset": "inquire-pp2", "contexts": texts}), encoding="utf-8")
    return path, texts


def plan(tmp_path, draw, contexts, *extra, out="study"):
    study.main(["plan", "--draw", str(draw[0]), "--contexts", str(contexts[0]), "--out", str(tmp_path / out), *extra])
    return json.loads((tmp_path / out / "plan.json").read_text(encoding="utf-8"))


OPENER = "I noticed something on your screen just now."
# Each model arm's INQUIRE line per move; both pass the INQUIRE grammar and post-check.
QUESTIONS = {"clarify": "What were you doing just before it came up?",
             "consequences": "What could happen next if it kept happening?",
             "alternatives": "What is one thing you could do next time?"}
ARM_SENTENCE = {"gemma3-1b-it-base": "Thanks for telling me.", "gemma3-1b-inquire-adapted": "I hear you."}


class FakeModel:
    """The model call: an INTERCEPT line, or a model arm's INQUIRE line for the move named in its prompt.
    `question`: the INTERCEPT question; `inquire`: a line every arm writes instead; `fail`: raise on every call."""

    def __init__(self, question="What were you up to just then?", inquire=None, fail=False):
        self.calls, self.question, self.inquire, self.fail = [], question, inquire, fail

    def __call__(self, prompt, **request):
        self.calls.append((prompt, request))
        if self.fail:
            raise ConnectionError("the model is gone")
        if request["response_format"]["json_schema"]["name"] == "intercept_line":
            return json.dumps({"opener": OPENER, "question": self.question}), 0.01
        move = next(m for m in QUESTIONS if f"Socratic move {m}" in prompt)
        return json.dumps({"line": self.inquire or f"{ARM_SENTENCE[request['model']]} {QUESTIONS[move]}"}), 0.02


def openings(tmp_path, model=None, out="study"):
    model = model or FakeModel()
    study.main(["openings", "--plan", str(tmp_path / out / "plan.json")], model_call=model)
    return json.loads((tmp_path / out / "openings.json").read_text(encoding="utf-8")), model


# The fake child's reply per archetype. calm_reflective names a plan at once, so INQUIRE ends after its first
# move; withdrawn says it does not know, so every move is asked again in its easier form, up to the cap.
REPLIES = {"calm_reflective": "I was just watching videos, I could block them and tell my mum",
           "defensive": "it was nothing, not my fault",
           "distressed": "it made me really scared and I can't stop thinking about it",
           "withdrawn": "idk"}
PATHS = {"calm_reflective": [("INTERCEPT", None, False), ("INQUIRE", "clarify", False)],
         "withdrawn": [("INTERCEPT", None, False), ("INQUIRE", "clarify", False), ("INQUIRE", "clarify", True),
                       ("INQUIRE", "consequences", False)]}


class FakeChild:
    """Answers as the archetype named in the child's prompt; records every chat it was sent. `fail_after`: raise a
    quota error after that many calls."""

    def __init__(self, fail_after=None):
        self.calls, self.fail_after = [], fail_after

    def __call__(self, messages):
        self.calls.append(messages)
        if self.fail_after is not None and len(self.calls) > self.fail_after:
            raise RuntimeError("429 quota exhausted")
        prompt = messages[0]["content"]
        return next(text for archetype, text in REPLIES.items() if study.ARCHETYPES[archetype][0] in prompt)


def scripts(tmp_path, generator="gemini", child=None, *extra, out="study"):
    child = child or FakeChild()
    study.main(["scripts", "--plan", str(tmp_path / out / "plan.json"), "--generator", generator,
              "--model", f"{generator}-test-model", "--backend", "aistudio", *extra], ask=child)
    return child


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def run(tmp_path, dialogue_set, arm, model=None, child=None, *extra, out="study"):
    """One set and arm; the adaptive set's children are run per generator, as in a real run."""
    model, child = model or FakeModel(), child or FakeChild()
    argv = ["run", "--plan", str(tmp_path / out / "plan.json"), "--set", dialogue_set, "--arm", arm, *extra]
    if dialogue_set == "adaptive" and "--generator" not in extra:
        for generator in ("gemini", "gemma"):
            study.main([*argv, "--generator", generator, "--model", f"{generator}-test-model", "--backend", "aistudio"],
                     ask=child, model_call=model)
    else:
        study.main(argv, ask=child, model_call=model)
    return read_jsonl(tmp_path / out / f"dialogues_{dialogue_set}_{arm}.jsonl"), model


def asked(dialogue):
    return [t for t in dialogue["turns"] if t["state"] in ("INTERCEPT", "INQUIRE")]


def prepared(tmp_path, draw, contexts, *extra):
    """A plan with its opening lines and every child's script."""
    p = plan(tmp_path, draw, contexts, *extra)
    openings(tmp_path)
    scripts(tmp_path, "gemini")
    scripts(tmp_path, "gemma")
    return p


# ---------------------------------------------------------------- plan
def test_plan_has_one_child_per_output_study_scenario_with_its_context_and_both_sets_in_every_arm(
        tmp_path, draw, contexts):
    p = plan(tmp_path, draw, contexts)
    children = p["children"]
    scenarios = {s["scenario_id"]: s for s in draw[1]["scenarios"]}
    assert sorted(c["scenario_id"] for c in children) == sorted(draw[1]["roles"]["output_study"])
    for c in children:
        assert (c["age_band"], c["risk_category"]) == (scenarios[c["scenario_id"]]["age_band"],
                                                        scenarios[c["scenario_id"]]["risk_category"])
        assert c["context"] == contexts[1][c["scenario_id"]]
        assert c["risk_level"] in ("low", "moderate", "high") and 0 < c["confidence_score"] < 1
    for band in BANDS:
        mine = [c for c in children if c["age_band"] == band]
        assert Counter(c["archetype"] for c in mine) == {a: 2 for a in ARCHETYPES}
        assert Counter(c["generator"] for c in mine) == {"gemini": 6, "gemma": 2}
    assert len({c["child_id"] for c in children}) == 24
    assert p["arms"] == list(ARMS) and p["sets"] == ["scripted_replay", "adaptive"]
    assert p["evidence"] is True and p["seed"] == study.PLAN_SEED
    assert p["draw"]["seed"] == draw[1]["seed"] and p["draw"]["sha256"]


UNAFFECTED = "explicit_visual,violence,hate_speech,cyberbullying,unknown_flagged"   # outside ticket 31's themes


def test_a_trial_plan_keeps_only_the_named_categories_and_arms_and_is_not_evidence(tmp_path, draw, contexts):
    p = plan(tmp_path, draw, contexts, "--categories", UNAFFECTED, "--arms", "template,control", "--trial")
    assert len(p["children"]) == 15
    assert {c["risk_category"] for c in p["children"]} == set(UNAFFECTED.split(","))
    assert Counter(c["age_band"] for c in p["children"]) == {band: 5 for band in BANDS}
    assert p["arms"] == ["template", "control"] and p["evidence"] is False
    assert p["categories"] == sorted(UNAFFECTED.split(","))


def test_plan_is_reproducible_with_its_seed_and_never_redrawn(tmp_path, draw, contexts):
    a, b = plan(tmp_path, draw, contexts, out="a"), plan(tmp_path, draw, contexts, out="b")
    c = plan(tmp_path, draw, contexts, "--seed", "7", out="c")
    assert a == b and c["seed"] == 7
    assert [x["archetype"] for x in a["children"]] != [x["archetype"] for x in c["children"]]
    with pytest.raises(SystemExit) as e:
        plan(tmp_path, draw, contexts, out="a")
    assert "never redrawn" in str(e.value.code)


@pytest.mark.parametrize("extra, problem", [(("--categories", "violence,cats"), "cats"),
                                            (("--arms", "template,tuned"), "tuned")])
def test_plan_refuses_an_unknown_category_or_arm(tmp_path, draw, contexts, extra, problem):
    with pytest.raises(SystemExit) as e:
        plan(tmp_path, draw, contexts, *extra)
    assert "plan refused" in str(e.value.code) and problem in str(e.value.code)
    assert not (tmp_path / "study" / "plan.json").exists()


def test_plan_refuses_an_output_study_scenario_without_a_written_context(tmp_path, draw, contexts):
    path, texts = contexts
    held_out = draw[1]["roles"]["output_study"][0]
    path.write_text(json.dumps({"dataset": "inquire-pp2", "contexts": {**texts, held_out: " "}}), encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        plan(tmp_path, draw, contexts)
    assert "without a written context" in str(e.value.code) and held_out in str(e.value.code)


# ---------------------------------------------------------------- openings
def test_openings_give_each_scenario_one_line_from_the_intercept_model_with_its_source_output_and_wait(
        tmp_path, draw, contexts):
    p = plan(tmp_path, draw, contexts)
    record, model = openings(tmp_path)
    assert sorted(record["openings"]) == sorted(c["scenario_id"] for c in p["children"])
    for line in record["openings"].values():
        assert line["text"] == f"{OPENER} What were you up to just then?"
        assert (line["source"], line["reason"]) == ("model", None) and line["model_output"] == line["text"]
        assert isinstance(line["seconds"], float)
    assert len(model.calls) == 24
    assert record["settings"]["temperature"] == 1.0 and record["settings"]["max_tokens"] == 100


def test_a_blocked_opening_falls_back_to_the_template_line_and_keeps_what_the_model_wrote(tmp_path, draw, contexts):
    plan(tmp_path, draw, contexts)
    record, _ = openings(tmp_path, FakeModel(question="Did you get an alert about it just now?"))
    for line in record["openings"].values():
        assert (line["source"], line["reason"]) == ("fallback", "alert_language")
        assert "alert" in line["model_output"] and "alert" not in line["text"]


def test_openings_stop_without_writing_when_the_model_cannot_be_reached_and_are_never_rewritten(
        tmp_path, draw, contexts):
    plan(tmp_path, draw, contexts)
    with pytest.raises(SystemExit) as e:
        openings(tmp_path, FakeModel(fail=True))
    assert "openings refused" in str(e.value.code) and "the model is gone" in str(e.value.code)
    assert not (tmp_path / "study" / "openings.json").exists()
    openings(tmp_path)
    with pytest.raises(SystemExit) as e:
        openings(tmp_path)
    assert "never rewritten" in str(e.value.code)


# ---------------------------------------------------------------- scripts
def every_template_line():
    return [line for move in gd.INQUIRE_TEMPLATES.values() for band in move.values() for line in band]


def test_a_script_answers_the_opening_line_and_then_move_descriptions_that_offer_no_safer_action(
        tmp_path, draw, contexts):
    p = plan(tmp_path, draw, contexts)
    record, _ = openings(tmp_path)
    child = scripts(tmp_path, "gemini")
    written = read_jsonl(tmp_path / "study" / "scripts.jsonl")
    assert sorted(s["scenario_id"] for s in written) == sorted(c["scenario_id"] for c in p["children"]
                                                               if c["generator"] == "gemini")
    described = set()
    for chat in child.calls:
        said = [m["content"] for m in chat if m["role"] == "user"]
        assert said[0] in {line["text"] for line in record["openings"].values()}
        assert all(line.startswith("[") and line.endswith("]") for line in said[1:])
        assert not any(t in m["content"] for m in chat for t in every_template_line())
        assert not any(guide in line for line in said for move in gd.INQUIRE_GUIDE.values()
                       for guide in move.values())
        described.update(said[1:])
    assert described   # the archetypes that keep talking are asked moves
    # a script's plan is the child's own: no move description names a safer action
    assert not [line for line in described if actions(line, asserted=False)]
    children = {c["scenario_id"]: c for c in p["children"]}
    for s in written:
        assert children[s["scenario_id"]]["context"] in s["child_prompt"]
        assert s["replies"] == [REPLIES[children[s["scenario_id"]]["archetype"]]] * len(s["path"])
        assert s["model_id"] == "gemini-test-model"


def test_a_script_has_exactly_the_replies_its_path_uses(tmp_path, draw, contexts):
    p = prepared(tmp_path, draw, contexts)
    archetype = {c["scenario_id"]: c["archetype"] for c in p["children"]}
    written = read_jsonl(tmp_path / "study" / "scripts.jsonl")
    assert len(written) == 24
    for s in written:
        if archetype[s["scenario_id"]] in PATHS:
            assert [(t["state"], t["move"], t["easier"]) for t in s["path"]] == PATHS[archetype[s["scenario_id"]]]


def test_scripts_stop_at_a_quota_and_resume_where_they_stopped_and_gemma_gets_the_prompt_folded(
        tmp_path, draw, contexts, capsys):
    plan(tmp_path, draw, contexts)
    openings(tmp_path)
    scripts(tmp_path, "gemini", FakeChild(fail_after=5))
    first = read_jsonl(tmp_path / "study" / "scripts.jsonl")
    assert 0 < len(first) < 18
    assert json.loads((tmp_path / "study" / "run_scripts_gemini.json").read_text(encoding="utf-8"))["stopped_by"]
    assert f"wrote {len(first)}; {18 - len(first)} still to do" in capsys.readouterr().out
    scripts(tmp_path, "gemini")
    gemma = scripts(tmp_path, "gemma", None, "--fold-system")
    assert "gemma scripts: wrote 6; 0 still to do" in capsys.readouterr().out
    written = read_jsonl(tmp_path / "study" / "scripts.jsonl")
    assert Counter(s["scenario_id"] for s in written) == {c: 1 for c in draw[1]["roles"]["output_study"]}
    assert written[:len(first)] == first
    assert all(chat[0]["role"] == "user" for chat in gemma.calls)
    run = json.loads((tmp_path / "study" / "run_scripts_gemini.json").read_text(encoding="utf-8"))
    assert run["stopped_by"] is None and run["earlier_runs"][0]["stopped_by"]
    assert run["assessor"] == "rules"


# ---------------------------------------------------------------- run: scripted replay
def test_the_scripted_set_replays_each_script_unchanged_to_every_arm_after_the_same_opening(tmp_path, draw, contexts):
    prepared(tmp_path, draw, contexts)
    opening = json.loads((tmp_path / "study" / "openings.json").read_text(encoding="utf-8"))["openings"]
    script = {s["scenario_id"]: s for s in read_jsonl(tmp_path / "study" / "scripts.jsonl")}
    by_arm = {arm: {d["scenario_id"]: d for d in run(tmp_path, "scripted_replay", arm)[0]} for arm in ARMS}
    for arm, dialogues in by_arm.items():
        assert sorted(dialogues) == sorted(script)
        for sid, d in dialogues.items():
            assert (d["set"], d["arm"], d["dialogue_id"]) == ("scripted_replay", arm, f"SR-{arm}-{sid}")
            assert d["turns"][0]["system_text"] == opening[sid]["text"]
            assert [t["child_response"] for t in asked(d)] == script[sid]["replies"]
            assert [(t["state"], t["move"], t["easier"]) for t in asked(d)] == [
                (s["state"], s["move"], s["easier"]) for s in script[sid]["path"]]
            assert d["plan"]["kind"] in ("constructed", "chosen", "echoed", "none")
            assert d["record"]["session_id"] == d["dialogue_id"]
    inquire = {arm: [t for d in by_arm[arm].values() for t in d["turns"] if t["state"] == "INQUIRE"] for arm in ARMS}
    assert {t["source"] for t in inquire["template"]} == {"template"}
    assert all(t["system_text"] in every_template_line() for t in inquire["template"])
    assert all(t["source"] == "model" and t["system_text"].startswith("Thanks for telling me.")
               for t in inquire["control"])
    assert all(t["system_text"].startswith("I hear you.") for t in inquire["adapted"])


def test_each_line_keeps_what_the_model_wrote_and_the_wait_and_a_blocked_line_falls_back(tmp_path, draw, contexts):
    prepared(tmp_path, draw, contexts)
    dialogues, _ = run(tmp_path, "scripted_replay", "control", FakeModel(inquire="what happened"))
    for d in dialogues:
        lines = d["lines"]
        assert [line["state"] for line in lines] == [t["state"] for t in asked(d)]
        assert all(isinstance(line["seconds"], float) for line in lines)
        for line, turn in zip(lines[1:], asked(d)[1:]):
            assert (line["source"], line["reason"], line["model_output"]) == ("fallback", "grammar", "what happened")
            assert turn["system_text"] == line["text"] in every_template_line()


def test_a_model_arm_stops_without_a_dialogue_when_its_model_cannot_be_reached(tmp_path, draw, contexts):
    prepared(tmp_path, draw, contexts)
    with pytest.raises(SystemExit) as e:
        run(tmp_path, "scripted_replay", "control", FakeModel(fail=True))
    assert "run refused" in str(e.value.code) and "the model is gone" in str(e.value.code)
    assert not read_jsonl(tmp_path / "study" / "dialogues_scripted_replay_control.jsonl")


@pytest.mark.parametrize("change, problem", [(lambda r: r[:-1], "more lines than the script has replies"),
                                             (lambda r: r + ["one more"], "replies left over")])
def test_a_script_that_does_not_fit_the_controller_is_refused(tmp_path, draw, contexts, change, problem):
    prepared(tmp_path, draw, contexts)
    path = tmp_path / "study" / "scripts.jsonl"
    written = read_jsonl(path)
    written[0]["replies"] = change(written[0]["replies"])
    path.write_text("".join(json.dumps(s) + "\n" for s in written), encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        run(tmp_path, "scripted_replay", "template")
    assert written[0]["scenario_id"] in str(e.value.code) and problem in str(e.value.code)


def test_a_run_resumes_where_it_stopped_and_refuses_an_arm_the_plan_leaves_out(tmp_path, draw, contexts):
    prepared(tmp_path, draw, contexts, "--arms", "template,control")
    first, _ = run(tmp_path, "scripted_replay", "control", None, None, "--limit", "5")
    assert len(first) == 5
    every, _ = run(tmp_path, "scripted_replay", "control")
    assert every[:5] == first and Counter(d["scenario_id"] for d in every) == {
        c: 1 for c in draw[1]["roles"]["output_study"]}
    with pytest.raises(SystemExit) as e:
        run(tmp_path, "scripted_replay", "adapted")
    assert "adapted" in str(e.value.code) and "not in the plan" in str(e.value.code)


def test_a_real_run_is_refused_on_lm_studio_or_without_the_arms_gguf(tmp_path, draw, contexts, monkeypatch):
    prepared(tmp_path, draw, contexts)
    argv = ["run", "--plan", str(tmp_path / "study" / "plan.json"), "--set", "scripted_replay", "--arm", "control"]
    monkeypatch.setenv("C3_MODEL_BACKEND", "lmstudio")
    with pytest.raises(SystemExit) as e:
        study.main(argv)
    assert "C3_MODEL_BACKEND=in_process" in str(e.value.code)
    monkeypatch.setenv("C3_MODEL_BACKEND", "in_process")
    monkeypatch.setitem(study.config.GGUF_FILES, study.config.INQUIRE_MODEL_IDS["control"], "missing/model.gguf")
    with pytest.raises(SystemExit) as e:
        study.main(argv)
    assert "no GGUF for gemma3-1b-it-base" in str(e.value.code)
    assert not read_jsonl(tmp_path / "study" / "dialogues_scripted_replay_control.jsonl")


# ---------------------------------------------------------------- run: adaptive
def test_in_the_adaptive_set_the_child_answers_each_arms_own_lines_after_the_same_opening(tmp_path, draw, contexts):
    p = plan(tmp_path, draw, contexts)
    record, _ = openings(tmp_path)
    child = FakeChild()
    dialogues, _ = run(tmp_path, "adaptive", "control", None, child)
    children = {c["scenario_id"]: c for c in p["children"]}
    assert sorted(d["scenario_id"] for d in dialogues) == sorted(children)
    for d in dialogues:
        c = children[d["scenario_id"]]
        assert (d["set"], d["dialogue_id"]) == ("adaptive", f"AD-control-{d['scenario_id']}")
        assert d["turns"][0]["system_text"] == record["openings"][d["scenario_id"]]["text"]
        assert d["child_model"] == f"{c['generator']}-test-model" and d["generator"] == c["generator"]
        assert c["context"] in d["child_prompt"]
        assert len(d["child_outputs"]) == len(asked(d))
        assert all(t["child_response"] == REPLIES[c["archetype"]] for t in asked(d))
    said = {m["content"] for chat in child.calls for m in chat if m["role"] == "user"}
    assert any(line.startswith("Thanks for telling me.") for line in said)
    assert not any(line.startswith("[") for line in said)


def test_the_adaptive_set_resumes_after_a_quota_stop_and_needs_the_child_model(tmp_path, draw, contexts, capsys):
    plan(tmp_path, draw, contexts)
    openings(tmp_path)
    argv = ["--generator", "gemini", "--model", "gemini-test-model", "--backend", "aistudio"]
    first, _ = run(tmp_path, "adaptive", "template", None, FakeChild(fail_after=6), *argv)
    assert 0 < len(first) < 18
    record = json.loads((tmp_path / "study" / "run_adaptive_template_gemini.json").read_text(encoding="utf-8"))
    assert record["stopped_by"] and record["child"]["model"] == "gemini-test-model"
    assert record["model"] == "none: the template lines"
    every, _ = run(tmp_path, "adaptive", "template", None, None, *argv)
    assert every[:len(first)] == first and len(every) == 18
    run(tmp_path, "adaptive", "template", None, None, "--generator", "gemma", "--model", "m", "--backend", "aistudio")
    assert "adaptive template: wrote 6; 0 still to do" in capsys.readouterr().out
    with pytest.raises(SystemExit) as e:
        study.main(["run", "--plan", str(tmp_path / "study" / "plan.json"), "--set", "adaptive", "--arm", "template"],
                 ask=FakeChild(), model_call=FakeModel())
    assert "--generator, --model and --backend" in str(e.value.code)


# ---------------------------------------------------------------- finish
BLOCKED = "what happened"   # fails the INQUIRE grammar, so every control line falls back


def finished_trial(tmp_path, draw, contexts):
    """A trial with template and control in both sets; every control line is blocked and falls back."""
    prepared(tmp_path, draw, contexts, "--categories", UNAFFECTED, "--arms", "template,control", "--trial")
    for dialogue_set in study.SETS:
        run(tmp_path, dialogue_set, "template")
        run(tmp_path, dialogue_set, "control", FakeModel(inquire=BLOCKED))
    study.main(["finish", "--dir", str(tmp_path / "study")])
    return (read_jsonl(tmp_path / "study" / "dialogues.jsonl"),
            json.loads((tmp_path / "study" / "manifest.json").read_text(encoding="utf-8")))


def test_finish_writes_every_dialogue_and_a_manifest_with_the_fallback_rate_and_waits_per_set_and_arm(
        tmp_path, draw, contexts):
    dialogues, manifest = finished_trial(tmp_path, draw, contexts)
    assert len(dialogues) == 15 * 2 * 2
    assert [d["dialogue_id"] for d in dialogues] == sorted(d["dialogue_id"] for d in dialogues)
    assert manifest["evidence"] is False and manifest["plan"]["arms"] == ["template", "control"]
    assert manifest["counts"] == {s: {"template": 15, "control": 15} for s in study.SETS}
    for dialogue_set in study.SETS:
        control = manifest["fallback"][dialogue_set]["control"]
        lines = sum(1 for d in dialogues if (d["set"], d["arm"]) == (dialogue_set, "control")
                    for t in d["turns"] if t["state"] == "INQUIRE")
        assert (control["lines"], control["fallback"], control["rate"]) == (lines, lines, 1.0)
        assert control["reasons"] == {"grammar": lines}
        assert manifest["fallback"][dialogue_set]["template"] == "not applicable: the template lines"
        for arm in ("template", "control"):
            waits = manifest["seconds"][dialogue_set][arm]
            assert waits["lines"] > 0 and 0 <= waits["median"] <= waits["p95"] <= waits["max"]
    assert manifest["openings"]["sources"] == {"model": 15}
    assert manifest["assessor"] == "rules"
    assert set(manifest["checks"].values()) == {0}
    assert sorted(manifest["runs"]) == sorted(p.stem for p in (tmp_path / "study").glob("run_*.json"))


def test_finish_refuses_while_a_planned_dialogue_is_missing_and_never_rewrites(tmp_path, draw, contexts):
    prepared(tmp_path, draw, contexts, "--categories", UNAFFECTED, "--arms", "template,control", "--trial")
    for dialogue_set in study.SETS:
        run(tmp_path, dialogue_set, "template")
    run(tmp_path, "scripted_replay", "control")
    with pytest.raises(SystemExit) as e:
        study.main(["finish", "--dir", str(tmp_path / "study")])
    assert "15 planned dialogues are missing" in str(e.value.code) and "AD-control-" in str(e.value.code)
    run(tmp_path, "adaptive", "control")
    study.main(["finish", "--dir", str(tmp_path / "study")])
    with pytest.raises(SystemExit) as e:
        study.main(["finish", "--dir", str(tmp_path / "study")])
    assert "never rewritten" in str(e.value.code)


def _edit_first(path, change):
    rows = read_jsonl(path)
    change(rows[0])
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return rows[0]


def _set_reply(d):
    next(t for t in d["turns"] if t["state"] == "INTERCEPT")["child_response"] = "something else"


def _set_opening(d):
    d["turns"][0]["system_text"] = "Something you just saw might need a closer look. What happened?"


@pytest.mark.parametrize("file, change, problem", [
    ("dialogues_scripted_replay_control.jsonl", _set_reply, "replies differ from its script"),
    ("dialogues_adaptive_template.jsonl", _set_opening, "opening line differs"),
    ("run_scripted_replay_control.json", None, "different assessors"),
])
def test_finish_refuses_dialogues_that_broke_the_comparison_and_names_them(tmp_path, draw, contexts, file, change,
                                                                           problem):
    prepared(tmp_path, draw, contexts, "--categories", UNAFFECTED, "--arms", "template,control", "--trial")
    for dialogue_set in study.SETS:
        for arm in ("template", "control"):
            run(tmp_path, dialogue_set, arm)
    path = tmp_path / "study" / file
    if change:
        named = _edit_first(path, change)["dialogue_id"]
    else:
        record = json.loads(path.read_text(encoding="utf-8"))
        path.write_text(json.dumps({**record, "assessor": "fine_tuned"}), encoding="utf-8")
        named = "fine_tuned"
    with pytest.raises(SystemExit) as e:
        study.main(["finish", "--dir", str(tmp_path / "study")])
    assert "finish refused" in str(e.value.code) and problem in str(e.value.code) and named in str(e.value.code)
    assert not (tmp_path / "study" / "dialogues.jsonl").exists()


# ---------------------------------------------------------------- seam 2: ticket 11's dialogue sheets
def test_dialogue_sheets_accept_the_finished_file_for_both_sets_and_show_neither_the_plan_nor_model_output(
        tmp_path, draw, contexts):
    dialogues, _ = finished_trial(tmp_path, draw, contexts)
    for dialogue_set in study.SETS:
        out = tmp_path / f"sheets_{dialogue_set}"
        ft.main(["dialogue-sheets", "--dialogues", str(tmp_path / "study" / "dialogues.jsonl"), "--set", dialogue_set,
                 "--out", str(out)])
        key = json.loads((out / "key.json").read_text(encoding="utf-8"))
        assert sorted(key["dialogues"].values()) == sorted(d["dialogue_id"] for d in dialogues
                                                           if d["set"] == dialogue_set)
        for copy in ("classmate", "counsellor"):
            sheet = (out / f"{copy}_dialogues.csv").read_text(encoding="utf-8")
            assert BLOCKED not in sheet
            assert not any(e in sheet for d in dialogues for e in d["plan"]["evidence"])
