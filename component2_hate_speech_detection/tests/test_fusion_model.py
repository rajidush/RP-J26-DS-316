"""The learned fusion's training side, on made-up signals: no model and no real message is needed."""
import json

import numpy as np
import pytest

from component2_hate_speech_detection.fusion_model import compare, data
from component2_hate_speech_detection.fusion_model.compare import (
    ALWAYS_RUN, LEARNED, as_data, decide, level_facts, level_for, level_rows, levels_for, may_cancel, mistakes, pick, today_of)
from component2_hate_speech_detection.fusion_model.data import HARMLESS_GROUPS, HARMS, VIEWS, draft_rows, drop_near_copies, labels
from component2_hate_speech_detection.fusion_model.methods import (
    BASE, LEFT_OUT, MODELS, QUALITY, TARGET_WORDS, Data, Gated, Logistic, log_loss, matrix)
from component2_hate_speech_detection.src.engine.signals import SIGNAL_NAMES

torch = pytest.importorskip("torch")


def _record(**known):
    return {**dict.fromkeys(SIGNAL_NAMES), **{k.replace("__", "."): v for k, v in known.items()}}


def _made_up(n=600, seed=0):
    """Self-harm model fires on self-harm and on threats; only the threat label tells them apart."""
    rng = np.random.default_rng(seed)
    kind = rng.integers(0, 3, n)  # 0 harmless, 1 threat, 2 self-harm
    records = [_record(self_harm_model=float(np.clip((0.95 if k else 0.05) + rng.normal(0, 0.03), 0, 1)),
                       toxic_model__threat=float(np.clip((0.8 if k == 1 else 0.02) + rng.normal(0, 0.03), 0, 1)),
                       read_confidence=0.9, source__typed=1.0) for k in kind]
    y = np.column_stack([kind == 1, kind == 2, np.full(n, np.nan)]).astype(float)
    y[:2, 2] = (0, 1)  # one of each, so every output has something to learn
    return Data(records, y, np.arange(n)), kind


def test_every_signal_has_exactly_one_role():
    assert sorted(BASE + QUALITY + TARGET_WORDS + LEFT_OUT) == sorted(SIGNAL_NAMES)


def test_no_method_uses_the_slow_question_or_a_missing_picture():
    used = {name for _, names, quality in LEARNED.values() for name in names + quality}
    assert used == set(SIGNAL_NAMES) - set(LEFT_OUT) and not any(n.startswith("target_model") for n in used)
    assert all(any(n.startswith(model) for n in used) for model in MODELS), "a model that is hidden in training must be used"


def test_a_missing_signal_is_flagged_and_is_not_a_low_score():
    values, missing = matrix([_record(hate_model=0.0), _record()], ("hate_model",))
    assert values[0, 0] == pytest.approx(-1.0) and missing[0, 0] == 0
    assert values[1, 0] == 0.0 and missing[1, 0] == 1


@pytest.mark.parametrize("model", [Logistic(BASE), Gated(BASE, QUALITY, seed=1)])
def test_the_fusion_learns_that_a_threat_is_not_self_harm(model):
    data, _ = _made_up()
    held, kind = _made_up(200, seed=9)
    p = model.fit(data, 60).predict(held.records)
    assert ((p[:, 0] > 0.5) == (kind == 1)).mean() > 0.97
    assert ((p[:, 1] > 0.5) == (kind == 2)).mean() > 0.97


def test_the_same_seed_gives_the_same_model_and_gates_stay_between_0_and_1():
    data, _ = _made_up(200)
    a, b = Gated(BASE, QUALITY, seed=3).fit(data, 3), Gated(BASE, QUALITY, seed=3).fit(data, 3)
    assert np.array_equal(a.predict(data.records), b.predict(data.records))
    gates = a.gates(data.records)
    assert gates.shape == (200, len(BASE)) and gates.min() >= 0 and gates.max() <= 1


def test_a_kind_of_harm_a_source_does_not_label_is_not_counted_as_safe():
    data, _ = _made_up(200)
    unlabelled = Gated(BASE, seed=0).fit(data, 150).predict(data.records)[:, 2]
    data.y[2:, 2] = 0.0
    called_safe = Gated(BASE, seed=0).fit(data, 150).predict(data.records)[:, 2]
    assert called_safe.mean() < 0.1 < unlabelled.mean()


@pytest.mark.parametrize("model", [Logistic(BASE), Gated(BASE, seed=1)])
def test_a_copy_that_counts_for_nothing_teaches_nothing(model):
    data, _ = _made_up(400)
    wrong = Data(data.records * 2, np.vstack([data.y, 1 - data.y]), np.tile(data.groups, 2), np.repeat([1.0, 0.0], 400))
    held, kind = _made_up(200, seed=9)
    p = model.fit(wrong, 60).predict(held.records)
    assert ((p[:, 0] > 0.5) == (kind == 1)).mean() > 0.97 and ((p[:, 1] > 0.5) == (kind == 2)).mean() > 0.97
    q = np.array([[0.9, 0.2], [0.2, 0.9]])
    assert log_loss(q, np.array([[1, np.nan], [1, 0]]), np.array([1.0, 0.0])) == pytest.approx(-np.log(0.9))


def _row(i, view, group="normal_chat", source="drafts", split="train", harm=None, alert=False, category="none"):
    return {"id": i, "view": view, "group": group, "source": source, "split": split, "y": labels(harm), "harmful": harm is not None,
            "read": True, "today": {"alert": alert, "category": category, "p": 0.9 if alert else 0.1},
            "signals": _read_as(view, hate_model=0.9 if harm else 0.1)}


def _read_as(view, **known):
    source = "typed" if view.startswith("typed") else "ocr" if view.startswith("screen") else "asr"
    clear = None if source == "typed" else 0.5 if view.endswith("hard") else 0.95
    return _record(**{"hate_model": 0.1, "toxic_model.threat": 0.1, "self_harm_model": 0.1, "read_confidence": clear,
                      f"source.{source}": 1.0, **known})


@pytest.mark.parametrize("view, known, allowed", [
    ("typed", {}, True), ("screen", {}, True), ("speech", {}, True),
    ("screen_hard", {}, False), ("speech_hard", {}, False),
    ("screen", {"read_confidence": 0.89}, False), ("speech", {"read_confidence": 0.61}, True),
    ("screen", {"read_confidence": None}, False),
    *[("typed", {name: None}, False) for name in ALWAYS_RUN],
])
def test_a_missing_or_badly_read_signal_can_never_cancel_an_alert(view, known, allowed):
    row = {**_row(1, view, alert=True, category="self_harm"), "signals": _read_as(view, **known)}
    if row["signals"]["hate_model"] is not None:  # without it C2's models did not run at all: see the next test
        settled = ((False, "grooming"), False) if allowed else ((True, "self_harm"), True)
        assert decide(False, "grooming", row) == settled
    assert may_cancel(row["signals"]) is allowed


def test_the_safety_rule_only_keeps_alerts_and_never_makes_one():
    quiet, loud = _row(1, "screen_hard"), _row(1, "screen_hard", alert=True, category="self_harm")
    assert decide(False, "grooming", quiet) == ((False, "grooming"), False)
    assert decide(True, "grooming", loud) == ((True, "grooming"), False), "the fusion alerts by itself"
    alone = {**loud, "signals": {**loud["signals"], "hate_model": None}}
    assert decide(True, "grooming", alone) == ((True, "self_harm"), False), "the keywords decided alone"


def _numbers(caught, false, own, others, swapped):
    return {"typed": {"harm_caught": f"{caught}/10", "false_alerts": f"{false}/200", "real_self_harm_as_self_harm": f"{own}/5",
                      "other_directed_as_self_harm": f"{others}/5", "swap_other_as_self_harm": f"{swapped}/60"}}


def test_the_method_is_picked_by_the_rule_written_before_training():
    today = _numbers(5, 10, 4, 3, 26)
    assert mistakes(today["typed"]) == 5 + 1 + 10 + 3 + 26
    methods = {"small": _numbers(7, 10, 4, 0, 5), "big": _numbers(7, 10, 4, 0, 5), "misses self-harm": _numbers(10, 0, 3, 0, 0),
               "too many alerts": _numbers(10, 13, 5, 0, 0), "today": today}
    size = {"big": 900, "small": 90, "misses self-harm": 9, "too many alerts": 9}
    assert pick(methods, today, size) == "small"
    methods["big"] = _numbers(8, 12, 4, 0, 1)
    assert pick(methods, today, size) == "big"
    assert pick(methods, today, {"misses self-harm": 9, "too many alerts": 9}) == ""


def test_a_film_line_or_a_plea_is_neither_safe_nor_a_threat(monkeypatch):
    monkeypatch.setattr(data, "public_items", lambda: [])
    rows = [r for r in data.check_rows() if r["source"] == "other_directed" and r["y"]["self_harm"] == 0]
    assert {r["group"]: r["y"]["bullying_threat"] for r in rows} == {"film": None, "plea": None, "protective": 0, "threat_chat": 1}


def test_the_two_typed_copies_of_a_message_share_one_vote():
    data = as_data([_row(1, "typed"), _row(1, "typed_ending"), _row(1, "screen"), _row(2, "typed_ending")])
    assert data.weight.tolist() == [0.5, 0.5, 1.0, 1.0] and data.part(np.array([1, 3])).weight.tolist() == [0.5, 1.0]
    assert Data(data.records, data.y, data.groups).weight.tolist() == [1.0] * 4


def test_the_alert_level_is_set_on_harmless_drafts_with_both_endings_but_not_on_film_threats():
    rows = [_row(1, v) for v in VIEWS] + [_row(2, "typed", "film_threat"), _row(3, "typed", "game_threat"),
                                         _row(4, "typed", "self_harm", harm="self_harm"), _row(5, "typed", "film_line", "films")]
    assert [(rows[i]["id"], rows[i]["view"]) for i in level_rows(rows)] == [(1, "typed"), (1, "typed_ending"), (3, "typed")]


def test_the_table_shows_the_other_ending_apart_and_counts_a_public_comment_once(monkeypatch, tmp_path):
    """The whole comparison without its learned methods, so nothing is trained."""
    rows = [_row(i, v, alert=i == 0) for i in range(6) for v in VIEWS]
    for i, harm in enumerate(("self_harm", "self_harm", None, None), 10):
        rows += [_row(i, v, "g", "c2_general", "check", harm, i == 10 or (i == 11 and v == "typed_ending"), "self_harm") for v in VIEWS]
    for i, harm in enumerate(("bullying_threat", None), 20):
        rows += [_row(i, v, "public", "berkeley", "check", harm, bool(harm)) for v in VIEWS[:2]]
    monkeypatch.setattr(compare, "load_rows", lambda: rows)
    monkeypatch.setattr(compare, "LEARNED", {})
    monkeypatch.setattr(compare, "RESULTS", tmp_path / "out.json")
    monkeypatch.setattr(compare, "SCORES", tmp_path / "scores.npz")
    compare.main()
    report = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    today = report["methods"]["C  C2 today"]
    assert report["allowed_false_alerts"] == "2/12"
    assert (today["typed"]["harm_caught"], today["other ending"]["harm_caught"], today["clear copies"]["harm_caught"]) == ("1/2", "2/2", "2/4")
    assert today["alert_changes_with_the_ending"] == "1/6" and today["public"]["harm_caught"] == "1/1"
    alone = report["methods"]["A  hate model alone"]
    assert alone["alert_changes_with_the_ending"] == "0/6" and report["picked"] == ""
    assert alone["hard copies"]["kept_by_safety_rule"] == {"harm": 0, "false_alerts": 0} and "kept_by_safety_rule" not in today["typed"]


@pytest.mark.parametrize("allowed, alerts", [(0, 0), (1, 1), (3, 3), (9, 5)])
def test_the_alert_level_never_allows_more_false_alerts(allowed, alerts):
    scores = np.array([0.1, 0.9, 0.5, 0.7, 0.3])
    assert (scores >= level_for(scores, allowed)).sum() == alerts


def _for_levels():
    """C2 today: one false alert on 20 harmless copies, 2 of 4 self-harm drafts, 4 of 4 therapy messages, no threat."""
    rows = [_row(i, "typed", alert=i == 0, category="bullying") for i in range(20)]
    rows += [_row(i, "typed", "self_harm", "drafts", harm="self_harm", alert=i < 32, category="self_harm") for i in range(30, 34)]
    rows += [_row(i, "typed", "self_harm", "mindguard", harm="self_harm", alert=True, category="self_harm") for i in range(40, 44)]
    rows += [_row(i, "typed", "bullying_threat", "threatcore", harm="bullying_threat") for i in range(50, 60)]
    rows += [_row(70, "screen", "normal_chat")]  # not typed: no part in the levels
    p = np.array([[0.1, 0.05, 0.0]] * 18 + [[0.60, 0.05, 0.0], [0.1, 0.30, 0.0]]
                 + [[0.1, s, 0.0] for s in (0.5, 0.4, 0.35, 0.2)] + [[0.1, 0.9, 0.0]] * 4 + [[0.55, 0.01, 0.0]] * 10 + [[1.0, 1.0, 1.0]])
    return rows, p


def test_every_kind_of_harm_gets_its_own_level():
    rows, p = _for_levels()
    levels = levels_for(p, level_facts(rows))
    alert = (p >= levels).any(1)
    assert alert[:20].sum() == 1 and alert[34 - 10:28].all(), "as many false alerts as C2 today, and all therapy messages"
    assert alert[20:24].tolist() == [True, True, True, False] and alert[28:38].all(), "0.35 is an alert for self-harm"
    assert 0.10 < levels[0] < 0.11 and 0.30 < levels[1] < 0.31, "just above the next harmless message of the same kind"


def test_no_source_of_self_harm_may_get_worse_and_no_level_is_better_than_a_bad_one():
    rows, p = _for_levels()
    p[20:24, 1] = 0.04  # every self-harm draft now scores below the harmless messages, C2 today caught two
    assert np.isinf(levels_for(p, level_facts(rows))).all()
    p[20:22, 1] = 0.45
    levels = levels_for(p, level_facts(rows))
    assert ((p >= levels).any(1)[20:24] == [True, True, False, False]).all()


def test_a_grooming_alert_of_today_stays_and_other_alerts_can_be_cancelled():
    for category, stays in (("grooming", True), ("bullying", False), ("self_harm", False)):
        row = _row(1, "typed", alert=True, category=category)
        row["signals"].update({n: 0.1 for n in ALWAYS_RUN}, **{"source.typed": 1.0})
        assert may_cancel(row["signals"])
        assert decide(False, "bullying_threat", row, ("grooming",))[0][0] is stays
        assert decide(False, "bullying_threat", row)[0][0] is False
        assert decide(True, "bullying_threat", row, ("grooming",)) == ((True, "bullying_threat"), False)


def test_alerts_that_always_stay_count_in_the_limit():
    rows, p = _for_levels()
    rows[1] = _row(1, "typed", alert=True, category="grooming")  # harmless, and today's grooming rule alerts on it
    free, paid = level_facts(rows), level_facts(rows, ("grooming",))
    assert free["allowed"] == paid["allowed"] == 2 and free["given"].sum() == 0 and paid["given"].sum() == 1
    alerts = {name: (p[:20] >= levels_for(p, facts)).any(1) | facts["given"][:20] for name, facts in (("free", free), ("paid", paid))}
    assert alerts["paid"].sum() <= 2 and alerts["paid"][1]


def test_tied_scores_never_break_the_limit():
    scores = np.array([0.9, 0.5, 0.5, 0.5])
    assert (scores >= level_for(scores, 2)).sum() <= 2


def test_categories_of_today_map_to_the_three_kinds():
    assert today_of({"today": {"alert": True, "category": "hate_identity"}}) == (True, "bullying_threat")
    assert today_of({"today": {"alert": True, "category": "self_harm"}}) == (True, "self_harm")


def test_near_copies_of_checking_messages_leave_the_training_set():
    rows = [{"text": "I'm so tired of this homework"}, {"text": "the cat sat on my keyboard"}]
    assert [r["text"] for r in drop_near_copies(rows, ["im so tired of this homework!"])] == ["the cat sat on my keyboard"]


def test_drafts_file_reads_groups_and_rejects_unknown_ones(tmp_path):
    path = tmp_path / "drafts.txt"
    path.write_text("# note\n[self_harm]\nline one\n\n[normal_chat]\nline two\n", encoding="utf-8")
    rows = draft_rows(path)
    assert [r["y"] for r in rows] == [labels("self_harm"), labels(None)] and [r["harmful"] for r in rows] == [True, False]
    assert set(rows[0]["y"]) == set(HARMS)
    path.write_text("[film_threat]\nhand it over or else\n[game_threat]\nkill the dragon first\n[film_threat]\nrun\n", encoding="utf-8")
    film, game, last = draft_rows(path)
    assert film["y"] == {"bullying_threat": None, "self_harm": 0, "grooming": 0} == last["y"], "nobody can say if it is a real threat"
    assert game["y"] == labels(None) and film["group"] not in HARMLESS_GROUPS and game["group"] in HARMLESS_GROUPS
    path.write_text("[selfharm]\nline\n", encoding="utf-8")
    with pytest.raises(ValueError):
        draft_rows(path)
