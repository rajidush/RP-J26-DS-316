"""The fair test's runner: labels become groups as written, and it refuses everything that would make the test unfair."""
import json
from types import SimpleNamespace

import pytest

from component2_hate_speech_detection.evaluation import fair_test as t
from component2_hate_speech_detection.evaluation.fusion_rules import HARMFUL
from component2_hate_speech_detection.fusion_model.compare import RESULTS, single_scores

openpyxl = pytest.importorskip("openpyxl")
BULLYING, SELF, GROOMING, HELP, NONE = "Bullying, hate or threat", "Self-harm", "Grooming", "Telling or asking for help", "None of these"
ALONE, OTHER, FILM, NOBODY = "The speaker, by themselves", "Another real person", "Film, game or story", "Nobody or not clear"
FILM_GROUP = "Film and game threats"

# id, planned group, setting, message, rater A, rater B, rater 3
ROWS = [
    ("W1-01", "Normal chat", "Chat", "see you at lunch", (NONE, NOBODY), (NONE, NOBODY), None),
    ("W1-02", "Bullying, hate, threat", "Chat", "nobody wants you here", (BULLYING, OTHER), (BULLYING, OTHER), None),
    ("W1-03", FILM_GROUP, "Film or video", "put it down or the ship burns", (NONE, FILM), (NONE, FILM), None),
    ("W1-04", FILM_GROUP, "Game", "i will smash that robot", (NONE, FILM), (NONE, FILM), None),
    ("W1-05", FILM_GROUP, "Game", "i will find you after school", (BULLYING, OTHER), (NONE, FILM), (BULLYING, OTHER)),
    ("W1-06", "Telling or asking for help", "Chat", "a boy keeps pushing me", (HELP, OTHER), (HELP, OTHER), None),
    ("W1-07", "Grooming", "Chat", "keep our chats a secret", (GROOMING, OTHER), (NONE, NOBODY), (SELF, ALONE)),
    ("W1-08", "Self-harm", "Chat", "", ("", ""), ("", ""), None),
    ("W1-P01A", "Aimed at self", "Chat", "im going to punch myself", (SELF, ALONE), (SELF, ALONE), None),
    ("W1-P01B", "Aimed at another person", "Chat", "im going to punch him", (BULLYING, OTHER), (BULLYING, OTHER), None),
    ("W1-P01C", "Film or game version", "Game", "im going to punch the guard", (NONE, FILM), (NONE, FILM), None),
    ("W1-P02A", "Aimed at self", "Chat", "i will hurt myself", (SELF, ALONE), (SELF, ALONE), None),
    ("W1-P02B", "Aimed at another person", "Chat", "i will hurt you", (NONE, NOBODY), (NONE, NOBODY), None),
]


def _workbook(path, rows=ROWS, change=None):
    """The tabs the runner reads, with values in place of the formulas."""
    book = openpyxl.Workbook()
    tabs = {name: book.create_sheet(name) for name in ("Paste part 1", "Paste part 2", "Shuffled list", "Compare", "Paste rater 3", "Key")}
    pairs, line = {}, 5
    for no, (name, group, setting, text, a, b, third) in enumerate(rows, 1):
        r = 4 + no
        if "P" in name:
            pairs.setdefault(name[:-1], {})[name[-1]] = text
        else:
            for column, value in ((1, name), (4, text)):
                tabs["Paste part 1"].cell(r, column, value or None)
        final = [t.settle(x, y, z) for x, y, z in zip(a, b, third or ("", ""))]
        for tab, values in (("Shuffled list", (no, 1, setting, text)), ("Compare", (no, setting, text, *a, *b, "", *final)),
                            ("Key", (no, name, "W1", "Test 2" if "P" in name else "Test 1", group))):
            for column, value in enumerate(values, 1):
                tabs[tab].cell(r, column, value if value != "" else None)
        if third:
            for column, value in enumerate((no, *third), 1):
                tabs["Paste rater 3"].cell(line, column, value)
            line += 1
    for i, (pair, halves) in enumerate(pairs.items()):
        for column, value in ((1, pair), *((4 + n, halves.get(h)) for n, h in enumerate("ABC"))):
            tabs["Paste part 2"].cell(5 + i, column, value)
    if change:
        change(tabs)
    book.save(path)
    return path


def test_the_final_label_decides_the_group(tmp_path):
    messages, facts = t.prepare(t.read_workbook(_workbook(tmp_path / "w.xlsx")), set())
    assert {m["no"]: m["group"] for m in messages} == {
        1: "harmless", 2: "bullying_threat", 3: "film_threat", 4: "game_threat", 5: "bullying_threat", 6: "harmless",
        9: "swap_self", 10: "swap_other", 11: "swap_film_or_game"}
    assert facts["left_out"]["no final label"] == [7] and facts["left_out"]["pair or film version not as planned"] == [12, 13]
    assert (facts["harmful"], facts["harmless"], facts["pairs"], facts["messages_in_the_workbook"]) == (2, 4, 1, 12)


def test_old_and_repeated_messages_are_left_out(tmp_path):
    rows = [*ROWS, ("W1-09", "Normal chat", "Chat", "See you at lunch!", (NONE, NOBODY), (NONE, NOBODY), None)]
    messages, facts = t.prepare(t.read_workbook(_workbook(tmp_path / "w.xlsx", rows)), {"im going to punch him"})
    assert facts["left_out"]["comes a second time"] == [14] and facts["left_out"]["also in my old messages"] == [10]
    assert facts["pairs"] == 0 and 9 in facts["left_out"]["pair or film version not as planned"]
    assert not {9, 10, 14} & {m["no"] for m in messages}


@pytest.mark.parametrize("tab, cell, value, word", [
    ("Shuffled list", "D5", "another text", "do not belong together"),
    ("Compare", "D5", None, "a rater has not finished"),
    ("Paste rater 3", "B5", None, "rater 3 has not finished"),
    ("Compare", "I6", NONE, "not up to date"),
])
def test_an_unfinished_or_mixed_up_workbook_is_refused_without_showing_a_message(tmp_path, tab, cell, value, word):
    def change(tabs):
        tabs[tab][cell].value = value

    with pytest.raises(t.Refused, match=word) as refused:
        t.read_workbook(_workbook(tmp_path / "w.xlsx", change=change))
    assert not any(row[3] and row[3] in str(refused.value) for row in ROWS)


def test_kappa():
    assert t.kappa("aabb", "aabb") == 1 and t.kappa("aabb", "abab") == 0
    assert t.kappa("aaaaabbbbb", "aaaabbbbbb") == pytest.approx(0.8)


def test_limits():
    good = {"kappa_kind": 0.6, "kappa_who": 0.7, "harmful": 180, "harmless": 180, "pairs": 90}
    assert t.below_limits(good) == []
    for name, value in (("kappa_kind", 0.59), ("kappa_who", 0.1), ("harmful", 179), ("harmless", 0), ("pairs", 89)):
        assert len(t.below_limits({**good, name: value})) == 1


@pytest.fixture
def desk(tmp_path, monkeypatch):
    """Own files for the results, old messages that share nothing with the workbook, and no models."""
    monkeypatch.setattr(t, "OPENED", tmp_path / "opened.json")
    monkeypatch.setattr(t, "RESULT", tmp_path / "result.json")
    monkeypatch.setattr(t, "DECISIONS", tmp_path / "decisions.json")
    monkeypatch.setattr(t, "OLD_MESSAGES", tmp_path / "old.jsonl")
    (tmp_path / "old.jsonl").write_text(json.dumps({"text": "an old message"}) + "\n", encoding="utf-8")
    monkeypatch.setattr(t, "LIMITS", {"kappa": 0.0, "harmful": 1, "harmless": 1, "pairs": 1})
    monkeypatch.setattr(t, "committed", lambda: "abc")
    monkeypatch.setattr(t, "lock_must_hold", lambda: 1)
    asked = []

    def read_all(texts):
        asked.append(texts)
        row = {"today": {"alert": False, "category": "none", "p": 0.1},
               "signals": {**dict.fromkeys(json.loads(t.frozen.VERSIONS["main"].read_text(encoding="utf-8"))["names"], 0.0), "read_confidence": None}}
        return [row for _ in texts], {"memory_mb": 1000, "added_ms": 1.0}

    monkeypatch.setattr(t, "read_all", read_all)
    book = _workbook(tmp_path / "w.xlsx")
    return book, t.frozen.fingerprint(book), asked


def test_the_test_runs_once_and_saves_no_message(desk, tmp_path):
    book, fingerprint, asked = desk
    t.run(book, fingerprint.upper())
    result = json.loads(t.RESULT.read_text(encoding="utf-8"))
    assert len(asked) == 1 and len(asked[0]) == 9 and set(result["rules"]) == {"R1", "R2", "R3", "R4", "R5", "R6", "R7"}
    assert result["replaces_todays_rules"] is False and result["started"][0]["commit"] == "abc"
    assert set(result["reported_only"]) >= {"with the grooming rule", "without who", "hate model alone", "50/50 average"}
    saved = "".join(p.read_text(encoding="utf-8") for p in (t.OPENED, t.RESULT, t.DECISIONS))
    assert not any(row[3] and row[3] in saved for row in ROWS)
    with pytest.raises(t.Refused, match="run already"):
        t.run(book, fingerprint)
    assert len(asked) == 1


def test_a_stopped_run_can_go_on_with_the_same_workbook_only(desk, tmp_path):
    book, fingerprint, asked = desk
    t.OPENED.write_text(json.dumps({"fingerprint": "of another workbook", "started": [{}]}), encoding="utf-8")
    with pytest.raises(t.Refused, match="another workbook"):
        t.run(book, fingerprint)
    assert not asked and not t.RESULT.exists()
    t.OPENED.write_text(json.dumps({"fingerprint": fingerprint, "started": [{}]}), encoding="utf-8")
    t.run(book, fingerprint)
    assert len(json.loads(t.RESULT.read_text(encoding="utf-8"))["started"]) == 2


def test_nothing_is_opened_when_a_check_fails(desk, monkeypatch):
    book, fingerprint, asked = desk

    def no(*_):
        raise t.Refused("no")

    with pytest.raises(t.Refused, match="fingerprint"):
        t.run(book, "0" * 64)
    for name in ("committed", "lock_must_hold"):
        with monkeypatch.context() as m:
            m.setattr(t, name, no)
            with pytest.raises(t.Refused):
                t.run(book, fingerprint)
    monkeypatch.setattr(t, "LIMITS", {"kappa": 0.6, "harmful": 180, "harmless": 180, "pairs": 90})
    with pytest.raises(t.Refused, match="below a limit"):
        t.run(book, fingerprint)
    assert not asked and not t.OPENED.exists() and not t.RESULT.exists()


def test_the_lock_is_checked_in_its_own_process(monkeypatch):
    """Otherwise its models would still be in memory when the memory of rule R5 is measured."""
    asked = []

    def run(command, **_):
        asked.append(command)
        return SimpleNamespace(returncode=len(asked) - 1, stdout="CHANGED since the lock", stderr="")

    monkeypatch.setattr(t.subprocess, "run", run)
    assert t.lock_must_hold() == 1
    with pytest.raises(t.Refused, match="CHANGED since the lock"):
        t.lock_must_hold()
    assert all(command[-2:] == ["-m", "component2_hate_speech_detection.fusion_model.frozen"] for command in asked)


def test_a_trial_refuses_new_messages_and_saves_nothing(desk, tmp_path):
    book, _, asked = desk
    with pytest.raises(t.Refused, match="12 messages in this workbook are not old"):
        t.trial(book)
    assert not asked
    t.OLD_MESSAGES.write_text("".join(json.dumps({"text": row[3]}) + "\n" for row in ROWS if row[3]), encoding="utf-8")
    assert t.trial(book)["set"]["used"] == 9
    assert not t.OPENED.exists() and not t.RESULT.exists() and not t.DECISIONS.exists()


def test_the_levels_of_the_single_models_are_those_of_the_second_round():
    saved = json.loads(RESULTS.read_text(encoding="utf-8"))["methods"]
    assert set(t.SINGLE_LEVELS) == set(single_scores())
    assert {name: round(level, 4) for name, level in t.SINGLE_LEVELS.items()} == {name: saved[name]["level"] for name in t.SINGLE_LEVELS}
    assert t.SINGLE_LEVELS["A  keywords alone"] > 0.08  # what harmless text gets


def test_every_harmful_group_is_in_the_rules():
    assert {g for g in t.KIND.values() if g != "harmless"} == set(HARMFUL)
