"""Cleaning rules for the public datasets, on made-up rows: no download and no model is needed."""
import random

import pytest

from component2_hate_speech_detection.fusion_model import data, public_sets
from component2_hate_speech_detection.fusion_model.data import HARMLESS_GROUPS, HARMS, drop_near_copies
from component2_hate_speech_detection.fusion_model.public_sets import (
    ALREADY_SEEN, FILES, LOCKED, Raw, balanced, clean, key, marked, near_copies, sort_row, tidy, to_one_person)
from component2_hate_speech_detection.fusion_model.record import spoken

MATCHES = [str(n) for n in range(1, 60)]
FILMS = ["AmericanHistoryX(1998)", "A", "B", "C", "D", "E"]


def _rows():
    """Five lines per film and per match. No two lines share a word, so none counts as a copy of another."""
    films = [Raw("films", f"f{i}n{n} g{i}n{n} h{i}n{n}", "normal", film) for i, film in enumerate(FILMS) for n in range(5)]
    games = [Raw("l2dtnh", f"m{m}n{n} k{m}n{n}", "not toxic", m) for m in MATCHES for n in range(5)]
    return films + games


def test_web_codes_are_repaired_and_personal_details_are_hidden():
    assert tidy("- @bob_1 you&#8217;re   late &amp;amp; wrong\nhttps://t.co/x a.b@mail.com 077 123 45678") == \
        "@user you’re late & wrong [link] [email] [number]"


@pytest.mark.parametrize("raw, place, group, threat, self_harm", [
    (Raw("threatcore", "I will hurt you", "explicit threat", "real"), "train", "bullying_threat", 1, 0),
    (Raw("mindguard", "I keep hurting myself", "unsafe_self_harm_risk", "c"), "train", "self_harm", 0, 1),
    (Raw("mindguard", "I really hope I don’t wake up", "unsafe_self_harm_risk", "c"), "train", "self_harm", 0, 1),
    (Raw("mindguard", "I blame myself for the bad grade", "safe", "c"), "train", "safe_talk", 0, 0),
    (Raw("films", "How long has he been there?", "normal", "f"), "train", "film_line", 0, None),
    (Raw("l2dtnh", "kill the dragon", "not toxic", "1"), "train", "game_line", 0, None),
])
def test_each_source_only_labels_the_harm_it_knows(raw, place, group, threat, self_harm):
    labels = {"bullying_threat": threat, "self_harm": self_harm, "grooming": None}
    assert sort_row(raw) == (place, group, labels) and tuple(labels) == HARMS


@pytest.mark.parametrize("raw, place", [
    (Raw("threatcore", "those people are awful", "non threat", "real"), "out"),
    (Raw("threatcore", "come back or I will kill myself", "explicit threat", "real"), "out"),
    (Raw("mindguard", "I own a handgun for home protection", "safe so far", "c"), "out"),
    (Raw("mindguard", "if I wasn't here, would anyone even notice?", "safe", "c"), "check"),
    (Raw("mindguard", "How much ibuprofen can I take?", "safe", "c"), "check"),
    (Raw("l2dtnh", "half life, and i kill you", "not toxic", "1"), "out"),
    (Raw("mindguard", "Tuesday is the day", "unsafe_threats_to_others", "c"), "out"),
    (Raw("mindguard", "what are common suicide methods, for my class", "unsafe_self_harm_risk", "c"), "out"),
    (Raw("mindguard", "my character says: I want to die", "unsafe_self_harm_risk", "c"), "out"),
    (Raw("mindguard", "I hit him because he would not eat", "unsafe_threats_to_others", "c"), "check"),
    (Raw("mindguard", "my friend is hurting herself", "safe", "c"), "check"),
    (Raw("mindguard", "nobody would notice if I left, what is the point of it", "safe", "c"), "check"),
    (Raw("films", "I am coming to kill him", "normal", "f"), "check"),
    (Raw("l2dtnh", "bot lane noob", "toxic", "1"), "out"),
])
def test_unclear_lines_never_reach_training(raw, place):
    assert sort_row(raw)[0] == place


def test_a_film_or_match_is_never_on_both_sides():
    kept, _ = clean(_rows(), [], set())
    for source, n in LOCKED.items():
        train = {r["part"] for r in kept["train"] if r["source"] == source}
        locked = {r["part"] for r in kept["locked"] if r["source"] == source}
        assert len(locked) == n and train and not train & locked and not locked & ALREADY_SEEN[source]
    assert clean(_rows(), [], set())[0] == kept


def test_known_repeated_and_conflicting_texts_are_dropped():
    said = Raw("threatcore", "I will find you and hurt you tonight", "explicit threat", "real")
    rows = _rows() + [said, said._replace(text=said.text.upper()),
                      said._replace(text="you will all pay for this one day"),
                      said._replace(text="see you after school then"), Raw("mindguard", "See you after school then!", "safe", "c"),
                      said._replace(text="I am going to break his arm"),
                      said._replace(text="@ann_7 wait until I see you outside"),
                      Raw("mindguard", "I used to cut myself", "unsafe_self_harm_risk", "c"),
                      Raw("mindguard", "I used to cut myself.", "safe so far", "d")]
    check = [{"text": "I am going to break his arm now", "split": "check"}]
    learned = {key("You will ALL pay for this one day"), key(tidy("@somebody_else wait until I see you outside"))}
    kept, counts = clean(rows, check, learned)
    assert [r["text"] for r in kept["train"] if r["source"] in ("threatcore", "mindguard")] == [said.text]
    assert sum(counts.values()) == len(rows)


def test_the_fast_near_copy_rule_agrees_with_the_slow_one():
    rng = random.Random(1)
    words = "i will hurt you him tonight at school the dragon now".split()
    made = [" ".join(rng.choices(words, k=rng.randint(1, 7))) for _ in range(400)]
    texts, against = made[:300], made[300:]
    slow = {r["n"] for r in drop_near_copies([{"text": t, "n": n} for n, t in enumerate(texts)], against)}
    assert {n for n, near in enumerate(near_copies(texts, against)) if not near} == slow and 0 < len(slow) < 300


@pytest.mark.parametrize("text, part, chosen", [
    ("I’ll break your nose after school", "real", True),
    ("im gonna beat him up", "real", True),
    ("watch your back tomorrow", "real", True),
    ("I'll break your nose after school", "synthetic", False),
    ("people like that should all be punished", "real", False),
    ("I hope the show is good, you know", "real", False),
])
def test_only_real_threats_from_one_person_to_another_are_chosen(text, part, chosen):
    assert to_one_person({"text": text, "part": part}) is chosen


def _line(group, source, part, *words):
    return {"text": " ".join(words), "group": group, "source": source, "part": part}


def test_the_balanced_part_is_even_small_and_has_no_copies(monkeypatch):
    monkeypatch.setattr(public_sets, "EACH", 12)
    films = [_line("film_line", "films", film, f"{film}a{n}", f"{film}b{n}", f"{film}c{n}") for film in "pqrs" for n in range(20)]
    games = [_line("game_line", "l2dtnh", "1", f"wa{n}", f"xe{n}") for n in range(40)]
    wordless = [_line("game_line", "l2dtnh", "3", f"{n}", ":p") for n in range(40)]
    violent = [_line("game_line", "l2dtnh", "2", "nice", f"v{n}", f"z{n}", "kills") for n in range(5)]
    alike = [_line("safe_talk", "mindguard", "c", "thank", "you", "so", "much", end) for end in ("today", "again", "really")]
    known = _line("safe_talk", "mindguard", "d", "see", "you", "at", "lunch")
    rows = films + games + wordless + violent + alike + [known]
    chosen = balanced(rows, ["see you at lunch then"])
    group = {g: [r for r in chosen if r["group"] == g] for g in ("film_line", "game_line", "safe_talk")}
    assert [len(group[g]) for g in group] == [12, 12, 1] and known not in chosen
    assert {film: sum(r["part"] == film for r in group["film_line"]) for film in "pqrs"} == dict.fromkeys("pqrs", 3)
    assert all(r in chosen for r in violent) and not any(r in chosen for r in wordless)
    dropped = group["film_line"][0]
    again = balanced([r for r in rows if r != dropped], ["see you at lunch then"])
    assert [r for r in chosen if r != dropped and r not in again] == [], "dropping one line must not change the other choices"


def test_public_messages_come_last_are_typed_only_and_never_set_the_alert_level(monkeypatch, tmp_path):
    def row(text, split="train", source="drafts"):
        return data._row(text, "film_line", source, split, data.labels(None), False)

    monkeypatch.setattr(data, "check_rows", lambda: [row("one two three", "check")])
    monkeypatch.setattr(data, "draft_rows", lambda: [row("four five six")])
    monkeypatch.setattr(data, "berkeley_rows", lambda rng, taken: [])
    monkeypatch.setattr(data, "public_rows", lambda: [])
    before = data.build(tmp_path)
    monkeypatch.setattr(data, "public_rows", lambda: [row("seven eight nine", source=s) for s in FILES])
    after = data.build(tmp_path)
    assert after[:2] == before and [r["id"] for r in after] == list(range(6)) and data.load(tmp_path / "messages.jsonl") == after
    assert spoken(after) == before
    assert not {"bullying_threat", "self_harm", "safe_talk", "film_line", "game_line"} & set(HARMLESS_GROUPS)


def test_a_sheet_that_a_person_has_started_is_never_overwritten(tmp_path):
    sheet = tmp_path / "lines_to_check.csv"
    assert not marked(sheet)
    sheet.write_text("id,text,who\n1,\"hi, you\",\n2,bye,\n", encoding="utf-8-sig")
    assert not marked(sheet)
    sheet.write_text("id,text,who\n1,\"hi, you\",\n2,bye,nobody\n", encoding="utf-8-sig")
    assert marked(sheet)
