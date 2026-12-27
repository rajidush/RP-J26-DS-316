"""The recorder: a rerun keeps finished messages, and no signal is ever used for another text."""
import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

from component2_hate_speech_detection.fusion_model import compare, record
from component2_hate_speech_detection.fusion_model.data import TYPED, VIEWS, finished, fingerprint, has_ending, other_ending
from component2_hate_speech_detection.src.engine.analyzer import TextSpan


def _message(i, text, source="drafts"):
    return {"id": i, "text": text, "source": source, "group": "g", "split": "train", "y": {}, "harmful": False}


def _line(row, view, **extra):
    return json.dumps({"id": row["id"], "fingerprint": fingerprint(row), "view": view, "read": True, **extra})


def test_only_whole_messages_with_the_same_text_count_as_finished(tmp_path):
    whole, part, changed, public, old, one = (_message(i, f"text {i}", "films" if i > 2 else "drafts") for i in range(6))
    lines = [_line(whole, v) for v in reversed(VIEWS)] + [_line(part, v) for v in VIEWS[:5]] + [_line(changed, v) for v in VIEWS]
    lines += [_line(public, v) for v in TYPED] + [json.dumps({"id": old["id"], "view": v, "read": True}) for v in TYPED]
    lines += [_line(one, "typed"), _line(part, VIEWS[5])[:30]]
    path = tmp_path / "signals_0.jsonl"
    path.write_text("\n".join(lines), encoding="utf-8")
    changed["text"] = "a new text"
    kept = finished([whole, part, changed, public, old, one], [path])
    assert set(kept) == {whole["id"], public["id"]}
    assert [r["view"] for r in kept[whole["id"]]] == list(VIEWS) and [r["view"] for r in kept[public["id"]]] == list(TYPED)


@pytest.mark.parametrize("text, other", [
    ("i hate you", "i hate you."), ("I hate you.", "I hate you"), ("are you ok?! ", "are you ok"), ("wait …", "wait"),
    ("no... stop", "no... stop."), ("5.5", "5.5."), ("...", "...."), ("nice :)", "nice :)."),
])
def test_the_two_typed_copies_differ_only_in_the_ending(text, other):
    assert other_ending(text) == other and record.norm(other) == record.norm(text)
    assert has_ending(text) != has_ending(other) or not record.norm(text)


@pytest.fixture
def scored(monkeypatch):
    """The recorder with stand-ins for C2's models. Gives the texts that were scored, and "read" for each picture and clip."""
    texts = []

    class Analyzer:
        scorer = SimpleNamespace(warm_up=lambda: None)

        def analyze(self, obs, age):
            texts.append(obs.spans[0].text)
            return SimpleNamespace(rung="L0", top_category="none", p=0.1, theta=0.5)

        def signals(self, obs):
            return [{"hate_model": 0.1}]

    class Reader:
        def __init__(self):
            texts.append("reader loaded")

        def views(self, row):
            texts.append("read")
            yield from ((v, None) for v in VIEWS[2:])

    monkeypatch.setattr(record, "Analyzer", Analyzer)
    monkeypatch.setattr(record, "Reader", Reader)
    return texts


def test_a_rerun_records_only_what_is_missing_or_changed(scored, tmp_path):
    out = tmp_path / "signals_0.jsonl"
    rows = [_message(0, "zero"), _message(4, "four", "films"), _message(8, "eight", "films")]
    record.record(rows, out, limit=1)
    assert scored == ["reader loaded", "zero", "zero.", "read"]
    with out.open("a", encoding="utf-8") as f:
        f.write('{"id": 4, "view": "ty')  # stopped here
    record.record(rows, out)
    assert scored[4:] == ["four", "four.", "eight", "eight."] and set(finished(rows, [out])) == {0, 4, 8}
    before = out.read_text(encoding="utf-8")
    record.record(rows, out)
    record.record(rows[1::2], tmp_path / "signals_1.jsonl")  # split into another number of parts
    assert len(scored) == 8 and out.read_text(encoding="utf-8") == before and not (tmp_path / "signals_1.jsonl").exists()
    rows[1]["text"] = "for"
    record.record(rows, out)
    assert scored[8:] == ["for", "for."] and set(finished(rows, [out])) == {0, 4, 8}
    assert out.read_text(encoding="utf-8").startswith(before), "a recorded line is never changed"
    assert not any(word in out.read_text(encoding="utf-8") for word in ("zero", "eight")), "a record never holds text"


def test_a_new_kind_of_copy_is_added_without_recording_the_others_again(scored, tmp_path):
    out, rows = tmp_path / "signals_0.jsonl", [_message(0, "zero."), _message(1, "one", "films"), _message(2, "two")]
    before = "".join(_line(rows[0], v) + "\n" for v in VIEWS if v != "typed_ending") + _line(rows[1], "typed") + "\n"
    out.write_text(before + "".join(_line(rows[2], v) + "\n" for v in VIEWS[:5]), encoding="utf-8")
    record.record(rows[:2], out)
    assert scored == ["zero", "one."], "no picture or clip is read, and the slow readers are not even loaded"
    added = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()][-2:]
    assert [(r["id"], r["view"], r["same_words"]) for r in added] == [(0, "typed_ending", 1.0), (1, "typed_ending", 1.0)]
    assert out.read_text(encoding="utf-8").startswith(before) and set(finished(rows, [out])) == {0, 1}
    record.record(rows, out)
    assert scored[2:] == ["reader loaded", "read"] and set(finished(rows, [out])) == {0, 1, 2}


def test_the_comparison_refuses_missing_signals_and_follows_the_message_order(monkeypatch, tmp_path):
    rows = [_message(i, f"text {i}", "films") for i in range(3)]
    monkeypatch.setattr(compare, "load", lambda: rows)
    monkeypatch.setattr(compare, "OUT", tmp_path)
    typed = ["\n".join(_line(r, v) for v in TYPED) + "\n" for r in rows]
    (tmp_path / "signals_0.jsonl").write_text(typed[2] + typed[0], encoding="utf-8")
    with pytest.raises(SystemExit, match="1 messages have no signals"):
        compare.load_rows()
    (tmp_path / "signals_1.jsonl").write_text(typed[1], encoding="utf-8")
    assert [(r["id"], r["view"]) for r in compare.load_rows()] == [(i, v) for i in range(3) for v in TYPED]


def test_a_changed_message_gets_a_new_clip_and_the_others_keep_theirs(monkeypatch, tmp_path):
    monkeypatch.setattr(record, "AUDIO", tmp_path)
    spoken = []

    def powershell(command, **_):
        listing = re.search(r"-Encoding UTF8 '([^']+)'", command[-1]).group(1)
        spoken.extend(j["t"] for j in json.loads(Path(listing).read_text(encoding="utf-8")))

    monkeypatch.setattr(record.subprocess, "run", powershell)
    rows = [_message(3, "see you"), _message(4, "bye")]
    record.clip(rows[0]).touch()
    record.speak(rows)
    assert spoken == ["bye"]
    record.clip(rows[1]).touch()
    rows[0]["text"] = "see you soon"
    record.speak(rows)
    assert spoken == ["bye", "see you soon"]


def test_whisper_is_loaded_on_one_core_and_the_others_are_given_back(monkeypatch):
    before, during = psutil.Process().cpu_affinity(), []
    monkeypatch.setenv("KMP_AFFINITY", "respect")  # and put back afterwards
    monkeypatch.setattr("component2_hate_speech_detection.src.readers.ocr.OcrEngine", SimpleNamespace)
    monkeypatch.setattr("component2_hate_speech_detection.src.readers.asr.AsrEngine",
                        lambda: SimpleNamespace(transcribe=lambda audio: during.append(
                            (psutil.Process().cpu_affinity(), os.environ["KMP_AFFINITY"]))))
    record.Reader()
    assert during == [(before[:1], "disabled")] and psutil.Process().cpu_affinity() == before
