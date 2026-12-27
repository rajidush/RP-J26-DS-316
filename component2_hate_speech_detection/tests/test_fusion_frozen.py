"""The lock on the fusion for the fair test: it must notice every change, and its numbers must stay as they are."""
import copy
import json

import numpy as np
import pytest

from component2_hate_speech_detection.fusion_model import frozen as f
from component2_hate_speech_detection.fusion_model.methods import TARGET_WORDS

LOCK = {"files": {"a.py": "1", "m.onnx": "2"}, "packages": {"numpy": "2.0"},
        "sentences": {"hello": {"C2 today": [False, "none"], "main": [False, "none", 0.1, 0.2, 0.3]}}}


def _now(**changed) -> dict:
    return {"files": dict(LOCK["files"]), "packages": dict(LOCK["packages"]), "said": copy.deepcopy(LOCK["sentences"]), **changed}


def test_nothing_changed_gives_an_empty_list():
    assert f.changes(LOCK, **_now()) == []


@pytest.mark.parametrize("changed, word", [
    ({"files": {"a.py": "1", "m.onnx": "9"}}, "m.onnx: changed"),
    ({"files": {"a.py": "missing", "m.onnx": "2"}}, "a.py: missing"),
    ({"files": {"m.onnx": "2"}}, "a.py: missing"),
    ({"packages": {"numpy": "2.1"}}, "package numpy"),
    ({"said": {"hello": {"C2 today": [True, "self_harm"], "main": [False, "none", 0.1, 0.2, 0.3]}}}, "C2 today"),
    ({"said": {"hello": {"C2 today": [False, "none"], "main": [False, "none", 0.1, 0.21, 0.3]}}}, "main"),
])
def test_every_kind_of_change_is_noticed(changed, word):
    found = f.changes(LOCK, **_now(**changed))
    assert len(found) == 1 and word in found[0]


def test_line_endings_do_not_count_but_content_does(tmp_path):
    prints = []
    for name, content in (("a.json", b'{"x": 1}\n'), ("b.json", b'{"x": 1}\r\n'), ("c.json", b'{"x": 2}\n')):
        (tmp_path / name).write_bytes(content)
        prints.append(f.fingerprint(tmp_path / name))
    assert prints[0] == prints[1] != prints[2]


def test_a_missing_file_is_noted(tmp_path):
    assert set(f.fingerprints(tmp_path).values()) == {"missing"}


def test_the_locked_numbers_and_rules_are_unchanged():
    """The engine may go on changing for the app. These files may not: the fair test depends on them."""
    lock = json.loads(f.LOCK.read_text(encoding="utf-8"))
    fixed = [path.relative_to(f.ROOT).as_posix() for path in f.VERSIONS.values()] + ["evaluation/fusion_rules.py"]
    assert lock["main"] == "text_fusion.json" and lock["reported_only"] == ["text_fusion_grooming.json", "text_fusion_without_who.json"]
    assert {name: f.fingerprint(f.ROOT / name) for name in fixed} == {name: lock["files"][name] for name in fixed}
    assert "missing" not in lock["files"].values()


def test_the_version_without_who_has_no_who_signal():
    main, without = (json.loads(f.VERSIONS[name].read_text(encoding="utf-8")) for name in (f.MAIN, "without who"))
    assert set(main["names"]) - set(without["names"]) == set(TARGET_WORDS) and "keep_today" not in main
    assert np.array(without["weights"]).size + len(without["bias"]) == 165 and np.array(main["weights"]).size + len(main["bias"]) == 183
