"""Tests for src/eval_weapon_person.py and src/eval_live_rule_hardneg.py — fake boxes / scores, no models."""
import io
import pickle
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from component1_screen_monitoring.src.eval_live_rule_hardneg import live_action, per_type  # noqa: E402
from component1_screen_monitoring.src.eval_weapon_person import (centre_in, flag, gated_gun, iou,  # noqa: E402
                                                                overlaps, pickle_imports, rules, table)


def test_overlap_counts_touching_but_not_apart():
    assert overlaps((0, 0, 10, 10), (5, 5, 20, 20))
    assert overlaps((0, 0, 10, 10), (10, 0, 20, 10))            # touching edge
    assert not overlaps((0, 0, 10, 10), (11, 0, 20, 10))
    assert iou((0, 0, 10, 10), (10, 0, 20, 10)) == 0.0 and iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0


def test_centre_in_expanded_person_box():
    person = (100, 100, 200, 300)                               # 100 wide, 200 tall
    gun = (205, 150, 215, 160)                                  # centre x 210: outside, but within +10 %
    assert not centre_in(gun, person, 0.0) and centre_in(gun, person, 0.10)
    assert not centre_in((240, 150, 260, 160), person, 0.25)    # centre x 250 > 200 + 25


def test_gated_gun_uses_only_confident_persons_near_the_gun():
    guns = [[0.9, 0, 0, 10, 10], [0.6, 100, 100, 110, 110]]
    persons = [[0.8, 95, 95, 150, 150], [0.2, 0, 0, 20, 20]]
    assert gated_gun(guns, persons, "overlap", 0.3) == 0.6       # the 0.9 gun's person is below 0.3
    assert gated_gun(guns, persons, "overlap", 0.1) == 0.9
    assert gated_gun(guns, [], "centre", 0.3, 0.25) == 0.0
    with pytest.raises(ValueError):
        gated_gun(guns, persons, "near", 0.3)


def _row(set_name, v2, guns, persons, **kw):
    return {"set": set_name, "file": kw.get("file", "f"), "type": kw.get("type", ""), "shot": kw.get("shot", ""),
            "source": kw.get("source", "web"), "v2": v2, "guns": guns, "persons": persons}


def test_gate_only_removes_lone_gun_flags():
    held = _row("shooting", 0.1, [[0.8, 0, 0, 10, 10]], [[0.9, 5, 5, 50, 50]], type="game", shot="aiming")
    shelf = _row("hardneg", 0.1, [[0.8, 0, 0, 10, 10]], [], type="gunshop")
    fight = _row("safe", 0.9, [], [], source="composite")
    cur = next(r for r in rules() if r["rule"] == "current")
    gate = next(r for r in rules() if r["rule"] == "person" and r["with_v2"] and r["gating"] == "overlap"
                and r["person_conf"] == 0.3 and r["t"] == 0.7)
    assert flag(cur, held) and flag(gate, held)
    assert flag(cur, shelf) and not flag(gate, shelf)
    assert flag(gate, fight)                                    # V2 still fires on its own
    t = {(x["name"], x["set"], x["group"]): x for x in table([held, shelf, fight])}
    assert any(k[1:] == ("hardneg", "guns not in use") for k in t)


def test_pickle_scan_lists_imports(tmp_path):
    from collections import OrderedDict
    path = tmp_path / "ck.pth"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("ck/data.pkl", pickle.dumps(OrderedDict(a=1), protocol=2))
    assert pickle_imports(path) == {"collections.OrderedDict"}


def test_live_action_follows_pipeline_policy():
    assert live_action(0.1, 0.0, 0.0)[0] == "none"
    assert live_action(0.1, 0.0, 0.95) == ("blur", "gun", "weapon")     # weapon-only never blocks
    assert live_action(0.96, 0.0, 0.0)[0] == "block"                    # violence ≥ 0.95
    assert live_action(0.9, 0.0, 0.0)[0] == "blur"
    assert live_action(0.1, 0.5, 0.0)[0] == "block"                     # adult blocks at ≥ 0.50
    assert live_action(0.1, 0.49, 0.0)[0] == "none"
    assert live_action(0.96, 0.0, 0.95)[:2] == ("block", "V2+gun")       # stronger response wins


def test_per_type_counts():
    rows = [{"type": "gunshop", "action": "blur", "fired": "gun"}, {"type": "gunshop", "action": "none", "fired": ""},
            {"type": "beach", "action": "block", "fired": "V2"}]
    t = {r["type"]: r for r in per_type(rows, ("gunshop", "beach", "makeup"))}
    assert "makeup" not in t
    assert (t["gunshop"]["n"], t["gunshop"]["any"], t["gunshop"]["by_gun"]) == (2, 1, 1)
    assert (t["all"]["blur"], t["all"]["block"]) == (1, 1)
