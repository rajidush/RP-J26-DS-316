"""Tests for src/eval_weapon_rule.py and check_weapon_boxes.pick — fake scores, no models."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from component1_screen_monitoring.src.check_weapon_boxes import pick  # noqa: E402
from component1_screen_monitoring.src.eval_weapon_rule import flag, rules, table  # noqa: E402


def test_or_rule():
    assert flag("or", 0.6, 0.0, 0.8) and flag("or", 0.1, 0.8, 0.8) and not flag("or", 0.1, 0.79, 0.8)
    assert flag("v2", 0.5, 0.0, None) and not flag("v2", 0.49, 1.0, None)
    assert flag("gun", 0.0, 0.6, 0.6) and not flag("gun", 1.0, 0.5, 0.6)
    with pytest.raises(ValueError):
        flag("and", 0, 0, 0)


def _r(set_name, v2, gun, **kw):
    return {"set": set_name, "file": kw.get("file", "f"), "type": kw.get("type", ""), "shot": kw.get("shot", ""),
            "source": kw.get("source", "web"), "clean": kw.get("clean", False), "v2": v2, "rfdetr_gun": gun}


def test_or_never_lowers_fight_recall():
    rows = [_r("violent", 0.9, 0.0, clean=True), _r("violent", 0.1, 0.9), _r("violent", 0.2, 0.1),
            _r("shooting", 0.0, 0.7, type="game", shot="aiming"), _r("hardneg", 0.0, 0.65, type="gunshop"),
            _r("safe", 0.0, 0.55, source="composite"), _r("safe", 0.6, 0.0, source="scraped")]
    t = {(x["rule"], x["t"], x["set"], x["group"]): x for x in table(rows)}
    v2_fights = t[("v2", None, "violent", "all")]["flagged"]
    for thr in (0.5, 0.6, 0.7, 0.8):
        assert t[("or", thr, "violent", "all")]["flagged"] >= v2_fights
    assert t[("or", 0.6, "violent", "all")]["flagged"] == 2 and t[("or", 0.6, "violent", "clean")]["n"] == 1
    assert t[("or", 0.6, "shooting", "game")]["rate"] == 1.0 and t[("or", 0.8, "shooting", "all")]["flagged"] == 0
    assert t[("or", 0.6, "hardneg", "guns not in use")]["flagged"] == 1
    assert t[("or", 0.6, "safe", "composite")]["flagged"] == 0 and t[("or", 0.5, "safe", "composite")]["flagged"] == 1
    assert t[("v2", None, "safe", "scraped")]["metric"] == "false_alarm_rate"
    assert len(rules()) == 1 + 2 * 4


def test_pick_keeps_source_so_same_named_files_do_not_collide():
    base = {"strategy": "full", "type": "", "rfdetr_explosive": "0"}
    preds = [dict(base, set="safe", source="scraped", file="x_1.png", rfdetr_gun="0.6"),
             dict(base, set="safe", source="composite", file="x_1.png", rfdetr_gun="0.7"),
             dict(base, set="shooting", source="web", file="s.png", rfdetr_gun="0.9")]
    got = pick(preds)
    assert ("fa_scraped", "safe", "scraped", "x_1.png", "full") in got
    assert ("fa_composite", "safe", "composite", "x_1.png", "full") in got
    assert ("gun_check", "shooting", "web", "s.png", "full") in got
