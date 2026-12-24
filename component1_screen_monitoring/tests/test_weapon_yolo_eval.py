"""Tests for src/eval_weapon_yolo.py — rules and tables on fake scores; no models, no network."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from component1_screen_monitoring.src.eval_weapon_yolo import (  # noqa: E402
    configs,
    rule_flag,
    table,
    to_markdown,
)


def test_rules_a_b_c():
    # gun 0.6, V2 0.3: a and b fire at conf 0.5; c fires through the AND branch
    assert rule_flag("a", 0.6, 0.3, 0.5) and rule_flag("b", 0.6, 0.3, 0.5) and rule_flag("c", 0.6, 0.3, 0.5)
    # gun 0.6, V2 0.1: b needs V2 >= 0.2
    assert rule_flag("a", 0.6, 0.1, 0.5) and not rule_flag("b", 0.6, 0.1, 0.5) and not rule_flag("c", 0.6, 0.1, 0.5)
    # no gun, V2 0.7: only c (and V2 alone)
    assert not rule_flag("a", 0.0, 0.7, 0.25) and not rule_flag("b", 0.0, 0.7, 0.25)
    assert rule_flag("c", 0.0, 0.7, 0.25) and rule_flag("v2", 0.0, 0.7, 0.25)
    # conf is inclusive
    assert rule_flag("a", 0.25, 0.0, 0.25) and not rule_flag("a", 0.2499, 0.0, 0.25)
    with pytest.raises(ValueError):
        rule_flag("z", 0, 0, 0)


def _row(set_name, file, strategy="full", typ="", shot="", source="web", v2=0.0, yolo=0.0, rf=0.0, exp=0.0):
    return {"set": set_name, "file": file, "type": typ, "shot": shot, "source": source, "strategy": strategy,
            "v2": v2, "yolo_gun": yolo, "rfdetr_gun": rf, "rfdetr_explosive": exp}


def _preds():
    return [
        _row("shooting", "s1", typ="game", shot="firing", v2=0.6, yolo=0.9, rf=0.1, exp=0.8),
        _row("shooting", "s2", typ="news", shot="aiming", v2=0.3, yolo=0.3, rf=0.6),
        _row("shooting", "s3", typ="movie", shot="aiming", v2=0.0, yolo=0.0, rf=0.0),
        _row("hardneg", "h1", typ="gunshop", v2=0.1, yolo=0.8, rf=0.7),
        _row("hardneg", "h2", typ="swimwear", v2=0.6, yolo=0.0, rf=0.0),
        _row("safe", "p1", source="scraped", v2=0.0, yolo=0.4, rf=0.0),
        _row("safe", "p2", source="composite", v2=0.3, yolo=0.6, rf=0.0),
    ]


def _get(t, det, conf, rule, set_name, group="all", strategy="full"):
    return next(r for r in t if (r["detector"], r["strategy"], r["conf"], r["rule"], r["set"], r["group"])
                == (det, strategy, conf, rule, set_name, group))


def test_table_recall_and_false_alarms():
    t = table(_preds())
    assert _get(t, "yolo", 0.25, "a", "shooting")["flagged"] == 2               # s1, s2
    assert _get(t, "yolo", 0.5, "a", "shooting")["flagged"] == 1                # s1
    assert _get(t, "yolo", 0.25, "b", "shooting")["flagged"] == 2               # both have V2 >= 0.2
    assert _get(t, "rfdetr", 0.5, "c", "shooting")["flagged"] == 2              # s1 via V2, s2 via AND
    assert _get(t, "yolo", 0.5, "a", "hardneg", "guns not in use")["rate"] == 1.0
    assert _get(t, "yolo", 0.5, "b", "hardneg", "guns not in use")["flagged"] == 0   # V2 0.1 < 0.2
    assert _get(t, "V2", None, "v2", "hardneg", "swimwear+beach")["flagged"] == 1
    assert _get(t, "yolo", 0.25, "a", "safe", "scraped")["flagged"] == 1
    assert _get(t, "yolo", 0.5, "b", "safe")["flagged"] == 1                    # p2: gun 0.6, V2 0.3
    assert _get(t, "rfdetr", 0.5, "explosive", "shooting", "firing")["flagged"] == 1
    r = _get(t, "yolo", 0.25, "a", "shooting")
    assert r["metric"] == "recall" and r["ci95_low"] < r["rate"] < r["ci95_high"]
    assert _get(t, "yolo", 0.25, "a", "safe")["metric"] == "false_alarm_rate"
    assert not any(r["group"] == "dance" for r in t)                            # empty groups left out


def test_configs_cover_every_rule_once():
    c = configs()
    assert len(c) == len(set(c)) == 2 * (1 + 2 * 2 * 3 + 2)                      # strategies × (V2 + det×conf×rule + explosive×conf)


def test_markdown_has_main_table_and_explosive_section():
    preds = _preds() + [dict(r, strategy="tiles") for r in _preds()]
    models = {"yolo": {"weights": "w.pt", "parameters": 3011043, "input": "imgsz 640",
                       "ms_median": {"full": 20.0, "tiles": 90.0}}}
    md = to_markdown({"evaluated_at": "t", "device": "cpu", "table": table(preds), "models": models})
    assert "3,011,043" in md and "Explosive" in md and "guns not in use" in md
    assert "66.7% (2/3)" in md
