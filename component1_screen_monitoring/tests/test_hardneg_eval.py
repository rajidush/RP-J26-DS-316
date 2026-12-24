"""Tests for src/eval_hardneg.py and src/check_hardneg_leakage.py — fake data, no models, no network."""
import csv
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from component1_screen_monitoring.src import check_hardneg_leakage as leak  # noqa: E402
from component1_screen_monitoring.src.eval_hardneg import (  # noqa: E402
    false_alarm_table,
    load_items,
    to_markdown,
)
from component1_screen_monitoring.src.eval_shooting import distribution  # noqa: E402

FIELDS = ["filename", "url", "type", "decision", "reason"]
LOG = ["filename", "url", "timestamp", "status"]


def _write_csv(path, fields, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _review():
    return [
        {"filename": "s_0.png", "url": "https://swim.example/", "type": "swimwear", "decision": "kept", "reason": ""},
        {"filename": "s_1.png", "url": "https://swim.example/", "type": "swimwear", "decision": "removed",
         "reason": "cookie wall covers the page"},
        {"filename": "g_0.png", "url": "https://gun.example/", "type": "gunshop", "decision": "kept", "reason": ""},
    ]


def test_load_items_kept_rows_are_safe(tmp_path):
    _write_csv(tmp_path / "r.csv", FIELDS, _review())
    items = load_items(tmp_path / "r.csv", tmp_path)
    assert [(i["path"].name, i["type"], i["label"]) for i in items] == [("s_0.png", "swimwear", 0),
                                                                       ("g_0.png", "gunshop", 0)]


def _preds():
    rows = []
    for f, typ, p in [("a", "swimwear", 0.9), ("b", "beach", 0.1), ("c", "art", 0.6), ("d", "gunshop", 0.85)]:
        rows.append({"detector": "V2 full", "file": f, "type": typ, "score": p})
        rows.append({"detector": "adult", "file": f, "type": typ, "score": 1 - p})
    return rows


def test_false_alarm_table_groups_and_thresholds():
    t = {(r["detector"], r["threshold"], r["group"]): r
         for r in false_alarm_table(_preds(), {"V2 full": (0.5,), "adult": (0.5, 0.8)})}
    assert t[("V2 full", 0.5, "all")]["false_alarms"] == 3
    sb = t[("V2 full", 0.5, "swimwear+beach")]
    assert (sb["n"], sb["false_alarms"], sb["false_alarm_rate"]) == (2, 1, 0.5)
    assert t[("V2 full", 0.5, "other skin")]["false_alarms"] == 1          # art
    assert t[("V2 full", 0.5, "guns not in use")]["false_alarms"] == 1     # gunshop
    assert t[("adult", 0.5, "all")]["false_alarms"] == 1                    # beach 0.9
    assert t[("adult", 0.8, "swimwear+beach")]["false_alarms"] == 1
    assert ("V2 full", 0.5, "dance") not in t                              # empty types left out
    lo, hi = t[("V2 full", 0.5, "all")]["ci95_low"], t[("V2 full", 0.5, "all")]["ci95_high"]
    assert lo < 0.75 < hi


def test_markdown_reports_swimwear_beach_separately():
    thr = {"V2 full": (0.5,), "adult": (0.5, 0.8)}
    table = false_alarm_table(_preds(), thr)
    report = {"evaluated_at": "t", "device": "cpu", "adult": "fake", "thresholds": thr,
              "screens": {"n": 4, "by_type": {"swimwear": 1}}, "table": table,
              "distributions": {d: distribution([r["score"] for r in _preds() if r["detector"] == d])
                                for d in thr},
              "flagged": {"V2 full": {"0.5": ["a", "c", "d"]}}}
    md = to_markdown(report)
    assert "swimwear+beach" in md and "50.0% (1/2)" in md and "`a`, `c`, `d`" in md


def _screens(tmp_path, hardneg_url="https://swim.example/"):
    s = tmp_path
    for d in ("hardneg_pages", "train_pages", "scraped_pages", "shooting_pages"):
        (s / d).mkdir()
    Image.new("RGB", (8, 8), "red").save(s / "hardneg_pages" / "s_0.png")
    Image.new("RGB", (8, 8), "pink").save(s / "hardneg_pages" / "s_1.png")
    Image.new("RGB", (8, 8), "navy").save(s / "hardneg_pages" / "g_0.png")
    Image.new("RGB", (8, 8), "blue").save(s / "train_pages" / "t_0.png")
    (s / "urls_hardneg.txt").write_text(f"{hardneg_url} # type=swimwear\nhttps://gun.example/ # type=gunshop\n")
    (s / "urls_train.txt").write_text("https://train.example/a\n")
    (s / "urls.txt").write_text("https://test.example/a\n")
    (s / "urls_shooting.txt").write_text("https://shoot.example/a  # type=game\n")
    _write_csv(s / "hardneg_sources.csv", LOG, [{"filename": "s_0.png", "url": hardneg_url,
                                                  "timestamp": "t", "status": "ok"}])
    for log in ("train_sources.csv", "sources.csv", "shooting_sources.csv"):
        _write_csv(s / log, LOG, [])
    _write_csv(s / "hardneg_review.csv", FIELDS, _review())
    return s


def test_hardneg_leakage_passes_on_disjoint_data(tmp_path):
    report = leak.run(_screens(tmp_path))
    assert report["ok"], {k: v for k, v in report["checks"].items() if not v["ok"]}
    assert report["screens"]["kept_by_type"] == {"swimwear": 1, "gunshop": 1}


def test_hardneg_shared_website_with_shooting_list_fails(tmp_path):
    report = leak.run(_screens(tmp_path, hardneg_url="https://shoot.example/other"))
    assert not report["checks"]["url_lists_shared_websites_with_shooting"]["ok"]


def test_hardneg_identical_screenshot_with_test_pages_fails(tmp_path):
    s = _screens(tmp_path)
    Image.new("RGB", (8, 8), "red").save(s / "scraped_pages" / "x_0.png")     # same bytes as s_0
    assert not leak.run(s)["checks"]["identical_screenshots_with_test"]["ok"]


def test_hardneg_review_rejects_unknown_type_and_needs_no_shot(tmp_path):
    bad = [{"filename": "s_0.png", "url": "u", "type": "lingerie", "decision": "kept", "shot": "", "reason": ""}]
    p = leak.review_problems(bad, {"s_0.png"}, types=leak.TYPES, shots=None)
    assert p["kept_without_valid_type"] == ["s_0.png"] and "kept_without_valid_shot" not in p
