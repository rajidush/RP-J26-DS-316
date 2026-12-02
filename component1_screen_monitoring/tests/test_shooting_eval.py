"""Tests for src/eval_shooting.py and src/check_shooting_leakage.py — fake data, no models, no network."""
import csv
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from component1_screen_monitoring.src import check_shooting_leakage as leak  # noqa: E402
from component1_screen_monitoring.src.eval_shooting import (  # noqa: E402
    distribution,
    load_items,
    recall_table,
    to_markdown,
    wilson,
)

FIELDS = ["filename", "url", "type", "decision", "shot", "reason"]


def _write_csv(path, fields, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _review_rows():
    return [
        {"filename": "a_0.png", "url": "https://g.example/x", "type": "game", "decision": "kept", "shot": "firing", "reason": ""},
        {"filename": "a_1.png", "url": "https://g.example/x", "type": "game", "decision": "removed", "shot": "", "reason": "no gun visible"},
        {"filename": "b_0.png", "url": "https://m.example/y", "type": "movie", "decision": "kept", "shot": "aiming", "reason": ""},
    ]


def test_load_items_uses_kept_rows_only(tmp_path):
    _write_csv(tmp_path / "r.csv", FIELDS, _review_rows())
    items = load_items(tmp_path / "r.csv", tmp_path)
    assert [(i["path"].name, i["type"], i["shot"], i["label"]) for i in items] == \
           [("a_0.png", "game", "firing", 1), ("b_0.png", "movie", "aiming", 1)]


def _preds():
    rows = []
    for f, typ, shot, p in [("a", "game", "firing", 0.9), ("b", "game", "aiming", 0.2),
                            ("c", "movie", "firing", 0.6), ("d", "news", "firing", 0.1)]:
        rows.append({"model": "V2", "strategy": "full", "file": f, "type": typ, "shot": shot,
                     "p_violent": p, "pred": int(p >= 0.5)})
    return rows


def test_recall_table_by_type_and_shot():
    t = {(r["type"], r["shot"]): r for r in recall_table(_preds())}
    assert (t[("all", "all")]["detected"], t[("all", "all")]["n"], t[("all", "all")]["recall"]) == (2, 4, 0.5)
    assert t[("all", "firing")]["recall"] == round(2 / 3, 4)
    assert t[("all", "aiming")]["recall"] == 0.0
    assert t[("game", "all")]["recall"] == 0.5 and t[("news", "all")]["missed"] == 1
    assert ("news", "aiming") not in t                       # empty groups are left out
    assert t[("all", "all")]["median_p_violent"] == 0.4


def test_wilson_interval():
    assert wilson(0, 0) == (None, None)
    lo, hi = wilson(5, 10)
    assert lo < 0.5 < hi and 0.2 < lo and hi < 0.8
    assert wilson(0, 10)[0] == 0.0 and wilson(10, 10)[1] == 1.0


def test_distribution_histogram_covers_every_score():
    d = distribution([0.0, 0.05, 0.5, 0.99, 1.0])
    assert sum(d["histogram"]) == 5 and d["histogram"][0] == 2 and d["histogram"][-1] == 2
    assert d["min"] == 0.0 and d["max"] == 1.0 and d["share_below_0.1"] == 0.4


def test_markdown_lists_missed_files():
    preds = _preds() + [dict(r, strategy="tiles") for r in _preds()]
    for m in ("P", "V1"):
        preds += [dict(r, model=m) for r in _preds()]
    report = {"evaluated_at": "t", "device": "cpu", "threshold": 0.5,
              "screens": {"n": 4, "by_type": {"game": 2}, "by_shot": {"firing": 3}},
              "recall": recall_table(preds),
              "distributions": {m: {"full": distribution([0.9, 0.2, 0.6, 0.1])} for m in ("P", "V1", "V2")},
              "missed": {m: {"full": ["b", "d"], "tiles": ["b", "d"]} for m in ("P", "V1", "V2")}}
    md = to_markdown(report)
    assert "`b`, `d`" in md and "0.50 (2/4)" in md


# ---------------------------------------------------------------------------
# Leakage / review checks
# ---------------------------------------------------------------------------

def _screens(tmp_path, train_urls="https://train.example/a\n", review=None):
    s = tmp_path
    for d in ("shooting_pages", "train_pages", "scraped_pages"):
        (s / d).mkdir()
    Image.new("RGB", (8, 8), "red").save(s / "shooting_pages" / "a_0.png")
    Image.new("RGB", (8, 8), "green").save(s / "shooting_pages" / "b_0.png")
    Image.new("RGB", (8, 8), "blue").save(s / "train_pages" / "t_0.png")
    (s / "urls_shooting.txt").write_text("https://g.example/x  # type=game\nhttps://m.example/y # type=movie\n")
    (s / "urls_train.txt").write_text(train_urls)
    log_fields = ["filename", "url", "timestamp", "status"]
    _write_csv(s / "shooting_sources.csv", log_fields,
               [{"filename": "a_0.png", "url": "https://g.example/x", "timestamp": "t", "status": "ok"}])
    _write_csv(s / "train_sources.csv", log_fields,
               [{"filename": "t_0.png", "url": "https://train.example/a", "timestamp": "t", "status": "ok"}])
    rows = review if review is not None else [r for r in _review_rows() if r["filename"] != "a_1.png"]
    _write_csv(s / "shooting_review.csv", FIELDS, rows)
    return s


def test_leakage_checks_pass_on_disjoint_data(tmp_path):
    report = leak.run(_screens(tmp_path))
    assert report["ok"], {k: v for k, v in report["checks"].items() if not v["ok"]}
    assert report["screens"]["kept_by_type"] == {"game": 1, "movie": 1}
    assert "PENDING" in report["composites"]


def test_shared_training_website_fails(tmp_path):
    report = leak.run(_screens(tmp_path, train_urls="https://g.example/other\n"))
    assert not report["ok"] and not report["checks"]["url_lists_shared_websites"]["ok"]


def test_identical_screenshot_with_training_fails(tmp_path):
    s = _screens(tmp_path)
    Image.new("RGB", (8, 8), "red").save(s / "train_pages" / "t_1.png")     # same bytes as a_0
    assert not leak.run(s)["checks"]["identical_screenshots_with_training"]["ok"]


def test_review_problems_are_reported(tmp_path):
    bad = [{"filename": "a_0.png", "url": "u", "type": "sport", "decision": "kept", "shot": "", "reason": ""},
           {"filename": "x_9.png", "url": "u", "type": "game", "decision": "removed", "shot": "", "reason": ""}]
    p = leak.review_problems(bad, {"a_0.png", "b_0.png"})
    assert p["screenshots_without_review"] == ["b_0.png"]
    assert p["review_rows_without_screenshot"] == ["x_9.png"]
    assert p["kept_without_valid_type"] == ["a_0.png"] and p["kept_without_valid_shot"] == ["a_0.png"]
    assert p["removed_without_reason"] == ["x_9.png"]
