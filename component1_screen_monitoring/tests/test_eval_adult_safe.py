"""Tests for src/eval_adult_safe.py — fake detector, plain generated images, no model download."""
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from component1_screen_monitoring.src.eval_adult_safe import (  # noqa: E402
    safe_screens,
    score_images,
    summarise,
)


def _make_screens(root: Path) -> None:
    for sub, n in [("scraped_pages", 2), ("composite/violence", 3), ("composite/non_violence", 2)]:
        d = root / sub
        d.mkdir(parents=True)
        for i in range(n):
            Image.new("RGB", (32, 20), (i * 40, 80, 120)).save(d / f"img_{i}.png")


def test_only_safe_screens_are_used(tmp_path):
    _make_screens(tmp_path)
    items = safe_screens(tmp_path)
    assert len(items) == 4 and all(i["label"] == 0 for i in items)
    assert not any("composite/violence" in Path(i["path"]).as_posix() for i in items)


class FakeScorer:
    def __init__(self, probs):
        self.probs, self.calls = iter(probs), 0

    def score(self, image):
        self.calls += 1
        return next(self.probs), 10.0 + self.calls


def test_scores_with_untimed_warm_up_and_summarises(tmp_path):
    _make_screens(tmp_path)
    items = safe_screens(tmp_path)                      # 2 scraped, then 2 composite
    det = FakeScorer([0.99, 0.1, 0.6, 0.85, 0.2])       # first value = warm-up, discarded
    rows = score_images(det, items, tmp_path, progress=False)
    assert det.calls == 5 and [r["p_nsfw"] for r in rows] == [0.1, 0.6, 0.85, 0.2]
    assert rows[0]["file"].startswith("scraped_pages/") and rows[2]["source"] == "composite"

    summary = {(s["threshold"], s["source"]): s for s in summarise(rows, (0.5, 0.8), "m")}
    assert summary[(0.5, "all")]["false_alarms"] == 2 and summary[(0.5, "all")]["false_alarm_rate"] == 0.5
    assert summary[(0.8, "all")]["false_alarms"] == 1 and summary[(0.8, "all")]["safe_screens"] == 4
    assert summary[(0.8, "scraped")]["false_alarms"] == 0
    assert summary[(0.8, "composite")]["false_alarms"] == 1
    assert summary[(0.5, "all")]["mean_ms_per_check"] == 13.5     # 12, 13, 14, 15
    assert summary[(0.5, "all")]["max_p_nsfw"] == 0.85
