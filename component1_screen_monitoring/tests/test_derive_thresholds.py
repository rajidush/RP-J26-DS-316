"""Tests for src/derive_thresholds.py — the criteria and the website split, on fake scores."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from component1_screen_monitoring.src.derive_thresholds import (max_f1_threshold, np_threshold,  # noqa: E402
                                                               site_of, split_by_site, youden_threshold)


def test_neyman_pearson_is_lowest_threshold_within_alpha():
    neg = [i / 100 for i in range(100)]                         # 0.00 … 0.99
    assert np_threshold(neg, 0.05) == 0.95                      # 5 of 100 at ≥ 0.95
    assert np_threshold(neg, 0.01) == 0.99
    assert np_threshold([0.995] * 10, 0.01) is None             # nothing on the grid meets it
    assert np_threshold([0.0] * 10, 0.0) == 0.01


def test_max_f1_and_youden_on_separable_scores():
    pos, neg = [0.8, 0.9, 0.7], [0.1, 0.2, 0.3]
    assert max_f1_threshold(pos, neg) == 0.31                   # lowest t that drops every negative
    assert youden_threshold(pos, neg) == 0.31
    pos2, neg2 = [0.6, 0.4], [0.5]
    assert youden_threshold(pos2, neg2) == 0.51                 # J = 0.5 − 0 beats 1.0 − 1.0


def test_site_of():
    assert site_of("https://www.bbc.co.uk/news/x") == "bbc.co.uk"
    assert site_of("https://africa.espn.com/gaming") == "espn.com"
    assert site_of("https://www.canada.ca/en") == "canada.ca"


def test_split_keeps_each_site_in_one_half_and_balances_strata():
    items = [{"site": f"s{i}", "stratum": "hardneg:sport"} for i in range(10) for _ in range(2)]
    items += [{"site": "big", "stratum": "safe:scraped"}] * 4 + [{"site": "big", "stratum": "hardneg:sport"}]
    half = split_by_site(items, seed=3)
    assert set(half) == {i["site"] for i in items}
    sport = [half[i["site"]] for i in items if i["stratum"] == "hardneg:sport" and i["site"] != "big"]
    assert abs(sport.count("val") - sport.count("test")) <= 2
    assert split_by_site(items, seed=3) == half                 # fixed seed → same split
