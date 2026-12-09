"""
check_hardneg_leakage.py — Confirm the hard-negative SAFE test set shares nothing with the
training data or with the other test sets.

HARD NEGATIVES = data/screens/urls_hardneg.txt, hardneg_pages/ (log hardneg_sources.csv,
                 review hardneg_review.csv)
compared with  TRAIN    urls_train.txt, train_pages/ (train_sources.csv)
               TEST     urls.txt, scraped_pages/ (sources.csv)
               SHOOTING urls_shooting.txt, shooting_pages/ (shooting_sources.csv)

Checks (any failure → exit code 1):
  1. URLs     no shared URL and no shared website with any of the three lists — in the
              lists AND in what was actually scraped
  2. Pages    no shared page id and no byte-identical screenshot with any of the three folders
  3. Review   every screenshot in hardneg_pages/ has exactly one review row; every kept
              screen has a valid type; every removed screen has a reason

Writes results/08_hardneg_eval/hardneg_leakage.json.

Usage
-----
    python component1_screen_monitoring/src/check_hardneg_leakage.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

try:
    from .check_shooting_leakage import _md5s, _rows, review_problems
    from .config import RESULTS_HARDNEG_EVAL, SCREENS_DIR
    from .dataset_checks import domain_overlap, read_url_list, url_overlap
except ImportError:
    from check_shooting_leakage import _md5s, _rows, review_problems
    from config import RESULTS_HARDNEG_EVAL, SCREENS_DIR
    from dataset_checks import domain_overlap, read_url_list, url_overlap

REPORT = RESULTS_HARDNEG_EVAL / "hardneg_leakage.json"

#: Hard-negative types; SKIN_TYPES are the NPDI-"difficult"-style safe pages with lots of skin.
SKIN_TYPES = ("swimwear", "beach", "sport", "health", "art", "makeup", "dance")
GUN_TYPES = ("gunshop", "gamestore", "toyblaster", "poster")
TYPES = SKIN_TYPES + GUN_TYPES

#: Other data sets: name → (url list, scrape log, screenshot folder).
OTHERS = {
    "train": ("urls_train.txt", "train_sources.csv", "train_pages"),
    "test": ("urls.txt", "sources.csv", "scraped_pages"),
    "shooting": ("urls_shooting.txt", "shooting_sources.csv", "shooting_pages"),
}


def _ok_urls(log: list[dict]) -> set[str]:
    return {r["url"] for r in log if r["status"].startswith("ok")}


def run(screens: Path = SCREENS_DIR) -> dict:
    checks: dict[str, dict] = {}

    def check(name, shared, **info):
        checks[name] = {"ok": not shared, "shared": sorted(shared)[:20], "n_shared": len(shared), **info}

    hn_urls = read_url_list(screens / "urls_hardneg.txt")
    hn_scraped = _ok_urls(_rows(screens / "hardneg_sources.csv"))
    hn_dir = screens / "hardneg_pages"
    hn_ids = {p.stem.split("_", 1)[0] for p in hn_dir.glob("*.png")}
    hn_md5 = _md5s(hn_dir)

    for name, (urls_file, log_file, folder) in OTHERS.items():
        # 1. URLs
        other = read_url_list(screens / urls_file)
        check(f"url_lists_shared_urls_with_{name}", url_overlap(hn_urls, other),
              n_hardneg=len(hn_urls), n_other=len(other))
        check(f"url_lists_shared_websites_with_{name}", domain_overlap(hn_urls, other))
        log = screens / log_file
        other_scraped = _ok_urls(_rows(log)) if log.exists() else set()
        check(f"scraped_shared_urls_with_{name}", url_overlap(hn_scraped, other_scraped))
        check(f"scraped_shared_websites_with_{name}", domain_overlap(hn_scraped, other_scraped))
        # 2. Pages
        other_dir = screens / folder
        other_ids = {p.stem.split("_", 1)[0] for p in other_dir.glob("*.png")}
        check(f"shared_page_ids_with_{name}", hn_ids & other_ids)
        other_md5 = _md5s(other_dir)
        check(f"identical_screenshots_with_{name}", {hn_md5[h] for h in set(hn_md5) & set(other_md5)})

    # 3. Review log
    review = _rows(screens / "hardneg_review.csv")
    for name, bad in review_problems(review, {p.name for p in hn_dir.glob("*.png")},
                                     types=TYPES, shots=None).items():
        check(f"review_{name}", set(bad))

    kept = [r for r in review if r["decision"] == "kept"]
    return {
        "ok": all(c["ok"] for c in checks.values()),
        "checks": checks,
        "screens": {"captured": len(review), "kept": len(kept), "removed": len(review) - len(kept),
                    "kept_by_type": dict(Counter(r["type"] for r in kept)),
                    "removed_by_type": dict(Counter(r["type"] for r in review if r["decision"] != "kept"))},
    }


def main() -> int:
    report = run()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2))
    for name, c in report["checks"].items():
        print(f"  {'ok  ' if c['ok'] else 'FAIL'} {name}" + ("" if c["ok"] else f"  {c['shared'][:5]}"))
    print(f"{'ALL CHECKS PASS' if report['ok'] else 'LEAKAGE / REVIEW PROBLEMS FOUND'} → {REPORT}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
