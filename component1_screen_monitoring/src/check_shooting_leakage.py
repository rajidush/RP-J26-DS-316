"""
check_shooting_leakage.py — Confirm the shooting TEST set shares nothing with the training data.

SHOOTING TEST = data/screens/urls_shooting.txt, shooting_pages/ (log shooting_sources.csv,
                review shooting_review.csv)
TRAIN         = data/screens/urls_train.txt, train_pages/ (train_sources.csv)

Same kinds of checks as check_leakage.py (any failure → exit code 1):
  1. URLs     no shared URL and no shared website with the training list — in the lists
              AND in what was actually scraped (shooting_sources.csv vs train_sources.csv)
  2. Pages    no shared page id and no byte-identical screenshot with train_pages/
              (and, for information, none identical to the original test pages either)
  3. Review   every screenshot in shooting_pages/ has exactly one review row; every
              kept screen has a type (game/movie/news) and a shot tag (firing/aiming);
              every removed screen has a reason
  4. Composites (XD-Violence shooting frames): PENDING — videos not downloaded yet

Writes results/07_shooting_eval/shooting_leakage.json.

The shooting set is TEST ONLY (approved exception, see data/screens/README.md): future
training data must exclude these URLs and websites — the reverse direction of check 1.

Usage
-----
    python component1_screen_monitoring/src/check_shooting_leakage.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

try:
    from .config import RESULTS_SHOOTING_EVAL, SCREENS_DIR
    from .dataset_checks import domain_overlap, read_url_list, url_overlap
except ImportError:
    from config import RESULTS_SHOOTING_EVAL, SCREENS_DIR
    from dataset_checks import domain_overlap, read_url_list, url_overlap

REPORT = RESULTS_SHOOTING_EVAL / "shooting_leakage.json"
TYPES = ("game", "movie", "news")
SHOTS = ("firing", "aiming")


def _rows(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _md5s(folder: Path) -> dict[str, str]:
    return {hashlib.md5(p.read_bytes()).hexdigest(): p.name for p in sorted(folder.glob("*.png"))}


def review_problems(review: list[dict], files: set[str], types=TYPES,
                    shots=SHOTS) -> dict[str, list]:
    """Problems with a review CSV against the screenshots on disk (shots=None: no shot tag)."""
    names = [r["filename"] for r in review]
    dup = sorted(n for n, c in Counter(names).items() if c > 1)
    kept = [r for r in review if r["decision"] == "kept"]
    removed = [r for r in review if r["decision"] == "removed"]
    return {
        "screenshots_without_review": sorted(files - set(names)),
        "review_rows_without_screenshot": sorted(set(names) - files),
        "duplicate_review_rows": dup,
        "bad_decision": sorted(r["filename"] for r in review if r["decision"] not in ("kept", "removed")),
        "kept_without_valid_type": sorted(r["filename"] for r in kept if r["type"] not in types),
        **({} if shots is None else
           {"kept_without_valid_shot": sorted(r["filename"] for r in kept if r["shot"] not in shots)}),
        "removed_without_reason": sorted(r["filename"] for r in removed if not r["reason"].strip()),
    }


def run(screens: Path = SCREENS_DIR) -> dict:
    checks: dict[str, dict] = {}

    def check(name, shared, **info):
        checks[name] = {"ok": not shared, "shared": sorted(shared)[:20], "n_shared": len(shared), **info}

    # 1. URLs ---------------------------------------------------------------
    sh_urls, tr_urls = read_url_list(screens / "urls_shooting.txt"), read_url_list(screens / "urls_train.txt")
    check("url_lists_shared_urls", url_overlap(sh_urls, tr_urls), n_shooting=len(sh_urls), n_train=len(tr_urls))
    check("url_lists_shared_websites", domain_overlap(sh_urls, tr_urls))
    sh_log, tr_log = _rows(screens / "shooting_sources.csv"), _rows(screens / "train_sources.csv")
    sh_scraped = {r["url"] for r in sh_log if r["status"].startswith("ok")}
    tr_scraped = {r["url"] for r in tr_log if r["status"].startswith("ok")}
    check("scraped_shared_urls", url_overlap(sh_scraped, tr_scraped), n_shooting_scraped=len(sh_scraped))
    check("scraped_shared_websites", domain_overlap(sh_scraped, tr_scraped))

    # 2. Pages --------------------------------------------------------------
    sh_dir = screens / "shooting_pages"
    sh_ids = {p.stem.split("_", 1)[0] for p in sh_dir.glob("*.png")}
    tr_ids = {p.stem.split("_", 1)[0] for p in (screens / "train_pages").glob("*.png")}
    check("shared_page_ids_with_training", sh_ids & tr_ids, n_shooting_pages=len(sh_ids))
    sh_md5 = _md5s(sh_dir)
    tr_md5, te_md5 = _md5s(screens / "train_pages"), _md5s(screens / "scraped_pages")
    check("identical_screenshots_with_training", {sh_md5[h] for h in set(sh_md5) & set(tr_md5)})
    check("identical_screenshots_with_test_pages", {sh_md5[h] for h in set(sh_md5) & set(te_md5)})

    # 3. Review log -----------------------------------------------------------
    review = _rows(screens / "shooting_review.csv")
    for name, bad in review_problems(review, {p.name for p in sh_dir.glob("*.png")}).items():
        check(f"review_{name}", set(bad))

    kept = [r for r in review if r["decision"] == "kept"]
    return {
        "ok": all(c["ok"] for c in checks.values()),
        "checks": checks,
        "screens": {"captured": len(review), "kept": len(kept), "removed": len(review) - len(kept),
                    "kept_by_type": dict(Counter(r["type"] for r in kept)),
                    "kept_by_shot": dict(Counter(r["shot"] for r in kept))},
        "composites": "PENDING — XD-Violence shooting (B2) test videos not downloaded yet; "
                      "frame-level checks (shared videos / frames) will be added with them",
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
