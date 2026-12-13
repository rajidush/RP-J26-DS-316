"""
eval_adult_safe.py — False-alarm rate of the adult content model on SAFE screens.

Runs AdultContentDetector (config.ADULT_MODEL_ID, Falconsai/nsfw_image_detection)
on the whole screen of every SAFE image in the frozen screen test set, i.e. the
312 safe screens of the 520-screen set used in results/05_model_comparison/:

    scraped_pages/*.png            104 web page screenshots
    composite/non_violence/*.png   208 composites (non-violent RLVS frame in a page)

The violent composites are skipped, and so are any recorded/ screens (none in
the frozen set). The test set has no adult images, and this script never
downloads, scrapes or adds any. Every safe screen should score below the
threshold, so each flagged screen is a false alarm.

Reports, at each threshold (default 0.5 and 0.8 = config.ADULT_BLOCK_THRESHOLD):
false alarms / 312, and the false-alarm rate, overall and per source; plus
ms per check (preprocess + forward, one warm-up excluded), mean and median.

Writes to results/06_adult_false_alarms/ (existing files are not overwritten
without --overwrite):

    adult_false_alarms.csv               one row per threshold × source (all / scraped / composite)
    adult_false_alarms_predictions.csv   one row per image: p_nsfw, flags, ms
    adult_false_alarms.json              run details (model, device, machine, date, command)

Usage
-----
    python component1_screen_monitoring/src/eval_adult_safe.py
    python component1_screen_monitoring/src/eval_adult_safe.py --limit 20 --out-dir /tmp/quick   # quick check
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from component1_screen_monitoring.src.config import (ADULT_BLOCK_THRESHOLD, ADULT_MODEL_ID,
                                                    COMPONENT_ROOT, RESULTS_ADULT_FALSE_ALARMS,
                                                    SCREENS_DIR)
from component1_screen_monitoring.src.eval_screens import collect_dataset

THRESHOLDS = (0.5, ADULT_BLOCK_THRESHOLD)
STEM = "adult_false_alarms"
OUTPUT_SUFFIXES = (".csv", "_predictions.csv", ".json")


def safe_screens(root: Path = SCREENS_DIR) -> list[dict]:
    """Every SAFE (label 0) image of the screen test set: dicts with path, source, label."""
    return [item for item in collect_dataset(root) if item["label"] == 0]


def score_images(detector, items: list[dict], root: Path = SCREENS_DIR,
                 progress: bool = True) -> list[dict]:
    """P(nsfw) and ms for each image (in memory only). One warm-up call first, not timed."""
    if items:
        with Image.open(items[0]["path"]) as im:
            detector.score(im)
    rows = []
    for i, item in enumerate(items, 1):
        with Image.open(item["path"]) as im:
            p, ms = detector.score(im)
        rows.append({"file": Path(item["path"]).relative_to(root).as_posix(),
                     "source": item["source"], "label": item["label"],
                     "p_nsfw": round(p, 4), "inference_ms": round(ms, 1)})
        if progress and (i % 50 == 0 or i == len(items)):
            print(f"  {i}/{len(items)}", flush=True)
    return rows


def summarise(rows: list[dict], thresholds=THRESHOLDS, model: str = ADULT_MODEL_ID) -> list[dict]:
    """One row per threshold × source ("all" first): false alarms, rate, ms per check."""
    out = []
    for thr in thresholds:
        for source in ["all"] + sorted({r["source"] for r in rows}):
            sel = [r for r in rows if source == "all" or r["source"] == source]
            if not sel:
                continue
            fa = sum(r["p_nsfw"] >= thr for r in sel)
            ms = [r["inference_ms"] for r in sel]
            out.append({"model": model, "threshold": thr, "source": source,
                        "safe_screens": len(sel), "false_alarms": fa,
                        "false_alarm_rate": round(fa / len(sel), 4),
                        "max_p_nsfw": max(r["p_nsfw"] for r in sel),
                        "mean_ms_per_check": round(statistics.mean(ms), 1),
                        "median_ms_per_check": round(statistics.median(ms), 1)})
    return out


def _write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Adult content model: false alarms on safe screens")
    ap.add_argument("--root", type=Path, default=SCREENS_DIR)
    ap.add_argument("--model-id", default=ADULT_MODEL_ID)
    ap.add_argument("--thresholds", type=float, nargs="+", default=list(THRESHOLDS))
    ap.add_argument("--device", default=None, help="cpu / mps / cuda (default: auto)")
    ap.add_argument("--limit", type=int, default=None, help="first N safe screens only (quick check)")
    ap.add_argument("--out-dir", type=Path, default=RESULTS_ADULT_FALSE_ALARMS)
    ap.add_argument("--overwrite", action="store_true", help="replace existing output files")
    args = ap.parse_args()

    paths = {s: args.out_dir / f"{STEM}{s}" for s in OUTPUT_SUFFIXES}
    existing = [p for p in paths.values() if p.exists()]
    if existing and not args.overwrite:
        sys.exit(f"{existing[0]} already exists — pass --overwrite, or choose --out-dir.")

    items = safe_screens(args.root)
    if not items:
        sys.exit(f"No safe screens under {args.root} — see data/screens/README.md to rebuild them.")
    if args.limit:
        items = items[:args.limit]

    from component1_screen_monitoring.src.adult_detector import AdultContentDetector
    from component1_screen_monitoring.src.run_monitor import _machine_name

    detector = AdultContentDetector(args.model_id, device=args.device)
    counts = {s: sum(i["source"] == s for i in items) for s in sorted({i["source"] for i in items})}
    print(f"[{detector.model_id}] labels {detector.labels} · scoring {len(items)} safe screens "
          f"{counts} on {detector.device} …", flush=True)
    rows = score_images(detector, items, args.root)
    summary = summarise(rows, args.thresholds, detector.model_id)

    preds = [{"model": detector.model_id, **r,
              **{f"pred@{t:g}": int(r["p_nsfw"] >= t) for t in args.thresholds}} for r in rows]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(paths[".csv"], summary)
    _write_csv(paths["_predictions.csv"], preds)
    paths[".json"].write_text(json.dumps({
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "command": "python component1_screen_monitoring/src/eval_adult_safe.py"
                   + (f" --limit {args.limit}" if args.limit else ""),
        "model": detector.model_id, "labels": detector.labels, "score": "P(nsfw), whole screen",
        "device": detector.device, "machine": _machine_name(),
        "data": "SAFE screens of the frozen screen test set (label 0): data/screens/scraped_pages + "
                "composite/non_violence; no adult images exist in or were added to it",
        "safe_screens": len(rows), "per_source": counts,
        "timing": "ms per check = preprocess + forward for one screen; one warm-up call excluded",
        "summary": summary,
    }, indent=2))

    print(f"\n{'threshold':>9}  {'source':<10} {'false alarms':>13}  {'rate':>7}  {'ms/check (mean)':>15}")
    for s in summary:
        print(f"{s['threshold']:>9}  {s['source']:<10} {s['false_alarms']:>6} / {s['safe_screens']:<4}"
              f"  {s['false_alarm_rate']:>7.2%}  {s['mean_ms_per_check']:>15.1f}")
    for p in paths.values():
        try:
            shown = p.resolve().relative_to(COMPONENT_ROOT.parent)
        except ValueError:
            shown = p
        print(f"Saved → {shown}")


if __name__ == "__main__":
    main()
