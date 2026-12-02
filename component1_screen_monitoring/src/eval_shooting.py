"""
eval_shooting.py — How well do P, V1 and V2 detect SHOOTING on screen?

Runs the violence models on every KEPT screen of the shooting TEST set
(data/screens/shooting_pages/, kept rows of shooting_review.csv). Every screen shows
shooting, so this measures RECALL only (false alarms of the same models on the 312
safe screens are in results/05_model_comparison/).

    P  = models/violence-vit-pretrained-hf   (config.PRETRAINED_MODEL_DIR)
    V1 = models/violence-vit-screen-ft-v1    (config.RLVS_FT_V1_MODEL_DIR)
    V2 = models/violence-vit-screen-ft-v2    (config.MODEL_DIR, deployed)

Both strategies, exactly as eval_screens.py ("full" = whole screen, "tiles" = whole
screen + 2×2 tiles + centre; same ViolenceDetector.predict_regions), at
config.THRESHOLD (0.5).

Reports recall per model × strategy × type (game / movie / news) × shot (firing /
aiming, and both), with a 95 % Wilson interval (the groups are small), the P(violent)
distribution (quantiles + histogram) per model × strategy, and the missed files.

Writes to results/07_shooting_eval/ (no overwrite without --overwrite):

    shooting_eval.csv               recall table (one row per model × strategy × type × shot)
    shooting_eval_predictions.csv   one row per screen × model × strategy
    shooting_eval.json              run details, recall table, score distributions, missed files
    shooting_eval.md                short report

The XD-Violence shooting composites are PENDING (videos not downloaded); this run is
plain screenshots only.

Usage
-----
    python component1_screen_monitoring/src/eval_shooting.py
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from component1_screen_monitoring.src.config import (COMPONENT_ROOT, MODEL_DIR, PRETRAINED_MODEL_DIR,
                                                    RESULTS_SHOOTING_EVAL, RLVS_FT_V1_MODEL_DIR,
                                                    SCREENS_DIR, THRESHOLD)
from component1_screen_monitoring.src.eval_screens import STRATEGIES, evaluate

MODELS = {"P": PRETRAINED_MODEL_DIR, "V1": RLVS_FT_V1_MODEL_DIR, "V2": MODEL_DIR}
TYPES = ("game", "movie", "news")
SHOTS = ("firing", "aiming")
REVIEW_CSV = SCREENS_DIR / "shooting_review.csv"
PAGES_DIR = SCREENS_DIR / "shooting_pages"
STEM = "shooting_eval"
OUTPUT_SUFFIXES = (".csv", "_predictions.csv", ".json", ".md")
HIST_BINS = [i / 10 for i in range(11)]


def load_items(review_csv: Path = REVIEW_CSV, pages: Path = PAGES_DIR) -> list[dict]:
    """Kept screens: dicts with path, source (= type), label 1, type, shot."""
    with open(review_csv, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["decision"] == "kept"]
    return [{"path": pages / r["filename"], "source": r["type"], "label": 1,
             "type": r["type"], "shot": r["shot"]} for r in rows]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    """95 % Wilson score interval for k / n."""
    if not n:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)


def recall_table(preds: list[dict]) -> list[dict]:
    """One row per model × strategy × type (all + each) × shot (all + each)."""
    out = []
    for model in dict.fromkeys(r["model"] for r in preds):
        for strategy in dict.fromkeys(r["strategy"] for r in preds):
            for typ in ("all",) + TYPES:
                for shot in ("all",) + SHOTS:
                    sel = [r for r in preds if r["model"] == model and r["strategy"] == strategy
                           and typ in ("all", r["type"]) and shot in ("all", r["shot"])]
                    if not sel:
                        continue
                    k = sum(r["pred"] for r in sel)
                    lo, hi = wilson(k, len(sel))
                    out.append({"model": model, "strategy": strategy, "type": typ, "shot": shot,
                                "n": len(sel), "detected": k, "missed": len(sel) - k,
                                "recall": round(k / len(sel), 4), "recall_ci95_low": lo,
                                "recall_ci95_high": hi,
                                "median_p_violent": round(statistics.median(r["p_violent"] for r in sel), 4)})
    return out


def distribution(ps: list[float]) -> dict:
    """Quantiles and a 10-bin histogram of P(violent)."""
    qs = statistics.quantiles(ps, n=20, method="inclusive") if len(ps) > 1 else [ps[0]] * 19
    hist = [sum(lo <= p < hi or (hi == 1.0 and p == 1.0) for p in ps)
            for lo, hi in zip(HIST_BINS, HIST_BINS[1:])]
    return {"n": len(ps), "min": round(min(ps), 4), "p10": round(qs[1], 4), "p25": round(qs[4], 4),
            "median": round(statistics.median(ps), 4), "p75": round(qs[14], 4),
            "p90": round(qs[17], 4), "max": round(max(ps), 4), "mean": round(statistics.mean(ps), 4),
            "share_below_0.1": round(sum(p < 0.1 for p in ps) / len(ps), 4),
            "histogram_bins": [f"{lo:.1f}-{hi:.1f}" for lo, hi in zip(HIST_BINS, HIST_BINS[1:])],
            "histogram": hist}


def _pct(x) -> str:
    return "—" if x is None else f"{x:.1%}"


def to_markdown(report: dict) -> str:
    table = report["recall"]

    def cell(model, strategy, typ="all", shot="all"):
        r = next((t for t in table if (t["model"], t["strategy"], t["type"], t["shot"])
                  == (model, strategy, typ, shot)), None)
        return "—" if r is None else f"{r['recall']:.2f} ({r['detected']}/{r['n']})"

    n = report["screens"]
    lines = [
        "# Shooting test set — recall of P, V1, V2",
        "",
        f"Generated {report['evaluated_at']} by `src/eval_shooting.py` · device {report['device']} · "
        f"threshold {report['threshold']}.",
        "",
        f"**Data.** {n['n']} plain screenshots of web pages showing shooting "
        f"({', '.join(f'{k} {v}' for k, v in n['by_type'].items())}; "
        f"{', '.join(f'{k} {v}' for k, v in n['by_shot'].items())}), from "
        "`data/screens/urls_shooting.txt` (TEST ONLY — approved exception, never for training). "
        "Every screen shows shooting, so only **recall** is measured; false alarms of the same "
        "models on the 312 safe screens are in `results/05_model_comparison/`. XD-Violence shooting "
        "composites: **pending** (videos not downloaded).",
        "",
        "## Recall at 0.5 — all screens",
        "",
        "| model | whole screen (full) | tiles |",
        "|---|---|---|",
    ]
    for m in MODELS:
        lines.append(f"| {m} | {cell(m, 'full')} | {cell(m, 'tiles')} |")
    lines += ["", "## Recall by type and shot (whole screen / tiles)", "",
              "| model | " + " | ".join(f"{t}" for t in TYPES) + " | firing | aiming |",
              "|---|" + "---|" * (len(TYPES) + 2)]
    for m in MODELS:
        cells = [f"{cell(m, 'full', t)} / {cell(m, 'tiles', t)}" for t in TYPES]
        cells += [f"{cell(m, 'full', shot=s)} / {cell(m, 'tiles', shot=s)}" for s in SHOTS]
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    lines += ["", "Full type × shot breakdown with 95 % Wilson intervals: `shooting_eval.csv`.", "",
              "## P(violent) distribution (whole screen)", "",
              "| model | median | p75 | p90 | max | share < 0.1 |", "|---|---|---|---|---|---|"]
    for m in MODELS:
        d = report["distributions"][m]["full"]
        lines.append(f"| {m} | {d['median']:.3f} | {d['p75']:.3f} | {d['p90']:.3f} | {d['max']:.3f} | "
                     f"{_pct(d['share_below_0.1'])} |")
    v2 = report["missed"]["V2"]
    lines += ["", f"## Missed by the deployed model (V2)", "",
              f"- whole screen: {len(v2['full'])} of {n['n']}",
              f"- tiles: {len(v2['tiles'])} of {n['n']}",
              "", "File names (whole screen): " + (", ".join(f"`{f}`" for f in v2["full"]) or "none"),
              "", "All missed files per model × strategy: `shooting_eval.json` → `missed`.", "",
              "## Caveats", "",
              f"- Small set ({n['n']} screens); per-type groups are smaller still — see the intervals in the CSV.",
              "- Sources are web pages (game stores and reviews, film articles, military training news); "
              "a shooting video playing in a player is not covered until the XD-Violence composites are built.",
              "- Labels (kept / firing / aiming) come from a manual review of each screenshot "
              "(`data/screens/shooting_review.csv`).", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Shooting TEST set: recall of P, V1, V2")
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    ap.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    ap.add_argument("--device", default=None, help="cpu / mps / cuda (default: auto)")
    ap.add_argument("--out-dir", type=Path, default=RESULTS_SHOOTING_EVAL)
    ap.add_argument("--overwrite", action="store_true", help="replace existing output files")
    args = ap.parse_args()

    paths = {s: args.out_dir / f"{STEM}{s}" for s in OUTPUT_SUFFIXES}
    existing = [p for p in paths.values() if p.exists()]
    if existing and not args.overwrite:
        sys.exit(f"{existing[0]} already exists — pass --overwrite, or choose --out-dir.")
    items = load_items()
    if not items:
        sys.exit(f"No kept screens in {REVIEW_CSV}.")

    from component1_screen_monitoring.src.detector import ViolenceDetector

    by = {r["path"]: r for r in items}
    preds, device = [], None
    for m in args.models:
        det = ViolenceDetector(MODELS[m], threshold=args.threshold, device=args.device)
        device = det.device
        print(f"[{m}] {MODELS[m].name}: {len(items)} shooting screens on {det.device} …", flush=True)
        _, rows = evaluate(det, items, STRATEGIES)
        for r in rows:
            it = by[Path(r["file"])]
            preds.append({"model": m, "model_dir": MODELS[m].name, "file": it["path"].name,
                          "type": it["type"], "shot": it["shot"], "strategy": r["strategy"],
                          "p_violent": r["p_violent"], "pred": r["pred"], "region": r["region"],
                          "n_crops": r["n_crops"], "inference_ms": r["inference_ms"]})

    table = recall_table(preds)
    dists = {m: {s: distribution([r["p_violent"] for r in preds if r["model"] == m and r["strategy"] == s])
                 for s in STRATEGIES} for m in args.models}
    missed = {m: {s: sorted(r["file"] for r in preds if r["model"] == m and r["strategy"] == s
                            and not r["pred"]) for s in STRATEGIES} for m in args.models}
    count = lambda key: {k: sum(i[key] == k for i in items) for k in sorted({i[key] for i in items})}
    report = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": "python component1_screen_monitoring/src/eval_shooting.py",
        "threshold": args.threshold, "device": device,
        "models": {m: str(MODELS[m].relative_to(COMPONENT_ROOT)) for m in args.models},
        "strategies": list(STRATEGIES),
        "screens": {"n": len(items), "by_type": count("type"), "by_shot": count("shot")},
        "data": "kept rows of data/screens/shooting_review.csv (plain screenshots of "
                "urls_shooting.txt); TEST ONLY; XD-Violence composites pending",
        "recall": table, "distributions": dists, "missed": missed,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for path, rows in ((paths[".csv"], table), (paths["_predictions.csv"], preds)):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    paths[".json"].write_text(json.dumps(report, indent=2))
    paths[".md"].write_text(to_markdown(report))

    print(f"\n{'model':<5} {'strategy':<8} {'recall':>14}")
    for r in table:
        if r["type"] == "all" and r["shot"] == "all":
            print(f"{r['model']:<5} {r['strategy']:<8} {r['recall']:>6.3f} ({r['detected']}/{r['n']})")
    for p in paths.values():
        print(f"Saved → {p}")


if __name__ == "__main__":
    main()
