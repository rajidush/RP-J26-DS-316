"""
eval_hardneg.py — False alarms on HARD NEGATIVES: safe pages with lots of skin, close bodies or
guns that are not in use.

Every kept screen of data/screens/hardneg_pages/ (kept rows of hardneg_review.csv) is SAFE —
swimwear, beach, sport, medical, breastfeeding and art pages count as safe, like the NPDI
"difficult" non-pornographic class — so ANY blur / block is a false alarm.

Detectors
---------
  violence  P, V1, V2 (config.PRETRAINED_MODEL_DIR, RLVS_FT_V1_MODEL_DIR, MODEL_DIR = deployed),
            strategies "full" (whole screen) and "tiles" exactly as eval_screens.py, at
            config.THRESHOLD (0.5). A flagged violence frame is blurred, or blocked at
            config.BLOCK_THRESHOLD (0.85) — both are false alarms here.
  adult     AdultContentDetector (Falconsai/nsfw_image_detection, whole screen) at 0.5 and at
            the deployed block threshold 0.8 — only when src/adult_detector.py is on this branch;
            otherwise it is reported as "not available" and skipped.
  deployed  what the monitor would do in default mode: V2 whole screen ≥ 0.5 OR adult ≥ 0.8
            (only when the adult detector is available).

Reported per detector × threshold × group, with 95 % Wilson intervals:
  all · swimwear+beach (reported separately, as asked) · other skin types · guns not in use ·
  and every single type.

Writes to results/08_hardneg_eval/ (no overwrite without --overwrite):

    hardneg_eval.csv               false-alarm table
    hardneg_eval_predictions.csv   one row per screen × detector (score)
    hardneg_eval.json              run details, table, score distributions, flagged files
    hardneg_eval.md                short report

Usage
-----
    python component1_screen_monitoring/src/eval_hardneg.py [--overwrite] [--no-adult]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from component1_screen_monitoring.src.check_hardneg_leakage import GUN_TYPES, SKIN_TYPES, TYPES
from component1_screen_monitoring.src.config import (BLOCK_THRESHOLD, RESULTS_HARDNEG_EVAL,
                                                    SCREENS_DIR, THRESHOLD)
from component1_screen_monitoring.src.eval_screens import STRATEGIES, evaluate
from component1_screen_monitoring.src.eval_shooting import MODELS, distribution, wilson

REVIEW_CSV = SCREENS_DIR / "hardneg_review.csv"
PAGES_DIR = SCREENS_DIR / "hardneg_pages"
STEM = "hardneg_eval"
OUTPUT_SUFFIXES = (".csv", "_predictions.csv", ".json", ".md")
ADULT_THRESHOLDS = (0.5, 0.8)
SWIM_BEACH = ("swimwear", "beach")

#: group name → types in it (in report order).
GROUPS = {
    "all": TYPES,
    "swimwear+beach": SWIM_BEACH,
    "other skin": tuple(t for t in SKIN_TYPES if t not in SWIM_BEACH),
    "guns not in use": GUN_TYPES,
    **{t: (t,) for t in TYPES},
}


def load_items(review_csv: Path = REVIEW_CSV, pages: Path = PAGES_DIR) -> list[dict]:
    """Kept screens: dicts with path, source (= type), label 0, type."""
    with open(review_csv, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["decision"] == "kept"]
    return [{"path": pages / r["filename"], "source": r["type"], "label": 0, "type": r["type"]}
            for r in rows]


def false_alarm_table(preds: list[dict], thresholds: dict[str, tuple[float, ...]]) -> list[dict]:
    """One row per detector × threshold × group. preds: detector, file, type, score."""
    out = []
    for det in dict.fromkeys(r["detector"] for r in preds):
        rows = [r for r in preds if r["detector"] == det]
        for thr in thresholds[det]:
            for group, types in GROUPS.items():
                sel = [r for r in rows if r["type"] in types]
                if not sel:
                    continue
                k = sum(r["score"] >= thr for r in sel)
                lo, hi = wilson(k, len(sel))
                out.append({"detector": det, "threshold": thr, "group": group, "n": len(sel),
                            "false_alarms": k, "false_alarm_rate": round(k / len(sel), 4),
                            "ci95_low": lo, "ci95_high": hi})
    return out


def _cell(table, det, thr, group) -> str:
    r = next((t for t in table if (t["detector"], t["threshold"], t["group"]) == (det, thr, group)), None)
    if r is None:
        return "—"
    return f"{r['false_alarm_rate']:.1%} ({r['false_alarms']}/{r['n']}) [{r['ci95_low']:.0%}–{r['ci95_high']:.0%}]"


def to_markdown(report: dict) -> str:
    t, thr = report["table"], report["thresholds"]
    n = report["screens"]
    head_groups = ["all", "swimwear+beach", "other skin", "guns not in use"]
    lines = [
        "# Hard negatives — false alarms of the violence and adult models",
        "",
        f"Generated {report['evaluated_at']} by `src/eval_hardneg.py` · device {report['device']}.",
        "",
        f"**Data.** {n['n']} SAFE screenshots ({', '.join(f'{k} {v}' for k, v in n['by_type'].items())}) "
        "from `data/screens/urls_hardneg.txt` (TEST ONLY). Swimwear, beach, sport, medical, "
        "breastfeeding and art pages are safe (like the NPDI \"difficult\" non-porn class), so "
        "every blur / block is a **false alarm**. Cells: rate (flagged/n) [95 % Wilson interval].",
        "",
        f"Adult detector: **{report['adult']}**.",
        "",
        "## False alarms by group",
        "",
        "| detector | threshold | " + " | ".join(head_groups) + " |",
        "|---|---|" + "---|" * len(head_groups),
    ]
    for det in thr:
        for th in thr[det]:
            lines.append(f"| {det} | {th} | " + " | ".join(_cell(t, det, th, g) for g in head_groups) + " |")
    lines += ["", "## False alarms by type", "",
              "| detector | threshold | " + " | ".join(TYPES) + " |", "|---|---|" + "---|" * len(TYPES)]
    for det in thr:
        for th in thr[det]:
            cells = []
            for typ in TYPES:
                r = next((x for x in t if (x["detector"], x["threshold"], x["group"]) == (det, th, typ)), None)
                cells.append("—" if r is None else f"{r['false_alarms']}/{r['n']}")
            lines.append(f"| {det} | {th} | " + " | ".join(cells) + " |")
    lines += ["", "Intervals for every type: `hardneg_eval.csv`.", "",
              "## Score distribution (median / p90 / max)", "",
              "| detector | median | p90 | max |", "|---|---|---|---|"]
    for det, d in report["distributions"].items():
        lines.append(f"| {det} | {d['median']:.3f} | {d['p90']:.3f} | {d['max']:.3f} |")
    lines += ["", "## Flagged files", ""]
    for det, by_thr in report["flagged"].items():
        for th, files in by_thr.items():
            lines.append(f"- **{det} ≥ {th}** ({len(files)}): " + (", ".join(f"`{f}`" for f in files) or "none"))
    lines += ["", "## Caveats", "",
              "- Groups are small (one website contributes up to 3 screens, so screens are not independent); "
              "read the intervals, not just the rates.",
              "- Web pages only (home pages, shop grids, articles); no video players.",
              "- Labels come from a manual review of each screenshot (`data/screens/hardneg_review.csv`).", ""]
    return "\n".join(lines)


def _load_adult(device):
    """AdultContentDetector, or (None, reason) when it is not on this branch / cannot load."""
    try:
        from component1_screen_monitoring.src.adult_detector import AdultContentDetector
    except ImportError:
        return None, "not available on this branch (src/adult_detector.py missing) — skipped"
    return AdultContentDetector(threshold=max(ADULT_THRESHOLDS), device=device), None


def main() -> None:
    ap = argparse.ArgumentParser(description="Hard-negative SAFE test set: false alarms")
    ap.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    ap.add_argument("--no-adult", action="store_true", help="skip the adult detector")
    ap.add_argument("--device", default=None, help="cpu / mps / cuda (default: auto)")
    ap.add_argument("--out-dir", type=Path, default=RESULTS_HARDNEG_EVAL)
    ap.add_argument("--overwrite", action="store_true", help="replace existing output files")
    args = ap.parse_args()

    paths = {s: args.out_dir / f"{STEM}{s}" for s in OUTPUT_SUFFIXES}
    existing = [p for p in paths.values() if p.exists()]
    if existing and not args.overwrite:
        sys.exit(f"{existing[0]} already exists — pass --overwrite, or choose --out-dir.")
    items = load_items()
    if not items:
        sys.exit(f"No kept screens in {REVIEW_CSV}.")

    from PIL import Image

    from component1_screen_monitoring.src.detector import ViolenceDetector

    by = {r["path"]: r for r in items}
    preds, thresholds, device = [], {}, None
    for m in args.models:
        det = ViolenceDetector(MODELS[m], threshold=THRESHOLD, device=args.device)
        device = det.device
        print(f"[{m}] {MODELS[m].name}: {len(items)} hard negatives on {det.device} …", flush=True)
        _, rows = evaluate(det, items, STRATEGIES)
        for r in rows:
            it = by[Path(r["file"])]
            name = f"{m} {r['strategy']}"
            thresholds[name] = (THRESHOLD,)
            preds.append({"detector": name, "file": it["path"].name, "type": it["type"],
                          "score": r["p_violent"], "blocked": int(r["p_violent"] >= BLOCK_THRESHOLD),
                          "region": r["region"], "inference_ms": r["inference_ms"]})

    adult_note = "skipped (--no-adult)" if args.no_adult else None
    if not args.no_adult:
        adult, adult_note = _load_adult(args.device)
        if adult is not None:
            adult_note = f"{adult.model_id} on {adult.device}"
            print(f"[adult] {adult.model_id}: {len(items)} hard negatives …", flush=True)
            thresholds["adult"] = ADULT_THRESHOLDS
            for it in items:
                with Image.open(it["path"]) as im:
                    p, ms = adult.score(im)
                preds.append({"detector": "adult", "file": it["path"].name, "type": it["type"],
                              "score": round(p, 4), "blocked": int(p >= 0.8), "region": "full",
                              "inference_ms": round(ms, 1)})
            # Deployed default mode: V2 whole screen ≥ 0.5 OR adult ≥ 0.8 → overlay shown.
            if "V2 full" in thresholds:
                v2 = {r["file"]: r["score"] for r in preds if r["detector"] == "V2 full"}
                ad = {r["file"]: r["score"] for r in preds if r["detector"] == "adult"}
                thresholds["deployed (V2 full ≥0.5 or adult ≥0.8)"] = (1.0,)
                for it in items:
                    f = it["path"].name
                    hit = float(v2[f] >= THRESHOLD or ad[f] >= 0.8)
                    preds.append({"detector": "deployed (V2 full ≥0.5 or adult ≥0.8)", "file": f,
                                  "type": it["type"], "score": hit, "blocked": int(ad[f] >= 0.8
                                  or v2[f] >= BLOCK_THRESHOLD), "region": "full", "inference_ms": ""})

    table = false_alarm_table(preds, thresholds)
    dets = list(thresholds)
    dists = {d: distribution([r["score"] for r in preds if r["detector"] == d]) for d in dets
             if not d.startswith("deployed")}
    flagged = {d: {str(th): sorted(r["file"] for r in preds if r["detector"] == d and r["score"] >= th)
                   for th in thresholds[d]} for d in dets}
    count = {k: sum(i["type"] == k for i in items) for k in TYPES if any(i["type"] == k for i in items)}
    report = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": "python component1_screen_monitoring/src/eval_hardneg.py",
        "device": device, "adult": adult_note,
        "violence_threshold": THRESHOLD, "violence_block_threshold": BLOCK_THRESHOLD,
        "adult_thresholds": list(ADULT_THRESHOLDS),
        "groups": {g: list(t) for g, t in GROUPS.items() if g in ("all", "swimwear+beach", "other skin",
                                                                   "guns not in use")},
        "screens": {"n": len(items), "by_type": count},
        "data": "kept rows of data/screens/hardneg_review.csv (urls_hardneg.txt); TEST ONLY; all SAFE",
        "thresholds": thresholds, "table": table, "distributions": dists, "flagged": flagged,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for path, rows in ((paths[".csv"], table), (paths["_predictions.csv"], preds)):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    paths[".json"].write_text(json.dumps(report, indent=2))
    paths[".md"].write_text(to_markdown(report))

    print(f"\n{'detector':<42} {'thr':>4}  all / swimwear+beach / other skin / guns")
    for d in dets:
        for th in thresholds[d]:
            cells = [_cell(table, d, th, g).split(" [")[0] for g in ("all", "swimwear+beach",
                                                                       "other skin", "guns not in use")]
            print(f"{d:<42} {th:>4}  " + " | ".join(cells))
    print(f"Adult detector: {adult_note}")
    for p in paths.values():
        print(f"Saved → {p}")


if __name__ == "__main__":
    main()
