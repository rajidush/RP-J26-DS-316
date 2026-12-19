"""
eval_weapon_rule.py — The OR rule on the whole screen: flag when V2 ≥ 0.5 OR RF-DETR gun ≥ t,
for t = 0.5, 0.6, 0.7, 0.8. Evaluation only — not in the live pipeline.

Sets (whole screen only)
  shooting  38 shooting screens                         → recall (type, firing/aiming)
  violent   208 violent composites of the 520 test set  → recall (fights; "all" and the
            clean subset whose RLVS frame is val/test) — the OR can only add detections,
            so fight recall cannot drop below V2 alone; reported to show it
  hardneg   166 hard negatives                          → false alarms (groups, types)
  safe      312 safe screens of the test set            → false alarms (scraped / composite)

Scores: shooting / hardneg / safe from results/09_weapon_yolo/weapon_yolo_predictions.csv
(strategy "full"); the 208 violent composites are scored here with the same V2 and RF-DETR
(RfdetrThreat from eval_weapon_yolo.py: weights_only=True load, card class ids).

Writes results/09_weapon_yolo/weapon_rule.csv, weapon_rule_predictions.csv (violent
composites), weapon_rule.json and weapon_rule.md (no overwrite without --overwrite).

Usage
-----
    python component1_screen_monitoring/src/eval_weapon_rule.py [--overwrite]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from component1_screen_monitoring.src.config import MODEL_DIR, RESULTS_WEAPON_YOLO, SCREENS_DIR
from component1_screen_monitoring.src.eval_screens import collect_dataset, filter_subset
from component1_screen_monitoring.src.eval_shooting import wilson
from component1_screen_monitoring.src.eval_weapon_yolo import HARD_GROUPS, SAFE_GROUPS, SHOOT_GROUPS

TS = (0.5, 0.6, 0.7, 0.8)
V2_ALONE = 0.5
STEM = "weapon_rule"
OUTPUT_SUFFIXES = (".csv", "_predictions.csv", ".json", ".md")
VIOLENT_GROUPS = {"all": lambda r: True, "clean": lambda r: r["clean"]}
SET_GROUPS = {"shooting": SHOOT_GROUPS, "violent": VIOLENT_GROUPS, "hardneg": HARD_GROUPS, "safe": SAFE_GROUPS}
RECALL_SETS = ("shooting", "violent")


def flag(rule: str, v2: float, gun: float, t: float | None) -> bool:
    """'v2' = V2 alone; 'gun' = RF-DETR gun ≥ t alone; 'or' = V2 ≥ 0.5 OR gun ≥ t."""
    if rule == "v2":
        return v2 >= V2_ALONE
    if rule == "gun":
        return gun >= t
    if rule == "or":
        return v2 >= V2_ALONE or gun >= t
    raise ValueError(f"unknown rule {rule!r}")


def rules() -> list[tuple[str, float | None]]:
    return [("v2", None)] + [(r, t) for t in TS for r in ("or", "gun")]


def table(rows: list[dict]) -> list[dict]:
    out = []
    for rule, t in rules():
        for set_name, groups in SET_GROUPS.items():
            for group, keep in groups.items():
                sel = [r for r in rows if r["set"] == set_name and keep(r)]
                if not sel:
                    continue
                k = sum(flag(rule, r["v2"], r["rfdetr_gun"], t) for r in sel)
                lo, hi = wilson(k, len(sel))
                out.append({"rule": rule, "t": t, "set": set_name, "group": group,
                            "metric": "recall" if set_name in RECALL_SETS else "false_alarm_rate",
                            "n": len(sel), "flagged": k, "rate": round(k / len(sel), 4),
                            "ci95_low": lo, "ci95_high": hi})
    return out


def _cell(t, rule, thr, set_name, group="all") -> str:
    r = next((x for x in t if (x["rule"], x["t"], x["set"], x["group"]) == (rule, thr, set_name, group)), None)
    return "—" if r is None else f"{r['rate']:.1%} ({r['flagged']}/{r['n']}) [{r['ci95_low']:.0%}–{r['ci95_high']:.0%}]"


NAMES = {"v2": "V2 ≥ 0.5 alone", "or": "V2 ≥ 0.5 OR gun ≥ t", "gun": "RF-DETR gun ≥ t alone"}


def to_markdown(report: dict) -> str:
    t = report["table"]
    cols = [("shooting", "all", "shooting recall (38)"), ("violent", "all", "fight recall (208)"),
            ("violent", "clean", "fight recall, clean"), ("hardneg", "all", "hard negatives (166)"),
            ("hardneg", "guns not in use", "guns not in use (49)"), ("hardneg", "swimwear+beach", "swimwear+beach (36)"),
            ("safe", "all", "safe (312)"), ("safe", "scraped", "safe scraped (104)"), ("safe", "composite", "safe composites (208)")]
    lines = ["# OR rule: V2 ≥ 0.5 OR RF-DETR gun ≥ t (whole screen)", "",
             f"Generated {report['evaluated_at']} by `src/eval_weapon_rule.py` · device {report['device']}. "
             "Evaluation only — not in the live pipeline.", "",
             "Recall for shooting and fights; false alarms for hard negatives and safe screens. "
             "Cells: rate (flagged/n) [95 % Wilson interval]. The OR can only add flags, so fight recall "
             "can never fall below V2 alone.", "",
             "| rule | t | " + " | ".join(c[2] for c in cols) + " |", "|---|---|" + "---|" * len(cols)]
    for rule, thr in rules():
        lines.append(f"| {NAMES[rule]} | {thr if thr is not None else '—'} | "
                     + " | ".join(_cell(t, rule, thr, s, g) for s, g, _ in cols) + " |")
    lines += ["", "## Shooting recall by type and shot", "",
              "| rule | t | game | movie | news | firing | aiming |", "|---|---|---|---|---|---|---|"]
    for rule, thr in rules():
        cells = []
        for g in ("game", "movie", "news", "firing", "aiming"):
            r = next(x for x in t if (x["rule"], x["t"], x["set"], x["group"]) == (rule, thr, "shooting", g))
            cells.append(f"{r['flagged']}/{r['n']}")
        lines.append(f"| {NAMES[rule]} | {thr if thr is not None else '—'} | " + " | ".join(cells) + " |")
    lines += ["", "Every group (each hard-negative type too) with intervals: `weapon_rule.csv`.", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="OR rule V2 ≥ 0.5 OR RF-DETR gun ≥ t, whole screen")
    ap.add_argument("--device", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    out = RESULTS_WEAPON_YOLO
    paths = {s: out / f"{STEM}{s}" for s in OUTPUT_SUFFIXES}
    if any(p.exists() for p in paths.values()) and not args.overwrite:
        sys.exit(f"{STEM} outputs exist — pass --overwrite.")

    from PIL import Image

    from component1_screen_monitoring.src.detector import ViolenceDetector, _pick_device
    from component1_screen_monitoring.src.eval_weapon_yolo import RfdetrThreat

    base = [r for r in csv.DictReader(open(out / "weapon_yolo_predictions.csv")) if r["strategy"] == "full"]
    rows = [{**r, "v2": float(r["v2"]), "rfdetr_gun": float(r["rfdetr_gun"]), "clean": False} for r in base]

    device = _pick_device(args.device)
    violent = [i for i in collect_dataset(SCREENS_DIR) if i["source"] == "composite" and i["label"] == 1]
    clean = {Path(i["path"]) for i in filter_subset(violent, "clean")}
    v2, rfd = ViolenceDetector(MODEL_DIR, device=device), RfdetrThreat(device=device)
    vrows = []
    for n, it in enumerate(violent, 1):
        with Image.open(it["path"]) as im:
            rgb = im.convert("RGB")
        s = rfd.scores([rgb])
        vrows.append({"set": "violent", "file": Path(it["path"]).name, "type": "", "shot": "", "source": "composite",
                      "clean": Path(it["path"]) in clean, "v2": round(v2.predict_regions(rgb, None, "full").confidence, 4),
                      "rfdetr_gun": round(s["gun"], 4), "rfdetr_explosive": round(s["explosive"], 4)})
        if n % 50 == 0 or n == len(violent):
            print(f"  {n}/{len(violent)} violent composites", flush=True)
    rows += vrows

    t = table(rows)
    report = {"evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "command": "python component1_screen_monitoring/src/eval_weapon_rule.py", "device": device,
              "ts": list(TS), "v2_alone": V2_ALONE, "strategy": "full",
              "screens": {s: sum(r["set"] == s for r in rows) for s in SET_GROUPS},
              "violent_clean": sum(r["clean"] for r in vrows), "table": t,
              "added_by_gun": {str(thr): {s: sorted(r["file"] for r in rows if r["set"] == s and r["v2"] < V2_ALONE
                                                    and r["rfdetr_gun"] >= thr) for s in SET_GROUPS} for thr in TS}}
    with open(paths[".csv"], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(t[0])); w.writeheader(); w.writerows(t)
    with open(paths["_predictions.csv"], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(vrows[0])); w.writeheader(); w.writerows(vrows)
    paths[".json"].write_text(json.dumps(report, indent=2))
    paths[".md"].write_text(to_markdown(report))
    for p in paths.values():
        print(f"Saved → {p}")


if __name__ == "__main__":
    main()
