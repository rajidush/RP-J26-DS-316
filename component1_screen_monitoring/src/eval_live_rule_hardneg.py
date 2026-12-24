"""
eval_live_rule_hardneg.py — The LIVE rule replayed on the 166 hard-negative screens: which
screens would be blurred or blocked, and which model caused it, per hard-negative type.

Live rule (config): violence V2 ≥ THRESHOLD (0.5) OR adult ≥ ADULT_BLOCK_THRESHOLD (0.50) OR
RF-DETR gun ≥ WEAPON_GUN_THRESHOLD (0.70), whole screen. The response comes from the
pipeline's OWN functions — component1.combine_detections → build_payload →
response_policy.decide — so a weapon-only frame is blurred, adult content is blocked, and
violence blocks at ≥ BLOCK_THRESHOLD (0.95). (Values since 2026-12-19, results/11_thresholds/;
the first run used block 0.85 and adult 0.80: 23/166, 18 blur, 5 block.)

No model is run: the scores are the saved whole-screen ones —
  V2 and adult  results/08_hardneg_eval/hardneg_eval_predictions.csv ("V2 full", "adult")
  RF-DETR gun   results/09_weapon_yolo/weapon_yolo_predictions.csv (set hardneg, strategy full)
"underwear" is split out of the "swimwear" type: the screens whose review reason says
underwear (Bonds, Tezenis — tagged "swimwear/underwear" in urls_hardneg.txt).

Writes results/09_weapon_yolo/live_rule_hardneg.csv (per type), live_rule_hardneg_files.csv
(per screen) and live_rule_hardneg.md (no overwrite without --overwrite).

Usage
-----
    python component1_screen_monitoring/src/eval_live_rule_hardneg.py [--overwrite]
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from component1_screen_monitoring.src.component1 import build_payload, combine_detections
from component1_screen_monitoring.src.config import (ADULT_BLOCK_THRESHOLD, BLOCK_THRESHOLD,
                                                    RESULTS_HARDNEG_EVAL, RESULTS_WEAPON_YOLO,
                                                    SCREENS_DIR, THRESHOLD, WEAPON_GUN_THRESHOLD)
from component1_screen_monitoring.src.detector import Detection
from component1_screen_monitoring.src.eval_shooting import wilson
from component1_screen_monitoring.src.response_policy import decide

STEM = "live_rule_hardneg"
OUTPUT_SUFFIXES = (".csv", "_files.csv", ".md")
#: Report order; "underwear" is split out of "swimwear".
TYPES = ("swimwear", "underwear", "beach", "gunshop", "gamestore", "poster", "toyblaster",
         "sport", "dance", "art", "health", "makeup")
#: Types whose screens are listed one by one in the markdown.
LISTED = ("swimwear", "underwear", "beach", "gunshop")
_FRAME = SimpleNamespace(timestamp="2026-12-19T00:00:00+00:00")


def load_scores(hardneg_dir: Path = RESULTS_HARDNEG_EVAL, weapon_dir: Path = RESULTS_WEAPON_YOLO,
                review_csv: Path = SCREENS_DIR / "hardneg_review.csv") -> list[dict]:
    """One dict per hard-negative screen: file, type (underwear split out), v2, adult, gun."""
    v2, adult, types = {}, {}, {}
    for r in csv.DictReader(open(hardneg_dir / "hardneg_eval_predictions.csv")):
        if r["detector"] == "V2 full":
            v2[r["file"]], types[r["file"]] = float(r["score"]), r["type"]
        elif r["detector"] == "adult":
            adult[r["file"]] = float(r["score"])
    gun = {r["file"]: float(r["rfdetr_gun"])
           for r in csv.DictReader(open(weapon_dir / "weapon_yolo_predictions.csv"))
           if r["set"] == "hardneg" and r["strategy"] == "full" and r["file"] in v2}
    under = {r["filename"] for r in csv.DictReader(open(review_csv))
             if r["decision"] == "kept" and "underwear" in r["reason"].lower()}
    if not (set(v2) == set(adult) == set(gun)):
        raise ValueError(f"score files disagree: V2 {len(v2)}, adult {len(adult)}, gun {len(gun)} screens")
    return [{"file": f, "type": "underwear" if f in under else types[f],
             "v2": v2[f], "adult": adult[f], "gun": gun[f]} for f in sorted(v2)]


def live_action(v2: float, adult: float, gun: float) -> tuple[str, str, str]:
    """(action "blur"/"block"/"none", models that fired e.g. "V2+gun", payload category) — live code path."""
    def det(category: str, p: float, thr: float) -> Detection:
        return Detection(category if p >= thr else "safe", p, p >= thr, 0.0)

    dv = det("violence", v2, THRESHOLD)
    da = det("adult_content", adult, ADULT_BLOCK_THRESHOLD)
    dw = det("weapon", gun, WEAPON_GUN_THRESHOLD)
    dw.model_version = "weapon-threat-rfdetr"
    payload = build_payload(_FRAME, combine_detections(dv, da, BLOCK_THRESHOLD, weapon=dw))
    fired = "+".join(n for n, d in (("V2", dv), ("adult", da), ("gun", dw)) if d.flagged)
    if payload is None:
        return "none", fired, ""
    return decide(payload) or "none", fired, payload["context_metadata"]["category"]


def replay(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        action, fired, cat = live_action(r["v2"], r["adult"], r["gun"])
        out.append({**r, "action": action, "fired": fired, "payload_category": cat})
    return out


def per_type(rows: list[dict], types: tuple[str, ...] = TYPES) -> list[dict]:
    """Per type and in total: n, blurred, blocked, any (with Wilson 95 %), and counts per cause."""
    out = []
    for t in list(types) + ["all"]:
        sel = [r for r in rows if t == "all" or r["type"] == t]
        if not sel:
            continue
        a = Counter(r["action"] for r in sel)
        c = Counter(r["fired"] for r in sel if r["action"] != "none")
        k = a["blur"] + a["block"]
        lo, hi = wilson(k, len(sel))
        out.append({"type": t, "n": len(sel), "blur": a["blur"], "block": a["block"], "any": k,
                    "rate": round(k / len(sel), 4), "ci95_low": lo, "ci95_high": hi,
                    "by_V2": c["V2"], "by_adult": c["adult"], "by_gun": c["gun"],
                    "by_several": sum(v for f, v in c.items() if "+" in f)})
    return out


def to_markdown(rows: list[dict], table: list[dict], generated: str) -> str:
    lines = ["# Live rule on the hard-negative screens (166)", "",
             f"Generated {generated} by `src/eval_live_rule_hardneg.py` from saved whole-screen scores "
             "(no model run).", "",
             f"Live rule: V2 ≥ {THRESHOLD} OR adult ≥ {ADULT_BLOCK_THRESHOLD} OR RF-DETR gun ≥ {WEAPON_GUN_THRESHOLD}; "
             f"response from the pipeline's own `combine_detections` → `build_payload` → `decide` "
             f"(weapon-only → blur; adult → block; violence blocks at ≥ {BLOCK_THRESHOLD}). Every response here "
             "is a false alarm (all hard negatives are SAFE). \"underwear\" = Bonds + Tezenis, split from swimwear.", "",
             "| type | n | blur | block | blur or block [95 %] | caused by V2 | adult | gun | several |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in table:
        name = "**all**" if r["type"] == "all" else r["type"]
        lines.append(f"| {name} | {r['n']} | {r['blur']} | {r['block']} | {r['any']} ({r['rate']:.1%}) "
                     f"[{r['ci95_low']:.0%}–{r['ci95_high']:.0%}] | {r['by_V2']} | {r['by_adult']} | "
                     f"{r['by_gun']} | {r['by_several']} |")
    lines += ["", f"Highest adult score: {max(r['adult'] for r in rows):.3f}.", ""]
    for t in LISTED:
        lines += [f"## {t}", "", "| file | V2 | adult | gun | response | fired |", "|---|---|---|---|---|---|"]
        lines += [f"| {r['file']} | {r['v2']:.3f} | {r['adult']:.3f} | {r['gun']:.3f} | "
                  f"{r['action'] if r['action'] != 'none' else '—'} | {r['fired'] or '—'} |"
                  for r in rows if r["type"] == t]
        lines.append("")
    lines += ["## Other types: flagged screens", "", "| type | file | V2 | adult | gun | response | fired |",
              "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['type']} | {r['file']} | {r['v2']:.3f} | {r['adult']:.3f} | {r['gun']:.3f} | "
              f"{r['action']} | {r['fired']} |"
              for r in rows if r["action"] != "none" and r["type"] not in LISTED]
    return "\n".join(lines + [""])


def main() -> None:
    ap = argparse.ArgumentParser(description="Live rule replayed on the 166 hard negatives, per type")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    paths = {s: RESULTS_WEAPON_YOLO / f"{STEM}{s}" for s in OUTPUT_SUFFIXES}
    if any(p.exists() for p in paths.values()) and not args.overwrite:
        sys.exit(f"{STEM} outputs exist — pass --overwrite.")

    rows = replay(load_scores())
    table = per_type(rows)
    with open(paths[".csv"], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
    with open(paths["_files.csv"], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    paths[".md"].write_text(to_markdown(rows, table, datetime.now(timezone.utc).isoformat(timespec="seconds")))
    total = table[-1]
    print(f"{total['any']}/{total['n']} blurred or blocked ({total['blur']} blur, {total['block']} block)")
    for p in paths.values():
        print(f"Saved → {p}")


if __name__ == "__main__":
    main()
