"""
check_weapon_boxes.py — Draw RF-DETR (Subh775/Threat-Detection-RFDETR) boxes on chosen screens,
to check its class ids and see what it boxes on false alarms. Evaluation only.

Reads results/09_weapon_yolo/weapon_yolo_predictions.csv (from eval_weapon_yolo.py) to pick:
  gun_check        5 clear-gun shooting screens (highest whole-screen gun score)
  explosive_check  5 screens where "Explosive" scored highest (whole screen or tiles)
  fa_composite     every safe composite with whole-screen gun ≥ 0.5
  fa_scraped       every safe scraped page with whole-screen gun ≥ 0.5
  fa_gunshop / fa_gamestore / fa_poster   hard negatives with whole-screen gun ≥ 0.5

Each image shows every detection ≥ 0.25 (all classes), mapped from its crop back to the
screen, labelled "id<k> <card name> <conf>" (thick box ≥ 0.5). Saved under
results/09_weapon_yolo/check_boxes/<category>/ (git-ignored: scraped / violent content),
with boxes.csv listing every drawn box.

Usage
-----
    python component1_screen_monitoring/src/check_weapon_boxes.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from component1_screen_monitoring.src.config import RESULTS_WEAPON_YOLO
from component1_screen_monitoring.src.eval_weapon_yolo import RfdetrThreat, load_sets

OUT = RESULTS_WEAPON_YOLO / "check_boxes"
DRAW_MIN = 0.25
COLOURS = {"gun": (230, 30, 30), "explosive": (255, 150, 0), "grenade": (40, 160, 40), "knife": (40, 90, 230)}


def pick(preds: list[dict]) -> list[tuple[str, str, str, str, str]]:
    """(category, set, source, file, strategy) to draw. File names repeat across sources
    (a composite is named after its background page), so (set, source, file) is the key."""
    full = [r for r in preds if r["strategy"] == "full"]
    g = lambda r, c: float(r[c])
    out = [("gun_check", r["set"], r["source"], r["file"], "full")
           for r in sorted((r for r in full if r["set"] == "shooting"), key=lambda r: -g(r, "rfdetr_gun"))[:5]]
    seen = set()
    for r in sorted(preds, key=lambda r: -g(r, "rfdetr_explosive")):
        if (r["set"], r["source"], r["file"]) not in seen and len(seen) < 5:
            seen.add((r["set"], r["source"], r["file"]))
            out.append(("explosive_check", r["set"], r["source"], r["file"], r["strategy"]))
    for r in full:
        if g(r, "rfdetr_gun") < 0.5:
            continue
        if r["set"] == "safe":
            out.append((f"fa_{r['source']}", r["set"], r["source"], r["file"], "full"))
        elif r["set"] == "hardneg" and r["type"] in ("gunshop", "gamestore", "poster"):
            out.append((f"fa_{r['type']}", r["set"], r["source"], r["file"], "full"))
    return out


def main() -> None:
    from PIL import Image, ImageDraw

    from component1_screen_monitoring.src.regions import region_boxes

    preds = list(csv.DictReader(open(RESULTS_WEAPON_YOLO / "weapon_yolo_predictions.csv")))
    items = load_sets()
    paths = {(i["set"], i["source"], i["path"].name): i["path"] for i in items}
    assert len(paths) == len(items), "duplicate (set, source, file) keys"
    rfd = RfdetrThreat()
    rows = []
    for cat, set_name, source, file, strategy in pick(preds):
        with Image.open(paths[(set_name, source, file)]) as im:
            rgb = im.convert("RGB")
        regions = region_boxes(rgb, None, strategy)
        dets = rfd.detections([rgb.crop(b) for _, b in regions], threshold=DRAW_MIN)
        draw = ImageDraw.Draw(rgb)
        for (rname, (ox, oy, _, _)), crop_dets in zip(regions, dets):
            for d in crop_dets:
                x0, y0, x1, y1 = d["box"]
                box = (x0 + ox, y0 + oy, x1 + ox, y1 + oy)
                col = COLOURS.get(d["name"], (200, 0, 200))
                draw.rectangle(box, outline=col, width=5 if d["conf"] >= 0.5 else 2)
                label = f"id{d['class_id']} {d['name']} {d['conf']:.2f} [{rname}]"
                draw.rectangle((box[0], max(0, box[1] - 16), box[0] + 8 * len(label), max(0, box[1] - 16) + 16), fill=col)
                draw.text((box[0] + 2, max(0, box[1] - 15)), label, fill=(255, 255, 255))
                rows.append({"category": cat, "set": set_name, "source": source, "file": file, "strategy": strategy, "crop": rname,
                             "class_id": d["class_id"], "name": d["name"], "conf": round(d["conf"], 4),
                             "box": [round(v) for v in box], "box_w": round(box[2] - box[0]),
                             "box_h": round(box[3] - box[1])})
        (OUT / cat).mkdir(parents=True, exist_ok=True)
        rgb.save(OUT / cat / file)
    with open(OUT / "boxes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} boxes → {OUT}")


if __name__ == "__main__":
    main()
