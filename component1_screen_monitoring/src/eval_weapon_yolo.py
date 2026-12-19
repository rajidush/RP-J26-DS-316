"""
eval_weapon_yolo.py — Can a PRETRAINED weapon detector catch shooting screens without many
false alarms? Evaluation only: nothing here is used by the live pipeline. No training.

Detectors (weights in models/, git-ignored; see requirements-eval.txt for licences)
-----------------------------------------------------------------------------------
  yolo    Subh775/Firearm_Detection_Yolov8n  — YOLOv8n, 1 class "Gun"
          models/weapon-firearm-yolov8n/best.pt; ultralytics (AGPL-3.0); run at imgsz 640.
  rfdetr  Subh775/Threat-Detection-RFDETR    — RF-DETR Nano, classes Gun / Explosive /
          Grenade / Knife; models/weapon-threat-rfdetr/checkpoint_best_total.pth (MIT);
          rfdetr (Apache-2.0); native resolution 384. Loaded with
          torch.load(weights_only=True) allowing ONLY argparse.Namespace. Class ids follow
          the model card (1 Gun, 2 Explosive, 3 Grenade, 4 Knife): the class_names list saved
          in the checkpoint is offset by one (it would call id 1 "explosion").
  V2      the deployed violence model (config.MODEL_DIR), for the combined rules.

Strategies (same crops as the live monitor, regions.region_boxes):
  full   whole screen;   tiles  whole screen + 2×2 tiles + centre — a screen's score is the
  max confidence over its crops (gun class; Explosive kept separately for rfdetr).

Rules, at detector confidence 0.25 and 0.5 (V2 uses the same strategy as the detector):
  a  detector alone:             gun ≥ conf
  b  gun AND V2:                 gun ≥ conf AND V2 ≥ 0.2
  c  V2 OR (gun AND V2):         V2 ≥ 0.5 OR (gun ≥ conf AND V2 ≥ 0.2)
  plus references: V2 alone (V2 ≥ 0.5) and rfdetr Explosive alone (explosive ≥ conf).

Data (all TEST only)
  shooting  38 kept screens of shooting_review.csv      → recall (type, firing/aiming)
  hardneg   166 kept screens of hardneg_review.csv      → false alarms (groups, types)
  safe      312 safe screens of the screen test set     → false alarms (scraped / composite)

Writes results/09_weapon_yolo/ (no overwrite without --overwrite):
  weapon_yolo.csv               one row per detector × strategy × conf × rule × set × group
  weapon_yolo_predictions.csv   one row per screen × strategy (all scores, ms)
  weapon_yolo.json              run details, parameter counts, timings, table, flagged files
  weapon_yolo.md                short report

Usage
-----
    pip install -r component1_screen_monitoring/requirements-eval.txt
    python component1_screen_monitoring/src/eval_weapon_yolo.py [--overwrite] [--device mps]
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from component1_screen_monitoring.src.check_hardneg_leakage import GUN_TYPES, SKIN_TYPES
from component1_screen_monitoring.src.config import (COMPONENT_ROOT, MODEL_DIR, RESULTS_WEAPON_YOLO,
                                                    SCREENS_DIR)
from component1_screen_monitoring.src.eval_hardneg import GROUPS as HARDNEG_GROUPS
from component1_screen_monitoring.src.eval_hardneg import load_items as load_hardneg
from component1_screen_monitoring.src.eval_screens import collect_dataset
from component1_screen_monitoring.src.eval_shooting import SHOTS, TYPES as SHOOT_TYPES
from component1_screen_monitoring.src.eval_shooting import load_items as load_shooting
from component1_screen_monitoring.src.eval_shooting import wilson

YOLO_WEIGHTS = COMPONENT_ROOT / "models" / "weapon-firearm-yolov8n" / "best.pt"
RFDETR_WEIGHTS = COMPONENT_ROOT / "models" / "weapon-threat-rfdetr" / "checkpoint_best_total.pth"
YOLO_IMGSZ = 640
#: RF-DETR class ids per the model card (the checkpoint's class_names list is offset by one).
RFDETR_CLASSES = {1: "gun", 2: "explosive", 3: "grenade", 4: "knife"}
#: Detections below this are not kept at all (scores are thresholded later).
SCORE_FLOOR = 0.05
CONFS = (0.25, 0.5)
V2_AND = 0.2
V2_ALONE = 0.5
STRATEGIES = ("full", "tiles")
DETECTORS = ("yolo", "rfdetr")
STEM = "weapon_yolo"
OUTPUT_SUFFIXES = (".csv", "_predictions.csv", ".json", ".md")

SHOOT_GROUPS = {"all": lambda r: True,
                **{t: (lambda t: lambda r: r["type"] == t)(t) for t in SHOOT_TYPES},
                **{s: (lambda s: lambda r: r["shot"] == s)(s) for s in SHOTS}}
HARD_GROUPS = {g: (lambda ts: lambda r: r["type"] in ts)(ts) for g, ts in HARDNEG_GROUPS.items()}
SAFE_GROUPS = {"all": lambda r: True, "scraped": lambda r: r["source"] == "scraped",
               "composite": lambda r: r["source"] == "composite"}
SET_GROUPS = {"shooting": SHOOT_GROUPS, "hardneg": HARD_GROUPS, "safe": SAFE_GROUPS}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_sets(screens: Path = SCREENS_DIR) -> list[dict]:
    """All screens with set / type / shot / source fields (one dict per screen)."""
    items = [{"set": "shooting", "path": i["path"], "type": i["type"], "shot": i["shot"], "source": "web"}
             for i in load_shooting(screens / "shooting_review.csv", screens / "shooting_pages")]
    items += [{"set": "hardneg", "path": i["path"], "type": i["type"], "shot": "", "source": "web"}
              for i in load_hardneg(screens / "hardneg_review.csv", screens / "hardneg_pages")]
    safe = [i for i in collect_dataset(screens) if i["label"] == 0 and i["source"] in ("scraped", "composite")]
    items += [{"set": "safe", "path": i["path"], "type": "", "shot": "", "source": i["source"]} for i in safe]
    return items


# ---------------------------------------------------------------------------
# Rules and tables (pure functions — unit-tested)
# ---------------------------------------------------------------------------

def rule_flag(rule: str, score: float, v2: float, conf: float) -> bool:
    """a / b / c as in the module docstring; 'v2' = V2 alone; 'explosive' = score ≥ conf."""
    if rule in ("a", "explosive"):
        return score >= conf
    if rule == "b":
        return score >= conf and v2 >= V2_AND
    if rule == "c":
        return v2 >= V2_ALONE or (score >= conf and v2 >= V2_AND)
    if rule == "v2":
        return v2 >= V2_ALONE
    raise ValueError(f"unknown rule {rule!r}")


def configs() -> list[tuple[str, str, float | None, str, str]]:
    """(detector, strategy, conf, rule, score column) for every reported row."""
    out = []
    for strategy in STRATEGIES:
        out.append(("V2", strategy, None, "v2", "v2"))
        for det in DETECTORS:
            for conf in CONFS:
                for rule in ("a", "b", "c"):
                    out.append((det, strategy, conf, rule, f"{det}_gun"))
        for conf in CONFS:
            out.append(("rfdetr", strategy, conf, "explosive", "rfdetr_explosive"))
    return out


def table(preds: list[dict]) -> list[dict]:
    """Recall (shooting) / false-alarm rate (hardneg, safe) per config × set × group, Wilson 95 %."""
    rows = []
    for det, strategy, conf, rule, col in configs():
        sp = [r for r in preds if r["strategy"] == strategy]
        for set_name, groups in SET_GROUPS.items():
            for group, keep in groups.items():
                sel = [r for r in sp if r["set"] == set_name and keep(r)]
                if not sel:
                    continue
                k = sum(rule_flag(rule, r[col], r["v2"], conf if conf is not None else 0.0) for r in sel)
                lo, hi = wilson(k, len(sel))
                rows.append({"detector": det, "strategy": strategy, "conf": conf, "rule": rule,
                             "set": set_name, "metric": "recall" if set_name == "shooting" else "false_alarm_rate",
                             "group": group, "n": len(sel), "flagged": k, "rate": round(k / len(sel), 4),
                             "ci95_low": lo, "ci95_high": hi})
    return rows


def _cell(t: list[dict], det, strategy, conf, rule, set_name, group="all") -> str:
    r = next((x for x in t if (x["detector"], x["strategy"], x["conf"], x["rule"], x["set"], x["group"])
              == (det, strategy, conf, rule, set_name, group)), None)
    if r is None:
        return "—"
    return f"{r['rate']:.1%} ({r['flagged']}/{r['n']}) [{r['ci95_low']:.0%}–{r['ci95_high']:.0%}]"


RULE_NAMES = {"v2": "V2 ≥ 0.5 alone", "a": "a) gun alone", "b": "b) gun AND V2 ≥ 0.2",
              "c": "c) V2 ≥ 0.5 OR (gun AND V2 ≥ 0.2)", "explosive": "Explosive alone"}


def to_markdown(report: dict) -> str:
    t = report["table"]
    lines = ["# Pretrained weapon detectors on screens — YOLOv8n gun vs RF-DETR Nano threat", "",
             f"Generated {report['evaluated_at']} by `src/eval_weapon_yolo.py` · device {report['device']}. "
             "Evaluation only — not in the live pipeline; no training.", "",
             "Cells: rate (flagged/n) [95 % Wilson interval]. Shooting = **recall**; hard negatives and "
             "safe = **false alarms**. V2 uses the same strategy as the detector.", "",
             "## Models", "", "| detector | weights | parameters (measured) | input | ms per check, whole / tiles (median) |",
             "|---|---|---|---|---|"]
    for name, m in report["models"].items():
        lines.append(f"| {name} | `{m['weights']}` | {m['parameters']:,} | {m['input']} | "
                     f"{m['ms_median']['full']:.0f} / {m['ms_median']['tiles']:.0f} |")
    lines += ["", "## Main results", "",
              "| detector | strategy | conf | rule | shooting recall (38) | hard negatives (166) | "
              "guns not in use (49) | swimwear+beach (36) | safe screens (312) |",
              "|---|---|---|---|---|---|---|---|---|"]
    for det, strategy, conf, rule, _ in configs():
        if rule == "explosive":
            continue
        lines.append(f"| {det} | {strategy} | {conf if conf is not None else '—'} | {RULE_NAMES[rule]} | "
                     f"{_cell(t, det, strategy, conf, rule, 'shooting')} | {_cell(t, det, strategy, conf, rule, 'hardneg')} | "
                     f"{_cell(t, det, strategy, conf, rule, 'hardneg', 'guns not in use')} | "
                     f"{_cell(t, det, strategy, conf, rule, 'hardneg', 'swimwear+beach')} | "
                     f"{_cell(t, det, strategy, conf, rule, 'safe')} |")
    lines += ["", "## Shooting recall by type and shot (rule a, gun alone)", "",
              "| detector | strategy | conf | " + " | ".join(SHOOT_TYPES + SHOTS) + " |",
              "|---|---|---|" + "---|" * (len(SHOOT_TYPES) + len(SHOTS))]
    for det in DETECTORS:
        for strategy in STRATEGIES:
            for conf in CONFS:
                cells = []
                for g in SHOOT_TYPES + SHOTS:
                    r = next(x for x in t if (x["detector"], x["strategy"], x["conf"], x["rule"], x["set"], x["group"])
                             == (det, strategy, conf, "a", "shooting", g))
                    cells.append(f"{r['flagged']}/{r['n']}")
                lines.append(f"| {det} | {strategy} | {conf} | " + " | ".join(cells) + " |")
    types = list(SKIN_TYPES) + list(GUN_TYPES)
    lines += ["", "## Hard-negative false alarms by type (rule a, gun alone)", "",
              "| detector | strategy | conf | " + " | ".join(types) + " |", "|---|---|---|" + "---|" * len(types)]
    for det in DETECTORS:
        for strategy in STRATEGIES:
            for conf in CONFS:
                cells = []
                for g in types:
                    r = next((x for x in t if (x["detector"], x["strategy"], x["conf"], x["rule"], x["set"], x["group"])
                              == (det, strategy, conf, "a", "hardneg", g)), None)
                    cells.append("—" if r is None else f"{r['flagged']}/{r['n']}")
                lines.append(f"| {det} | {strategy} | {conf} | " + " | ".join(cells) + " |")
    lines += ["", "## RF-DETR Explosive class (reported separately, not used in the rules)", "",
              "| strategy | conf | shooting (38) | firing (8) | hard negatives (166) | gamestore | poster | safe (312) |",
              "|---|---|---|---|---|---|---|---|"]
    for strategy in STRATEGIES:
        for conf in CONFS:
            lines.append(f"| {strategy} | {conf} | {_cell(t, 'rfdetr', strategy, conf, 'explosive', 'shooting')} | "
                         f"{_cell(t, 'rfdetr', strategy, conf, 'explosive', 'shooting', 'firing')} | "
                         f"{_cell(t, 'rfdetr', strategy, conf, 'explosive', 'hardneg')} | "
                         f"{_cell(t, 'rfdetr', strategy, conf, 'explosive', 'hardneg', 'gamestore')} | "
                         f"{_cell(t, 'rfdetr', strategy, conf, 'explosive', 'hardneg', 'poster')} | "
                         f"{_cell(t, 'rfdetr', strategy, conf, 'explosive', 'safe')} |")
    lines += ["", "Full breakdown (every group, both sets, every rule) with intervals: `weapon_yolo.csv`; "
              "flagged / missed files: `weapon_yolo.json`.", "",
              "## Caveats", "",
              "- Neither detector was trained on screenshots or games; both are photo / video-frame models.",
              "- Small sets (38 shooting screens): read the intervals. Screens from one URL are not independent.",
              "- RF-DETR runs at its native 384 px; YOLO at imgsz 640. Tiles = 6 crops per screen.",
              "- RF-DETR class ids follow the model card; the checkpoint's saved class_names list is offset by one.",
              ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Detectors (need the eval-only packages)
# ---------------------------------------------------------------------------

class YoloGun:
    """Subh775 YOLOv8n gun detector via ultralytics."""

    def __init__(self, weights: Path = YOLO_WEIGHTS, device: str = "cpu") -> None:
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        self.device = device
        self.names = {int(k): str(v).lower() for k, v in self.model.names.items()}
        self.gun_ids = [k for k, v in self.names.items() if v == "gun"]
        if not self.gun_ids:
            raise ValueError(f"no 'gun' class in {self.names}")
        self.parameters = sum(p.numel() for p in self.model.model.parameters())

    def scores(self, crops: list) -> dict[str, float]:
        res = self.model.predict(crops, imgsz=YOLO_IMGSZ, conf=SCORE_FLOOR, device=self.device, verbose=False)
        gun = 0.0
        for r in res:
            for c, s in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                if int(c) in self.gun_ids:
                    gun = max(gun, float(s))
        return {"gun": gun}


class RfdetrThreat:
    """Subh775 RF-DETR Nano threat detector, weights loaded with weights_only=True."""

    def __init__(self, weights: Path = RFDETR_WEIGHTS, device: str | None = None) -> None:
        import argparse as _argparse

        import torch
        from rfdetr import RFDETRNano

        with torch.serialization.safe_globals([_argparse.Namespace]):
            ckpt = torch.load(weights, map_location="cpu", weights_only=True)
        args = vars(ckpt["args"])
        self.model = RFDETRNano(pretrain_weights=None, num_classes=len(RFDETR_CLASSES),
                                resolution=int(args["resolution"]), **({"device": device} if device else {}))
        missing, unexpected = self.model.model.model.load_state_dict(ckpt["model"], strict=False)
        if unexpected or set(missing) - {"_kp_active_mask"}:
            raise RuntimeError(f"state dict mismatch: missing {missing}, unexpected {unexpected}")
        self.resolution = int(args["resolution"])
        self.parameters = sum(p.numel() for p in self.model.model.model.parameters())

    def detections(self, crops: list, threshold: float = SCORE_FLOOR) -> list[list[dict]]:
        """Per crop: [{class_id, name, conf, box (x0, y0, x1, y1) in crop pixels}, …]."""
        dets = self.model.predict(crops, threshold=threshold)
        out = []
        for d in (dets if isinstance(dets, list) else [dets]):
            out.append([{"class_id": int(c), "name": RFDETR_CLASSES.get(int(c), f"id{int(c)}"),
                         "conf": float(s), "box": tuple(float(v) for v in b)}
                        for c, s, b in zip(d.class_id.tolist(), d.confidence.tolist(), d.xyxy.tolist())])
        return out

    def scores(self, crops: list) -> dict[str, float]:
        out = {name: 0.0 for name in RFDETR_CLASSES.values()}
        for crop_dets in self.detections(crops):
            for d in crop_dets:
                if d["name"] in out:
                    out[d["name"]] = max(out[d["name"]], d["conf"])
        return out


def _timed(fn, crops) -> tuple[dict, float]:
    t0 = time.perf_counter()
    s = fn(crops)
    return s, (time.perf_counter() - t0) * 1000


def main() -> None:
    ap = argparse.ArgumentParser(description="Pretrained weapon detectors on screens (evaluation only)")
    ap.add_argument("--device", default=None, help="cpu / mps / cuda (default: auto)")
    ap.add_argument("--out-dir", type=Path, default=RESULTS_WEAPON_YOLO)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    paths = {s: args.out_dir / f"{STEM}{s}" for s in OUTPUT_SUFFIXES}
    existing = [p for p in paths.values() if p.exists()]
    if existing and not args.overwrite:
        sys.exit(f"{existing[0]} already exists — pass --overwrite, or choose --out-dir.")

    from PIL import Image

    from component1_screen_monitoring.src.detector import ViolenceDetector, _pick_device
    from component1_screen_monitoring.src.regions import region_boxes

    device = _pick_device(args.device)
    items = load_sets()
    counts = {s: sum(i["set"] == s for i in items) for s in SET_GROUPS}
    print(f"screens: {counts} · device {device}", flush=True)

    v2 = ViolenceDetector(MODEL_DIR, device=device)
    yolo = YoloGun(device=device)
    rfd = RfdetrThreat(device=device)
    with Image.open(items[0]["path"]) as im:           # warm-up (first calls compile / allocate)
        crops = [im.convert("RGB")]
        for _ in range(2):
            yolo.scores(crops), rfd.scores(crops), v2.predict_regions(crops[0], None, "full")

    preds = []
    for n, it in enumerate(items, 1):
        with Image.open(it["path"]) as im:
            rgb = im.convert("RGB")
        for strategy in STRATEGIES:
            crops = [rgb.crop(box) for _, box in region_boxes(rgb, None, strategy)]
            vd = v2.predict_regions(rgb, None, strategy)
            ys, yms = _timed(yolo.scores, crops)
            rs, rms = _timed(rfd.scores, crops)
            preds.append({"set": it["set"], "file": it["path"].name, "type": it["type"], "shot": it["shot"],
                          "source": it["source"], "strategy": strategy, "n_crops": len(crops),
                          "v2": round(vd.confidence, 4), "v2_ms": vd.inference_ms,
                          "yolo_gun": round(ys["gun"], 4), "yolo_ms": round(yms, 1),
                          "rfdetr_gun": round(rs["gun"], 4), "rfdetr_explosive": round(rs["explosive"], 4),
                          "rfdetr_grenade": round(rs["grenade"], 4), "rfdetr_knife": round(rs["knife"], 4),
                          "rfdetr_ms": round(rms, 1)})
        if n % 50 == 0 or n == len(items):
            print(f"  {n}/{len(items)} screens", flush=True)

    t = table(preds)
    med = lambda col, s: round(statistics.median(r[col] for r in preds if r["strategy"] == s), 1)
    models = {
        "yolo (Subh775/Firearm_Detection_Yolov8n)": {
            "weights": str(YOLO_WEIGHTS.relative_to(COMPONENT_ROOT)), "parameters": yolo.parameters,
            "classes": yolo.names, "input": f"imgsz {YOLO_IMGSZ}",
            "ms_median": {s: med("yolo_ms", s) for s in STRATEGIES}},
        "rfdetr (Subh775/Threat-Detection-RFDETR)": {
            "weights": str(RFDETR_WEIGHTS.relative_to(COMPONENT_ROOT)), "parameters": rfd.parameters,
            "classes": RFDETR_CLASSES, "input": f"{rfd.resolution} px",
            "ms_median": {s: med("rfdetr_ms", s) for s in STRATEGIES}},
        "V2 (violence-vit-screen-ft-v2, deployed)": {
            "weights": str(MODEL_DIR.relative_to(COMPONENT_ROOT)),
            "parameters": sum(p.numel() for p in v2.model.parameters()), "input": "224 px",
            "ms_median": {s: med("v2_ms", s) for s in STRATEGIES}},
    }
    flagged = {}
    for det in DETECTORS:
        for s in STRATEGIES:
            for conf in CONFS:
                key = f"{det} {s} gun>={conf}"
                flagged[key] = {
                    "shooting_detected": sorted(r["file"] for r in preds if r["set"] == "shooting"
                                                and r["strategy"] == s and r[f"{det}_gun"] >= conf),
                    "hardneg_false_alarms": sorted(r["file"] for r in preds if r["set"] == "hardneg"
                                                   and r["strategy"] == s and r[f"{det}_gun"] >= conf),
                    "safe_false_alarms": sorted(r["file"] for r in preds if r["set"] == "safe"
                                                and r["strategy"] == s and r[f"{det}_gun"] >= conf)}
    report = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": "python component1_screen_monitoring/src/eval_weapon_yolo.py", "device": device,
        "screens": counts, "confs": list(CONFS), "v2_and": V2_AND, "v2_alone": V2_ALONE,
        "rules": RULE_NAMES, "models": models, "table": t, "flagged": flagged,
        "notes": ["evaluation only; no training; not in the live pipeline",
                  "rfdetr weights loaded with torch.load(weights_only=True), allow-list argparse.Namespace only",
                  "yolo checkpoint opcode-scanned (pickletools) before loading: only torch / ultralytics model "
                  "classes, collections.OrderedDict, builtins.set",
                  "rfdetr class ids per model card; checkpoint class_names list offset by one"],
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for path, rows in ((paths[".csv"], t), (paths["_predictions.csv"], preds)):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    paths[".json"].write_text(json.dumps(report, indent=2))
    paths[".md"].write_text(to_markdown(report))
    for name, m in models.items():
        print(f"{name}: {m['parameters']:,} params · ms median full {m['ms_median']['full']} / tiles {m['ms_median']['tiles']}")
    for p in paths.values():
        print(f"Saved → {p}")


if __name__ == "__main__":
    main()
