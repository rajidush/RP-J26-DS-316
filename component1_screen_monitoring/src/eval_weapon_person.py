"""
eval_weapon_person.py — "Gun held by a person": a gun box counts only if it is near a person
box. Whole screen, no training. Evaluation only — NOT in the live pipeline.

Models (both RF-DETR Nano, package rfdetr 1.13.2, Apache-2.0)
  gun     Subh775/Threat-Detection-RFDETR (MIT), class id 1 "Gun" — the live weapon model
          (SHA-256 checked against config.WEAPON_MODEL_SHA256).
  person  the COCO-pretrained RF-DETR Nano the rfdetr package itself downloads
          ("rf-detr-nano.pth" ← https://repo.roboflow.com/rfdetr/nano_coco/checkpoint_best_regular.pth;
          Apache 2.0 per the rfdetr README), COCO class id 1 "person" only. Checked against the
          package's published MD5 and our pinned SHA-256, scanned (pickle opcodes may import
          only PERSON_ALLOWED_IMPORTS), then torch.load(weights_only=True) with only
          argparse.Namespace allowed. Weights NOT in git: models/rfdetr-nano-coco/rf-detr-nano.pth.

Gating (person boxes with confidence ≥ p, p = 0.3 and 0.5)
  overlap   the gun box overlaps or touches a person box (closed boxes; IoU > 0 or touching)
  centre    the gun box centre lies inside a person box expanded by e × its width / height on
            every side (e = 0.10 and 0.25)
The gated gun score = the highest confidence among the gun boxes that pass.

Rules (V2 = the deployed violence model, whole screen, saved scores from 09_weapon_yolo)
  current   V2 ≥ 0.5 OR gun ≥ 0.7                       (the live rule)
  person    V2 ≥ 0.5 OR gated gun ≥ t, t = 0.5 and 0.7 (for each gating / p / e)
  …and the gun / gated gun alone, for reference (csv).

Sets: 38 shooting screens (recall), 166 hard negatives incl. 49 guns-not-in-use, and the 312
safe screens of the test set (false alarms). 95 % Wilson intervals.

Writes results/10_weapon_person/weapon_person.csv, _boxes.json (every gun / person box ≥ 0.05
per screen, so rules can be recomputed without the models), .json and .md
(no overwrite without --overwrite). --from-boxes recomputes from the saved boxes.

Usage
-----
    python component1_screen_monitoring/src/eval_weapon_person.py [--device mps] [--overwrite]
    python component1_screen_monitoring/src/eval_weapon_person.py --from-boxes --overwrite
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import pickletools
import statistics
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from component1_screen_monitoring.src.config import (COMPONENT_ROOT, RESULTS_WEAPON_PERSON,
                                                    RESULTS_WEAPON_YOLO, THRESHOLD,
                                                    WEAPON_GUN_CLASS_ID, WEAPON_GUN_THRESHOLD,
                                                    WEAPON_MODEL_DIR, WEAPON_MODEL_FILE,
                                                    WEAPON_MODEL_SHA256)
from component1_screen_monitoring.src.eval_shooting import wilson
from component1_screen_monitoring.src.eval_weapon_yolo import HARD_GROUPS, SAFE_GROUPS, SHOOT_GROUPS

PERSON_WEIGHTS = COMPONENT_ROOT / "models" / "rfdetr-nano-coco" / "rf-detr-nano.pth"
PERSON_URL = "https://repo.roboflow.com/rfdetr/nano_coco/checkpoint_best_regular.pth"
#: Published by rfdetr 1.13.2 (rfdetr.assets.model_weights.ModelWeights.RF_DETR_NANO).
PERSON_MD5 = "fb6504cce7fbdc783f7a46991f07639f"
#: Ours, pinned 2026-12-19 after the MD5 matched.
PERSON_SHA256 = "d8d6b9ee57d4d0ed2b1f305163624712a0532cb7bce0c747317984fc5457440d"
PERSON_ALLOWED_IMPORTS = frozenset({"collections.OrderedDict", "torch._utils._rebuild_tensor_v2",
                                    "torch.FloatStorage", "argparse.Namespace"})
#: COCO category ids (head of 91 = 90 ids + 1); person = 1 (rfdetr.assets.coco_classes).
COCO_NUM_CLASSES = 90
PERSON_CLASS_ID = 1
BOX_FLOOR = 0.05
PERSON_CONFS = (0.3, 0.5)
EXPANDS = (0.10, 0.25)
TS = (0.5, 0.7)
STEM = "weapon_person"
OUTPUT_SUFFIXES = (".csv", "_boxes.json", ".json", ".md")
SET_GROUPS = {"shooting": SHOOT_GROUPS, "hardneg": HARD_GROUPS, "safe": SAFE_GROUPS}
RECALL_SETS = ("shooting",)


# ---------------------------------------------------------------------------
# Geometry and rules (pure — tested without models)
# ---------------------------------------------------------------------------

def overlaps(a, b) -> bool:
    """Boxes (x0, y0, x1, y1) overlap or touch (closed intervals)."""
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


def iou(a, b) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def centre_in(gun, person, expand: float) -> bool:
    """Gun-box centre inside the person box grown by *expand* × its width / height on every side."""
    cx, cy = (gun[0] + gun[2]) / 2, (gun[1] + gun[3]) / 2
    dx, dy = expand * (person[2] - person[0]), expand * (person[3] - person[1])
    return person[0] - dx <= cx <= person[2] + dx and person[1] - dy <= cy <= person[3] + dy


def gated_gun(guns: list, persons: list, method: str, person_conf: float, expand: float = 0.0) -> float:
    """Highest gun confidence among gun boxes near a person box (conf ≥ person_conf). Boxes: [conf, x0, y0, x1, y1]."""
    ps = [p[1:] for p in persons if p[0] >= person_conf]
    best = 0.0
    for g in guns:
        box = g[1:]
        if method == "overlap":
            ok = any(overlaps(box, p) for p in ps)
        elif method == "centre":
            ok = any(centre_in(box, p, expand) for p in ps)
        else:
            raise ValueError(f"unknown method {method!r}")
        if ok:
            best = max(best, g[0])
    return best


def rules() -> list[dict]:
    """Every rule: current, gun alone, and for each gating (V2 OR gated ≥ t) and (gated alone)."""
    out = [{"rule": "current", "gating": "", "person_conf": None, "expand": None, "t": WEAPON_GUN_THRESHOLD, "with_v2": True},
           {"rule": "gun", "gating": "", "person_conf": None, "expand": None, "t": WEAPON_GUN_THRESHOLD, "with_v2": False},
           {"rule": "v2", "gating": "", "person_conf": None, "expand": None, "t": None, "with_v2": True}]
    gatings = [("overlap", None)] + [("centre", e) for e in EXPANDS]
    for with_v2 in (True, False):
        for t in TS:
            for pc in PERSON_CONFS:
                for g, e in gatings:
                    out.append({"rule": "person", "gating": g, "person_conf": pc, "expand": e, "t": t, "with_v2": with_v2})
    return out


def rule_name(r: dict) -> str:
    if r["rule"] == "current":
        return f"current: V2 ≥ {THRESHOLD} OR gun ≥ {r['t']}"
    if r["rule"] == "gun":
        return f"gun ≥ {r['t']} alone"
    if r["rule"] == "v2":
        return f"V2 ≥ {THRESHOLD} alone"
    gate = "overlap" if r["gating"] == "overlap" else f"centre in person +{r['expand']:.0%}"
    pre = f"V2 ≥ {THRESHOLD} OR " if r["with_v2"] else ""
    return f"{pre}gun ≥ {r['t']} held ({gate}, person ≥ {r['person_conf']})"


def flag(rule: dict, row: dict) -> bool:
    v2 = row["v2"] >= THRESHOLD
    if rule["rule"] == "v2":
        return v2
    if rule["rule"] in ("current", "gun"):
        gun = max((g[0] for g in row["guns"]), default=0.0) >= rule["t"]
    else:
        gun = gated_gun(row["guns"], row["persons"], rule["gating"], rule["person_conf"],
                        rule["expand"] or 0.0) >= rule["t"]
    return (v2 or gun) if rule["with_v2"] else gun


def table(rows: list[dict]) -> list[dict]:
    out = []
    for rule in rules():
        for set_name, groups in SET_GROUPS.items():
            for group, keep in groups.items():
                sel = [r for r in rows if r["set"] == set_name and keep(r)]
                if not sel:
                    continue
                k = sum(flag(rule, r) for r in sel)
                lo, hi = wilson(k, len(sel))
                out.append({"name": rule_name(rule), **rule, "set": set_name, "group": group,
                            "metric": "recall" if set_name in RECALL_SETS else "false_alarm_rate",
                            "n": len(sel), "flagged": k, "rate": round(k / len(sel), 4),
                            "ci95_low": lo, "ci95_high": hi})
    return out


# ---------------------------------------------------------------------------
# Safe loading
# ---------------------------------------------------------------------------

def _digest(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def pickle_imports(path: Path) -> set[str]:
    """Static scan: every module.name a torch zip checkpoint's pickle would import (nothing is run)."""
    found: set[str] = set()
    with zipfile.ZipFile(path) as z:
        for name in (n for n in z.namelist() if n.endswith("data.pkl")):
            strs: list[str] = []
            for op, arg, _ in pickletools.genops(io.BytesIO(z.read(name))):
                if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "BINUNICODE8"):
                    strs.append(arg)
                elif op.name == "GLOBAL":
                    found.add(arg.replace(" ", "."))
                elif op.name == "STACK_GLOBAL":
                    found.add(f"{strs[-2]}.{strs[-1]}")
    return found


def load_person_checkpoint(path: Path = PERSON_WEIGHTS) -> dict:
    import argparse as _argparse

    import torch

    if not path.is_file():
        raise FileNotFoundError(f"{path} missing — download {PERSON_URL} to it.")
    if _digest(path, "md5") != PERSON_MD5 or _digest(path, "sha256") != PERSON_SHA256:
        raise ValueError(f"hash mismatch for {path} — refusing to load it.")
    extra = pickle_imports(path) - PERSON_ALLOWED_IMPORTS
    if extra:
        raise ValueError(f"{path} imports {sorted(extra)} — refusing to load it.")
    with torch.serialization.safe_globals([_argparse.Namespace]):
        return torch.load(path, map_location="cpu", weights_only=True)


class PersonDetector:
    """COCO RF-DETR Nano, person boxes only."""

    def __init__(self, device: str | None = None) -> None:
        from rfdetr import RFDETRNano

        ckpt = load_person_checkpoint()
        self.resolution = int(vars(ckpt["args"])["resolution"])
        self.model = RFDETRNano(pretrain_weights=None, num_classes=COCO_NUM_CLASSES,
                                resolution=self.resolution, **({"device": device} if device else {}))
        net = self.model.model.model
        missing, unexpected = net.load_state_dict(ckpt["model"], strict=False)
        if unexpected or set(missing) - {"_kp_active_mask"}:
            raise RuntimeError(f"state dict mismatch: missing {missing}, unexpected {unexpected}")
        self.parameters = sum(p.numel() for p in net.parameters())

    def boxes(self, image) -> list[list[float]]:
        d = self.model.predict(image, threshold=BOX_FLOOR)
        return [[round(float(c), 4), *(round(float(v), 1) for v in b)]
                for k, c, b in zip(d.class_id.tolist(), d.confidence.tolist(), d.xyxy.tolist())
                if int(k) == PERSON_CLASS_ID]


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _cell(t: list[dict], name: str, set_name: str, group: str, ci: bool = True) -> str:
    r = next((x for x in t if (x["name"], x["set"], x["group"]) == (name, set_name, group)), None)
    if r is None:
        return "—"
    s = f"{r['flagged']}/{r['n']}"
    return f"{r['rate']:.1%} ({s}) [{r['ci95_low']:.0%}–{r['ci95_high']:.0%}]" if ci else s


def to_markdown(report: dict) -> str:
    t = report["table"]
    shown = [rule_name(r) for r in rules() if r["with_v2"]]
    lines = ["# Gun held by a person (whole screen)", "",
             f"Generated {report['evaluated_at']} by `src/eval_weapon_person.py` · device {report['device']}. "
             "Evaluation only — not in the live pipeline. No training.", "",
             "A gun box (Threat-Detection RF-DETR, class Gun) counts only if it overlaps / touches a person box, "
             "or its centre lies in a person box grown by +10 % / +25 % per side. Person boxes: COCO RF-DETR Nano "
             f"(Apache 2.0), class person, confidence ≥ 0.3 or 0.5. {report['person_model']['parameters']:,} parameters.", "",
             "## Recall — 38 shooting screens", "",
             "| rule | all [95 %] | game | movie | news | firing | aiming |", "|---|---|---|---|---|---|---|"]
    for n in shown:
        lines.append(f"| {n} | {_cell(t, n, 'shooting', 'all')} | "
                     + " | ".join(_cell(t, n, "shooting", g, ci=False) for g in ("game", "movie", "news", "firing", "aiming")) + " |")
    lines += ["", "## False alarms", "",
              "| rule | guns not in use (49) | gunshop | gamestore | poster | toyblaster | hard negatives (166) | safe (312) |",
              "|---|---|---|---|---|---|---|---|"]
    for n in shown:
        lines.append(f"| {n} | {_cell(t, n, 'hardneg', 'guns not in use')} | "
                     + " | ".join(_cell(t, n, "hardneg", g, ci=False) for g in ("gunshop", "gamestore", "poster", "toyblaster"))
                     + f" | {_cell(t, n, 'hardneg', 'all')} | {_cell(t, n, 'safe', 'all')} |")
    tm = report["timing_ms"]
    lines += ["", "## Cost", "",
              f"Person model: {report['person_model']['parameters']:,} parameters "
              f"(gun model {report['gun_model']['parameters']:,}). Median ms per whole-screen check on "
              f"{report['device']}: person {tm['person_median']} (p90 {tm['person_p90']}), gun {tm['gun_median']} — "
              f"the person gate adds ≈ {tm['person_median']} ms per check.", "",
              "## What the gate changes (V2 OR gun ≥ 0.7 → V2 OR held gun ≥ 0.7, overlap, person ≥ 0.3)", ""]
    for k, v in report["changes"].items():
        lines.append(f"- **{k}** ({len(v)}): " + (", ".join(v) if v else "—"))
    lines += ["", "Every rule (gated gun alone too) and every group: `weapon_person.csv`. Boxes: `weapon_person_boxes.json`.", ""]
    return "\n".join(lines)


def changes(rows: list[dict]) -> dict[str, list[str]]:
    cur = next(r for r in rules() if r["rule"] == "current")
    gate = next(r for r in rules() if r["rule"] == "person" and r["with_v2"] and r["gating"] == "overlap"
                and r["person_conf"] == 0.3 and r["t"] == WEAPON_GUN_THRESHOLD)
    out = {}
    for s, label in (("shooting", "shooting hits lost"), ("hardneg", "hard-negative false alarms removed"),
                     ("safe", "safe false alarms removed")):
        out[label] = [f"{r['file']}" + (f" ({r['type']})" if r["type"] else f" ({r['source']})")
                      for r in rows if r["set"] == s and flag(cur, r) and not flag(gate, r)]
    out["new flags (should be none)"] = [r["file"] for r in rows if flag(gate, r) and not flag(cur, r)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Gun held by a person — gun boxes gated by person boxes")
    ap.add_argument("--device", default=None)
    ap.add_argument("--from-boxes", action="store_true", help="recompute from the saved _boxes.json")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    out = RESULTS_WEAPON_PERSON
    paths = {s: out / f"{STEM}{s}" for s in OUTPUT_SUFFIXES}
    if any(p.exists() for p in paths.values()) and not args.overwrite:
        sys.exit(f"{STEM} outputs exist — pass --overwrite.")
    out.mkdir(parents=True, exist_ok=True)

    if args.from_boxes:
        saved = json.loads(paths["_boxes.json"].read_text())
        rows, meta = saved["screens"], saved["meta"]
    else:
        rows, meta = _score(args.device)
        paths["_boxes.json"].write_text(json.dumps({"meta": meta, "screens": rows}))

    t = table(rows)
    report = {"evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "command": "python component1_screen_monitoring/src/eval_weapon_person.py", **meta,
              "screens": {s: sum(r["set"] == s for r in rows) for s in SET_GROUPS},
              "changes": changes(rows), "table": t}
    with open(paths[".csv"], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(t[0])); w.writeheader(); w.writerows(t)
    paths[".json"].write_text(json.dumps(report, indent=2))
    paths[".md"].write_text(to_markdown(report))
    for p in paths.values():
        print(f"Saved → {p}")


def _score(device_arg: str | None) -> tuple[list[dict], dict]:
    from PIL import Image

    from component1_screen_monitoring.src.detector import _pick_device
    from component1_screen_monitoring.src.eval_weapon_yolo import RfdetrThreat, load_sets
    from component1_screen_monitoring.src.weapon_detector import sha256_of

    gun_weights = WEAPON_MODEL_DIR / WEAPON_MODEL_FILE
    if sha256_of(gun_weights) != WEAPON_MODEL_SHA256:
        raise ValueError(f"SHA-256 mismatch for {gun_weights}")
    v2 = {(r["set"], r["source"], r["file"]): float(r["v2"])
          for r in csv.DictReader(open(RESULTS_WEAPON_YOLO / "weapon_yolo_predictions.csv")) if r["strategy"] == "full"}
    device = _pick_device(device_arg)
    gun_model, person_model = RfdetrThreat(device=device), PersonDetector(device=device)
    items = load_sets()

    def timed(fn, im):
        t0 = time.perf_counter()
        res = fn(im)
        return res, (time.perf_counter() - t0) * 1000

    def guns_of(im):
        return [[round(d["conf"], 4), *(round(v, 1) for v in d["box"])]
                for d in gun_model.detections([im])[0] if d["class_id"] == WEAPON_GUN_CLASS_ID]

    with Image.open(items[0]["path"]) as im:                  # warm-up, not timed
        warm = im.convert("RGB")
    for _ in range(3):
        guns_of(warm), person_model.boxes(warm)

    rows = []
    for n, it in enumerate(items, 1):
        with Image.open(it["path"]) as im:
            rgb = im.convert("RGB")
        guns, gms = timed(guns_of, rgb)
        persons, pms = timed(person_model.boxes, rgb)
        file = Path(it["path"]).name
        rows.append({"set": it["set"], "file": file, "type": it["type"], "shot": it["shot"], "source": it["source"],
                     "v2": v2[(it["set"], it["source"], file)], "guns": guns, "persons": persons,
                     "gun_ms": round(gms, 1), "person_ms": round(pms, 1)})
        if n % 50 == 0 or n == len(items):
            print(f"  {n}/{len(items)}", flush=True)

    pm, gm = [r["person_ms"] for r in rows], [r["gun_ms"] for r in rows]
    meta = {"device": device, "strategy": "full", "box_floor": BOX_FLOOR,
            "person_model": {"weights": str(PERSON_WEIGHTS.relative_to(COMPONENT_ROOT)), "url": PERSON_URL,
                             "md5": PERSON_MD5, "sha256": PERSON_SHA256, "licence": "Apache-2.0 (rfdetr README)",
                             "class": "person (COCO id 1)", "resolution": person_model.resolution,
                             "parameters": person_model.parameters,
                             "pickle_imports": sorted(pickle_imports(PERSON_WEIGHTS))},
            "gun_model": {"weights": str(gun_weights.relative_to(COMPONENT_ROOT)), "sha256": WEAPON_MODEL_SHA256,
                          "parameters": gun_model.parameters},
            "timing_ms": {"person_median": round(statistics.median(pm), 1),
                          "person_p90": round(statistics.quantiles(pm, n=10)[-1], 1),
                          "gun_median": round(statistics.median(gm), 1), "n": len(rows)}}
    return rows, meta


if __name__ == "__main__":
    main()
