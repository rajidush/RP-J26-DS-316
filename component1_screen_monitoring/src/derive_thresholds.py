"""
derive_thresholds.py — Thresholds derived on VALIDATION data by published criteria, reported
on separate TEST data. Evaluation only: the live thresholds in config.py are NOT changed.

Hand-set live rule before 2026-12-19: V2 blur ≥ 0.5, V2 block ≥ 0.85, weapon-only (RF-DETR gun) blur ≥ 0.7,
adult block ≥ 0.8. All scores are whole screen (the live default mode).

1. Violence V2
   validation  the fine-tune's screen VAL split (screen_train.csv split=val, whole-screen
               composites only: 112 violent / 112 safe; the 854 val tiles are crops, not
               what the live mode classifies) — scored here with the deployed V2.
   test        the 520 screen test set (208 violent composites, 312 safe), saved V2 scores
               (results/09_weapon_yolo/: weapon_rule_predictions.csv + weapon_yolo_predictions.csv).
   blur        (a) 0.5 — Bayes rule with equal costs (Elkan 2001): flag when P ≥ c10/(c10+c01) = 0.5
               (b) max F1 on validation
               (c) Youden's J = TPR − FPR, maximised on validation (Youden 1950)
   block       Neyman–Pearson (Neyman & Pearson 1933; Scott & Nowak 2005): the lowest t with
               FPR(t) on SAFE validation screens ≤ α, α = 1 % and 2 %.
2. Weapon and adult — the 38 shooting, 166 hard-negative and 312 safe screens are split by
   WEBSITE into validation / test halves (one split over all three sets, so no website is in
   both halves; stratified by set × type, seed SEED).
   weapon      Neyman–Pearson, α = 5 % on safe + hard-negative validation screens. Three
               readings of "false alarms" for the rule V2 ≥ 0.5 OR gun ≥ t:
                 rule   FPR of the whole OR rule (infeasible if V2 alone already exceeds α)
                 gun    FPR of gun ≥ t alone (the weapon detector's own budget)
                 added  FPR of screens flagged by the gun but NOT by V2 (the false alarms the
                        gun adds to V2)
               Test: recall on the shooting test half, false alarms on safe + hard-negative test.
   adult       Neyman–Pearson, α = 1 % on safe + hard-negative validation screens. There are no
               adult positives (none collected, by policy), so recall cannot be measured.

Thresholds are searched on a 0.01 grid (0.01 … 0.99); ties → the lowest threshold. 95 %
intervals are Wilson. The two-threshold blur / block scheme is a reject-option / three-way
decision (Chow 1970; Yao 2010): below blur → allow, between → blur, above block → block.

Writes results/11_thresholds/thresholds.csv, .json, .md, split.csv, v2_val_scores.csv
(no overwrite without --overwrite; --from-scores reuses v2_val_scores.csv, no model run).

Usage
-----
    python component1_screen_monitoring/src/derive_thresholds.py [--device mps] [--overwrite]
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from component1_screen_monitoring.src.config import (MODEL_DIR, RESULTS_ADULT_FALSE_ALARMS, RESULTS_DIR,
                                                    RESULTS_HARDNEG_EVAL, RESULTS_WEAPON_YOLO, SCREENS_DIR)
from component1_screen_monitoring.src.eval_shooting import wilson

OUT_DIR = RESULTS_DIR / "11_thresholds"
SEED = 7
GRID = tuple(round(i / 100, 2) for i in range(1, 100))
BLOCK_ALPHAS = (0.01, 0.02)
WEAPON_ALPHA = 0.05
ADULT_ALPHA = 0.01
WEAPON_READINGS = ("rule", "gun", "added")
#: The hand-set live values this derivation was compared with (config.py before 2026-12-19,
#: when block → 0.95 and adult → 0.50 were adopted). Fixed here so re-runs reproduce the report.
CURRENT = {"v2_blur": 0.5, "v2_block": 0.85, "weapon": 0.7, "adult": 0.8}
THRESHOLD = CURRENT["v2_blur"]                  # V2 blur used inside the weapon rule
WEAPON_GUN_THRESHOLD = CURRENT["weapon"]
ADULT_BLOCK_THRESHOLD = CURRENT["adult"]
REFERENCES = {
    "Elkan 2001": "C. Elkan, \"The Foundations of Cost-Sensitive Learning\", IJCAI 2001.",
    "Neyman & Pearson 1933": "J. Neyman, E. S. Pearson, \"On the Problem of the Most Efficient Tests of "
                             "Statistical Hypotheses\", Phil. Trans. R. Soc. A 231, 1933.",
    "Scott & Nowak 2005": "C. Scott, R. Nowak, \"A Neyman-Pearson Approach to Statistical Learning\", "
                          "IEEE Trans. Information Theory 51(11), 2005.",
    "Youden 1950": "W. J. Youden, \"Index for Rating Diagnostic Tests\", Cancer 3(1), 1950.",
    "Chow 1970": "C. K. Chow, \"On Optimum Recognition Error and Reject Tradeoff\", IEEE Trans. "
                 "Information Theory 16(1), 1970.",
    "Yao 2010": "Y. Yao, \"Three-way decisions with probabilistic rough sets\", Information Sciences "
                "180(3), 2010.",
}


# ---------------------------------------------------------------------------
# Criteria (pure)
# ---------------------------------------------------------------------------

def rate(scores: list[float], t: float) -> float:
    return sum(s >= t for s in scores) / len(scores) if scores else 0.0


def np_threshold(neg: list[float], alpha: float, grid=GRID) -> float | None:
    """Neyman–Pearson: the lowest t with FPR(t) = share of negatives ≥ t at most alpha; None if none."""
    return next((t for t in grid if rate(neg, t) <= alpha + 1e-12), None)


def f1_at(pos: list[float], neg: list[float], t: float) -> float:
    tp, fp = sum(s >= t for s in pos), sum(s >= t for s in neg)
    fn = len(pos) - tp
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def max_f1_threshold(pos: list[float], neg: list[float], grid=GRID) -> float:
    best = max(f1_at(pos, neg, t) for t in grid)
    return next(t for t in grid if f1_at(pos, neg, t) == best)


def youden_threshold(pos: list[float], neg: list[float], grid=GRID) -> float:
    j = {t: rate(pos, t) - rate(neg, t) for t in grid}
    best = max(j.values())
    return next(t for t in grid if j[t] == best)


def site_of(url: str) -> str:
    """Registrable domain: 'https://www.bbc.co.uk/x' → 'bbc.co.uk', 'africa.espn.com' → 'espn.com'."""
    host = (urlparse(url).hostname or url).lower().removeprefix("www.")
    parts = host.split(".")
    if len(parts) >= 3 and parts[-2] in {"co", "com", "org", "gov", "ac", "net", "edu"} and len(parts[-1]) == 2:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def split_by_site(items: list[dict], seed: int = SEED) -> dict[str, str]:
    """
    site → "val" / "test". Each site goes to ONE half. Sites are grouped by their main stratum
    (set:type, most common among its screens), shuffled with *seed*, then — largest first —
    each goes to the half with fewer screens of that stratum so far (tie: fewer overall, then val).
    """
    by_site: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_site[it["site"]].append(it)
    stratum_of = {s: Counter(i["stratum"] for i in its).most_common(1)[0][0] for s, its in by_site.items()}
    rng = random.Random(seed)
    half: dict[str, str] = {}
    total = Counter()
    for stratum in sorted(set(stratum_of.values())):
        sites = sorted(s for s in by_site if stratum_of[s] == stratum)
        rng.shuffle(sites)
        sites.sort(key=lambda s: -len(by_site[s]))               # stable: shuffle breaks size ties
        count = Counter()
        for s in sites:
            h = min(("val", "test"), key=lambda h: (count[h], total[h], h != "val"))
            half[s] = h
            count[h] += len(by_site[s])
            total[h] += len(by_site[s])
    return half


def interval(k: int, n: int) -> dict:
    lo, hi = wilson(k, n) if n else (0.0, 0.0)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "ci95_low": lo, "ci95_high": hi}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _url_of_page() -> dict[str, str]:
    urls = {}
    for f in ("sources.csv", "train_sources.csv", "shooting_review.csv", "hardneg_review.csv"):
        p = SCREENS_DIR / f
        if p.exists():
            for r in csv.DictReader(open(p)):
                urls.setdefault(r["filename"], r["url"])
    return urls


def load_v2_test() -> tuple[list[float], list[float]]:
    """V2 whole-screen scores on the 520 test set: (208 violent, 312 safe)."""
    pos = [float(r["v2"]) for r in csv.DictReader(open(RESULTS_WEAPON_YOLO / "weapon_rule_predictions.csv"))
           if r["set"] == "violent"]
    neg = [float(r["v2"]) for r in csv.DictReader(open(RESULTS_WEAPON_YOLO / "weapon_yolo_predictions.csv"))
           if r["set"] == "safe" and r["strategy"] == "full"]
    return pos, neg


def load_part2() -> list[dict]:
    """Shooting / hard-negative / safe screens with site, stratum, v2, gun and adult scores."""
    urls = _url_of_page()
    background = {Path(r["filename"]).name: r["background"] for r in csv.DictReader(open(SCREENS_DIR / "composites.csv"))
                  if r["class"] != "violence"}
    adult = {(r["source"], Path(r["file"]).name): float(r["p_nsfw"])
             for r in csv.DictReader(open(RESULTS_ADULT_FALSE_ALARMS / "adult_false_alarms_predictions.csv"))}
    adult.update({("web", r["file"]): float(r["score"])
                  for r in csv.DictReader(open(RESULTS_HARDNEG_EVAL / "hardneg_eval_predictions.csv"))
                  if r["detector"] == "adult"})
    items = []
    for r in csv.DictReader(open(RESULTS_WEAPON_YOLO / "weapon_yolo_predictions.csv")):
        if r["strategy"] != "full":
            continue
        page = background[r["file"]] if r["source"] == "composite" else r["file"]
        typ = r["type"] or r["source"]
        items.append({"set": r["set"], "file": r["file"], "source": r["source"], "type": typ,
                      "shot": r["shot"], "site": site_of(urls[page]), "stratum": f"{r['set']}:{typ}",
                      "v2": float(r["v2"]), "gun": float(r["rfdetr_gun"]),
                      "adult": adult.get((r["source"], r["file"]))})
    return items


def load_v2_val(cache: Path, device: str | None, from_scores: bool) -> list[dict]:
    if from_scores:
        return [{**r, "label": int(r["label"]), "v2": float(r["v2"])} for r in csv.DictReader(open(cache))]
    from PIL import Image

    from component1_screen_monitoring.src.detector import ViolenceDetector

    rows = [r for r in csv.DictReader(open(SCREENS_DIR / "screen_train.csv"))
            if r["split"] == "val" and r["is_tile"] == "0"]
    det = ViolenceDetector(MODEL_DIR, device=device)
    out = []
    for n, r in enumerate(rows, 1):
        with Image.open(SCREENS_DIR / r["path"]) as im:
            rgb = im.convert("RGB")
        out.append({"path": r["path"], "site": r["site"], "label": int(r["label"]),
                    "v2": round(det.predict_regions(rgb, None, "full").confidence, 4)})
        if n % 50 == 0 or n == len(rows):
            print(f"  {n}/{len(rows)} val composites", flush=True)
    with open(cache, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    return out


# ---------------------------------------------------------------------------
# Derivation
# ---------------------------------------------------------------------------

def derive_v2(val: list[dict], test_pos: list[float], test_neg: list[float]) -> list[dict]:
    pos = [r["v2"] for r in val if r["label"] == 1]
    neg = [r["v2"] for r in val if r["label"] == 0]
    blur = [("Bayes rule, equal costs", "Elkan 2001", "flag if P(violent) ≥ c10 / (c10 + c01) = 0.5", 0.5),
            ("max F1", "", "argmax_t F1(t) on validation", max_f1_threshold(pos, neg)),
            ("Youden's J", "Youden 1950", "argmax_t TPR(t) − FPR(t) on validation", youden_threshold(pos, neg))]
    rows = []
    for name, ref, formula, t in blur:
        rows.append(_row("v2_blur", name, ref, formula, t, pos, neg, test_pos, test_neg))
    for a in BLOCK_ALPHAS:
        t = np_threshold(neg, a)
        rows.append(_row("v2_block", f"Neyman–Pearson, α = {a:.0%}", "Neyman & Pearson 1933; Scott & Nowak 2005",
                         f"lowest t with FPR_val(t) ≤ {a:.0%} on safe validation screens", t, pos, neg, test_pos, test_neg))
    for kind in ("v2_blur", "v2_block"):
        rows.append(_row(kind, "current (hand-set)", "", "config.py before 2026-12-19", CURRENT[kind], pos, neg, test_pos, test_neg))
    return rows


def _row(kind, criterion, ref, formula, t, val_pos, val_neg, test_pos, test_neg, extra=None) -> dict:
    r = {"threshold_for": kind, "criterion": criterion, "reference": ref, "formula": formula, "value": t,
         "current": CURRENT[kind.split(":")[0]]}
    if t is None:
        return {**r, "note": "infeasible: no t on the grid meets the constraint", **(extra or {})}
    vp = interval(sum(s >= t for s in val_pos), len(val_pos)) if val_pos else None
    vn = interval(sum(s >= t for s in val_neg), len(val_neg))
    tp = interval(sum(s >= t for s in test_pos), len(test_pos)) if test_pos else None
    tn = interval(sum(s >= t for s in test_neg), len(test_neg))
    return {**r, "val_recall": vp, "val_false_alarms": vn, "test_recall": tp, "test_false_alarms": tn,
            **(extra or {})}


def derive_part2(items: list[dict], half: dict[str, str]) -> tuple[list[dict], dict]:
    for it in items:
        it["half"] = half[it["site"]]
    neg = {h: [i for i in items if i["set"] in ("safe", "hardneg") and i["half"] == h] for h in ("val", "test")}
    shoot = {h: [i for i in items if i["set"] == "shooting" and i["half"] == h] for h in ("val", "test")}
    v2_ok = lambda i: i["v2"] >= THRESHOLD                                     # noqa: E731

    def fires(i, t, reading):
        gun = i["gun"] >= t
        return {"rule": v2_ok(i) or gun, "gun": gun, "added": gun and not v2_ok(i)}[reading]

    rows = []
    v2_alone_val = interval(sum(v2_ok(i) for i in neg["val"]), len(neg["val"]))
    for reading in WEAPON_READINGS:
        t = next((t for t in GRID if sum(fires(i, t, reading) for i in neg["val"]) / len(neg["val"]) <= WEAPON_ALPHA + 1e-12), None)
        rows.append(_weapon_row(f"Neyman–Pearson, α = 5 % ({reading})", t, reading, neg, shoot, fires))
    rows.append(_weapon_row("current (hand-set)", WEAPON_GUN_THRESHOLD, "rule", neg, shoot, fires))

    a_neg = {h: [i["adult"] for i in neg[h]] for h in neg}
    t = np_threshold(a_neg["val"], ADULT_ALPHA)
    for crit, ref, formula, thr in (
            ("Neyman–Pearson, α = 1 %", "Neyman & Pearson 1933; Scott & Nowak 2005",
             "lowest t with FPR_val(t) ≤ 1 % on safe + hard-negative validation screens", t),
            ("current (hand-set)", "", "config.py before 2026-12-19", ADULT_BLOCK_THRESHOLD)):
        r = _row("adult", crit, ref, formula, thr, [], a_neg["val"], [], a_neg["test"],
                 {"note": "recall not measurable: no adult positives in any set (by policy)"})
        r["val_max_score"] = max(a_neg["val"])
        r["test_max_score"] = max(a_neg["test"])
        rows.append(r)
    info = {"v2_alone_val_false_alarms": v2_alone_val,
            "v2_alone_test_false_alarms": interval(sum(v2_ok(i) for i in neg["test"]), len(neg["test"]))}
    return rows, info


def _weapon_row(criterion, t, reading, neg, shoot, fires) -> dict:
    formula = {"rule": "lowest t with FPR_val(V2 ≥ 0.5 OR gun ≥ t) ≤ 5 %",
               "gun": "lowest t with FPR_val(gun ≥ t) ≤ 5 %",
               "added": "lowest t with FPR_val(gun ≥ t AND V2 < 0.5) ≤ 5 %"}[reading]
    r = {"threshold_for": "weapon", "criterion": criterion,
         "reference": "" if criterion.startswith("current") else "Neyman & Pearson 1933; Scott & Nowak 2005",
         "formula": "config.py before 2026-12-19" if criterion.startswith("current") else formula, "value": t,
         "current": WEAPON_GUN_THRESHOLD, "reading": reading}
    if t is None:
        return {**r, "note": "infeasible: V2 ≥ 0.5 alone already exceeds 5 % on the validation negatives"}
    ev = lambda its, rd: interval(sum(fires(i, t, rd) for i in its), len(its))        # noqa: E731
    return {**r, "val_false_alarms": ev(neg["val"], reading),
            **{f"val_false_alarms_{rd}": ev(neg["val"], rd) for rd in WEAPON_READINGS},
            "val_recall": ev(shoot["val"], "rule"),
            "test_recall": ev(shoot["test"], "rule"), "test_false_alarms": ev(neg["test"], "rule"),
            "test_false_alarms_gun_alone": ev(neg["test"], "gun"), "test_recall_gun_alone": ev(shoot["test"], "gun"),
            "test_recall_by_type": {g: ev([i for i in shoot["test"] if g in (i["type"], i["shot"])], "rule")
                                    for g in ("game", "movie", "news", "firing", "aiming")},
            "test_false_alarms_by_set": {s: ev([i for i in neg["test"] if i["set"] == s], "rule") for s in ("hardneg", "safe")}}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _c(x: dict | None) -> str:
    if not x:
        return "—"
    return f"{x['rate']:.1%} ({x['k']}/{x['n']}) [{x['ci95_low']:.1%}–{x['ci95_high']:.1%}]"


def to_markdown(rep: dict) -> str:
    rows, sp = rep["thresholds"], rep["split"]
    L = ["# Thresholds derived on validation data, reported on test data", "",
         f"Generated {rep['evaluated_at']} by `src/derive_thresholds.py`. Evaluation only — the live "
         "thresholds in `config.py` are unchanged. All scores are whole screen (the live default mode). "
         "Thresholds searched on a 0.01 grid, ties → lowest. Cells: rate (k/n) [95 % Wilson interval].", "",
         "Blur and block form a two-threshold reject-option / three-way decision (Chow 1970; Yao 2010): "
         "below the blur threshold → allow, between → blur, at or above the block threshold → block.", "",
         "## 1. Violence V2", "",
         f"Validation: the fine-tune's screen VAL split, whole-screen composites only "
         f"({rep['v2_val']['violent']} violent / {rep['v2_val']['safe']} safe; {rep['v2_val']['sites']} websites; "
         "val tiles excluded — the live mode does not classify tiles). Test: the 520 screen test set "
         "(208 violent composites, 312 safe screens). No website of the val split is in the test set "
         "(`results/04_screen_finetune/screen_train_leakage.json`).", "",
         "| threshold | criterion | formula | reference | value | val recall | val false alarms | test recall (208) | test false alarms (312) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in (x for x in rows if x["threshold_for"].startswith("v2")):
        L.append(f"| {r['threshold_for'].replace('v2_', 'V2 ')} | {r['criterion']} | {r['formula']} | {r['reference'] or '—'} | "
                 f"**{r['value']}** | {_c(r.get('val_recall'))} | {_c(r.get('val_false_alarms'))} | "
                 f"{_c(r.get('test_recall'))} | {_c(r.get('test_false_alarms'))} |")
    L += ["", "For a block threshold, recall = share of violent screens BLOCKED and false alarms = safe screens BLOCKED.", "",
          "## 2. Website split (weapon and adult)", "",
          f"One split over the shooting, hard-negative and safe screens: {sp['sites']} websites, each in ONE half "
          f"(seed {SEED}, stratified by set × type). Composite safe screens take the website of their background page.", "",
          "| set | type | val | test |", "|---|---|---|---|"]
    for (s, t), c in sorted(sp["counts"].items()):
        L.append(f"| {s} | {t} | {c['val']} | {c['test']} |")
    L += ["", "## 3. Weapon — rule V2 ≥ 0.5 OR RF-DETR gun ≥ t", "",
          f"Neyman–Pearson at α = 5 % on safe + hard-negative validation screens. V2 ≥ 0.5 alone already gives "
          f"{_c(rep['part2']['v2_alone_val_false_alarms'])} on those validation screens "
          f"(test {_c(rep['part2']['v2_alone_test_false_alarms'])}), so three readings of the constraint are reported. "
          "The two halves differ in V2's false alarms because websites cluster (whole sites move together); "
          "the shooting halves are 19 screens each, so the intervals are wide.", "",
          "| criterion | formula | value | val FA gun alone | val FA added by gun | val FA rule | val recall | "
          "test recall (shooting) | test FA rule (safe + hard neg.) | test FA gun alone |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in (x for x in rows if x["threshold_for"] == "weapon"):
        if r["value"] is None:
            L.append(f"| {r['criterion']} | {r['formula']} | **none** | {r['note']} | | | | | | |")
            continue
        L.append(f"| {r['criterion']} | {r['formula']} | **{r['value']}** | {_c(r['val_false_alarms_gun'])} | "
                 f"{_c(r['val_false_alarms_added'])} | {_c(r['val_false_alarms_rule'])} | {_c(r['val_recall'])} | "
                 f"{_c(r['test_recall'])} | {_c(r['test_false_alarms'])} | {_c(r['test_false_alarms_gun_alone'])} |")
    L += ["", "Test recall by group (rule):", "", "| criterion | value | game | movie | news | firing | aiming | test FA hard neg. | test FA safe |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in (x for x in rows if x["threshold_for"] == "weapon" and x["value"] is not None):
        b = r["test_recall_by_type"]
        L.append(f"| {r['criterion']} | {r['value']} | " + " | ".join(f"{b[g]['k']}/{b[g]['n']}" for g in b)
                 + f" | {_c(r['test_false_alarms_by_set']['hardneg'])} | {_c(r['test_false_alarms_by_set']['safe'])} |")
    L += ["", "## 4. Adult — block threshold", "",
          "| criterion | formula | value | val false alarms | test false alarms | highest score val / test |", "|---|---|---|---|---|---|"]
    for r in (x for x in rows if x["threshold_for"] == "adult"):
        L.append(f"| {r['criterion']} | {r['formula']} | **{r['value']}** | {_c(r['val_false_alarms'])} | "
                 f"{_c(r['test_false_alarms'])} | {r['val_max_score']:.3f} / {r['test_max_score']:.3f} |")
    L += ["", "**Recall cannot be measured**: no set contains adult content (none was collected, by policy). "
          "A Neyman–Pearson threshold only bounds false alarms; with no positives it does not trade them against "
          "missed detections, so the lowest such threshold says nothing about whether real adult content is caught.", "",
          "## References", ""]
    L += [f"- **{k}** — {v}" for k, v in REFERENCES.items()]
    return "\n".join(L + [""])


def main() -> None:
    ap = argparse.ArgumentParser(description="Derive thresholds on validation data, report on test data")
    ap.add_argument("--device", default=None)
    ap.add_argument("--from-scores", action="store_true", help="reuse v2_val_scores.csv (no model run)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    paths = {k: OUT_DIR / k for k in ("thresholds.csv", "thresholds.json", "thresholds.md", "split.csv")}
    if any(p.exists() for p in paths.values()) and not args.overwrite:
        sys.exit("outputs exist in results/11_thresholds — pass --overwrite.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    val = load_v2_val(OUT_DIR / "v2_val_scores.csv", args.device, args.from_scores)
    test_pos, test_neg = load_v2_test()
    rows = derive_v2(val, test_pos, test_neg)

    items = load_part2()
    missing_adult = [i["file"] for i in items if i["set"] != "shooting" and i["adult"] is None]
    if missing_adult:
        raise ValueError(f"no adult score for {missing_adult[:5]} …")
    half = split_by_site(items)
    p2_rows, p2_info = derive_part2(items, half)
    rows += p2_rows

    counts: dict = defaultdict(Counter)
    for i in items:
        counts[(i["set"], i["type"])][i["half"]] += 1
    rep = {"evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "command": "python component1_screen_monitoring/src/derive_thresholds.py", "seed": SEED, "grid": "0.01–0.99",
           "current": CURRENT,
           "v2_val": {"violent": sum(r["label"] == 1 for r in val), "safe": sum(r["label"] == 0 for r in val),
                      "sites": len({r["site"] for r in val})},
           "split": {"sites": len(half), "counts": {k: dict(v) for k, v in counts.items()},
                     "sites_in_both_halves": 0},
           "part2": p2_info, "thresholds": rows, "references": REFERENCES}
    with open(paths["split.csv"], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["set", "file", "source", "type", "shot", "site", "half"], extrasaction="ignore")
        w.writeheader(); w.writerows(items)
    flat = [{k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items()} for r in rows]
    keys = list(dict.fromkeys(k for r in flat for k in r))
    with open(paths["thresholds.csv"], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(flat)
    md_rep = {**rep, "split": {**rep["split"], "counts": {k: v for k, v in counts.items()}}}
    rep["split"]["counts"] = {f"{s}:{t}": dict(v) for (s, t), v in counts.items()}
    paths["thresholds.json"].write_text(json.dumps(rep, indent=2))
    paths["thresholds.md"].write_text(to_markdown(md_rep))
    for p in paths.values():
        print(f"Saved → {p}")


if __name__ == "__main__":
    main()
