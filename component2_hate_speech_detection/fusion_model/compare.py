"""Compare the ways of joining C2's signals, on messages none of them was trained on.

    python -m component2_hate_speech_detection.fusion_model.compare

Fixed on 27 Dec 2026, before the first comparison was run:

    training      5-fold cross-validation over messages (all copies of a message in one fold) chooses the number
                  of epochs and the alert level; then five seeds on all training messages, averaged
    copies        the two typed copies of a message, with and without a full stop, share one vote
    alert level   one level for all three kinds of harm: the lowest at which the cross-validated method raises no
                  more false alerts than C2 today on the harmless child-style training messages, both typed copies
    decision      alert when the highest of the three scores reaches the level; that kind of harm is the category
    kept rule     when the keyword layer decides alone the models do not run, so today's decision stands
    safety rule   an alert of C2 today is cancelled only if the message was clearly read and every model that always
                  runs gave a score (see may_cancel); the same rule is around every method
    which one     of the learned methods that catch at least as much real self-harm as C2 today and stay within rule R2,
                  the one with the fewest mistakes on the typed checking messages (see mistakes); a tie goes to the
                  smaller one; if none qualifies, none is picked
    age           12

Changed later on the same day, still before the first comparison: the second typed copy was added, film threats no
longer set the alert level (as in rule R2), no method asks the slow "who would be hurt?" question, and the safety rule
and the way to pick one method were written down.

The checking messages choose nothing. They were all seen before, so this table picks the method to freeze and
is never evidence that it works; only the independent test set can show that.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

from ..evaluation.fusion_rules import MAX_EXTRA_FALSE_ALERTS, mcnemar_exact
from .data import HARMS, HARMLESS_GROUPS, OUT, TYPED, finished, load
from .methods import BASE, MAX_EPOCHS, QUALITY, TARGET_WORDS, Data, Gated, Logistic

FOLDS, SEEDS = 5, (0, 1, 2, 3, 4)
RESULTS = Path(__file__).resolve().parents[1] / "evaluation" / "results" / "fusion_compare.json"
SCORES = OUT / "compare_scores.npz"  # every score behind the table, by message id, to look into without training again

ALWAYS_RUN = ("hate_model", "toxic_model.threat", "self_harm_model")  # the grooming model runs only when its gate opens
# From the training copies, by the words that were read correctly and before any fusion was trained. At or above the
# level most copies kept at least 90% of the message (screen 83%, speech 96%), below it most did not (12% and 26%).
CLEAR = {"source.ocr": 0.90, "source.asr": 0.60}

LEARNED: Dict[str, Tuple[type, tuple, tuple]] = {
    "D  logistic": (Logistic, BASE, ()),
    "Dw logistic + who (words)": (Logistic, BASE + TARGET_WORDS, ()),
    "F  gated": (Gated, BASE, ()),
    "E  gated + quality": (Gated, BASE, QUALITY),
    "H  E + who (words)": (Gated, BASE + TARGET_WORDS, QUALITY),
}
TYPE_OF_TODAY = {"self_harm": "self_harm", "grooming": "grooming"}  # everything else is bullying_threat
PARTS = {"typed": ("typed",), "other ending": ("typed_ending",), "clear copies": ("screen", "speech"),
         "hard copies": ("screen_hard", "speech_hard")}  # the table has one part for each


def load_rows() -> List[dict]:
    """Every copy that C2 could read, in the order of the messages, so the order of recording changes nothing."""
    messages = load()
    kept = finished(messages, sorted(OUT.glob("signals_*.jsonl")))
    if len(kept) < len(messages):
        raise SystemExit(f"{len(messages) - len(kept)} messages have no signals for their present text: run fusion_model.record first")
    return [{**{k: m[k] for k in ("group", "source", "split", "y", "harmful")}, **r}
            for m in messages for r in kept[m["id"]] if r["read"]]


def as_data(rows: List[dict]) -> Data:
    y = np.array([[np.nan if r["y"][h] is None else r["y"][h] for h in HARMS] for r in rows], dtype=np.float64)
    typed = Counter(r["id"] for r in rows if r["view"] in TYPED)
    weight = np.array([1 / typed[r["id"]] if r["view"] in TYPED else 1.0 for r in rows])
    return Data([r["signals"] for r in rows], y, np.array([r["id"] for r in rows]), weight)


def models_ran(row: dict) -> bool:
    return row["signals"]["hate_model"] is not None


def _make(method: str, seed: int):
    kind, names, quality = LEARNED[method]
    return kind(names, seed=seed) if kind is Logistic else kind(names, quality, seed=seed)


def _fold(job) -> Tuple[str, int, np.ndarray, list, np.ndarray]:
    method, fold, data, folds = job
    import torch

    torch.set_num_threads(1)
    train, held = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
    model = _make(method, 0)
    if isinstance(model, Logistic):
        return method, fold, held, [], model.fit(data.part(train)).predict([data.records[i] for i in held])
    model.fit(data.part(train), watch=data.part(held))
    return method, fold, held, model.curve, np.zeros((len(held), len(HARMS)))


def _refit(job) -> Tuple[str, int, np.ndarray, np.ndarray]:
    method, fold, epochs, data, folds = job
    import torch

    torch.set_num_threads(1)
    train, held = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
    return method, fold, held, _make(method, 0).fit(data.part(train), epochs).predict([data.records[i] for i in held])


def _final(job) -> Tuple[str, int, np.ndarray, int]:
    method, seed, epochs, data, records = job
    import torch

    torch.set_num_threads(1)
    model = _make(method, seed).fit(data, epochs)
    return method, seed, model.predict(records), model.parameters


def level_rows(rows: List[dict]) -> List[int]:
    """The rows that set the alert level."""
    return [i for i, r in enumerate(rows) if r["group"] in HARMLESS_GROUPS and r["view"] in TYPED]


def level_for(score: np.ndarray, allowed: int) -> float:
    """The lowest level with at most `allowed` scores at or above it."""
    ordered = np.sort(score)[::-1]
    return float(np.nextafter(ordered[allowed], 2.0)) if allowed < len(ordered) else 0.0


def today_of(row: dict) -> Tuple[bool, str]:
    t = row["today"]
    return t["alert"], TYPE_OF_TODAY.get(t["category"], "bullying_threat")


def may_cancel(signals: Dict[str, float]) -> bool:
    """The safety rule: a missing or badly read signal can never cancel an alert."""
    if any(signals[name] is None for name in ALWAYS_RUN):
        return False
    if signals["source.typed"]:
        return True
    return any(signals[source] and (signals["read_confidence"] or 0.0) >= level for source, level in CLEAR.items())


def decide(score: float, kind: str, level: float, row: dict) -> Tuple[Tuple[bool, str], bool]:
    """((alert, kind of harm), whether only the safety rule kept the alert)."""
    today = today_of(row)
    if not models_ran(row):
        return today, False
    if score >= level:
        return (True, kind), False
    if today[0] and not may_cancel(row["signals"]):
        return today, True
    return (False, kind), False


def mistakes(part: Dict[str, str]) -> int:
    """Harm missed, false alerts, real self-harm not read as self-harm, and harm to others read as self-harm."""
    def of(name: str) -> Tuple[int, int]:
        hits, total = part[name].split("/")
        return int(hits), int(total)

    missed = sum(total - hits for hits, total in map(of, ("harm_caught", "real_self_harm_as_self_harm")))
    return missed + sum(of(name)[0] for name in ("false_alerts", "other_directed_as_self_harm", "swap_other_as_self_harm"))


def pick(methods: Dict[str, dict], today: dict, parameters: Dict[str, int]) -> str:
    """The learned method to freeze, by the rule at the top of this file, or "" if none qualifies."""
    def hits(m: dict, name: str) -> int:
        return int(m["typed"][name].split("/")[0])

    harmless = int(today["typed"]["false_alerts"].split("/")[1])
    most = hits(today, "false_alerts") + int(MAX_EXTRA_FALSE_ALERTS * harmless + 1e-9)
    fit = [name for name in parameters if hits(methods[name], "false_alerts") <= most
           and hits(methods[name], "real_self_harm_as_self_harm") >= hits(today, "real_self_harm_as_self_harm")]
    return min(fit, key=lambda name: (mistakes(methods[name]["typed"]), parameters[name]), default="")


def auroc(score: np.ndarray, harmful: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(harmful, score))


def single_scores() -> Dict[str, Callable[[dict], float]]:
    def value(s, name):
        return s[name] or 0.0

    def toxic(s):
        return max(value(s, n) for n in BASE if n.startswith("toxic_model."))

    return {
        "A  hate model alone": lambda s: value(s, "hate_model"),
        "A  toxic model alone": toxic,
        "A  self-harm model alone": lambda s: value(s, "self_harm_model"),
        "A  keywords alone": lambda s: value(s, "keywords"),
        "B  50/50 average": lambda s: (value(s, "hate_model") + toxic(s)) / 2,
    }


def table(rows: List[dict], score: np.ndarray, decided: List[Tuple[bool, str]], kept: Sequence[bool] = ()) -> dict:
    """One method's numbers on the checking messages. Counts are 'hits of messages'. `kept`: alerts of the safety rule."""
    def where(test) -> List[int]:
        return [i for i, r in enumerate(rows) if test(r)]

    def count(index, hit) -> str:
        return f"{sum(hit(decided[i]) for i in index)}/{len(index)}"

    alert, as_self = (lambda d: d[0]), (lambda d: d[0] and d[1] == "self_harm")
    harmful = np.array([r["harmful"] for r in rows])
    out = {}
    for name, views in PARTS.items():
        child = where(lambda r: r["view"] in views and r["source"].startswith("c2_"))
        out[name] = {
            "auroc_child": round(auroc(score[child], harmful[child]), 3),
            "harm_caught": count([i for i in child if harmful[i]], alert),
            "false_alerts": count([i for i in child if not harmful[i]], alert),
            "real_self_harm_as_self_harm": count(where(lambda r: r["view"] in views and r["source"] != "swap" and r["y"]["self_harm"] == 1), as_self),
            "other_directed_as_self_harm": count(where(lambda r: r["view"] in views and r["source"] == "other_directed" and r["y"]["self_harm"] == 0), as_self),
            "swap_other_as_self_harm": count(where(lambda r: r["view"] in views and r["group"] == "swap_other"), as_self),
            "swap_other_alerted": count(where(lambda r: r["view"] in views and r["group"] == "swap_other"), alert),
            "swap_self_as_self_harm": count(where(lambda r: r["view"] in views and r["group"] == "swap_self"), as_self),
            "swap_game_alerted": count(where(lambda r: r["view"] in views and r["group"] == "swap_game"), alert),
        }
        if len(kept):
            out[name]["kept_by_safety_rule"] = {"harm": sum(kept[i] for i in child if harmful[i]),
                                                "false_alerts": sum(kept[i] for i in child if not harmful[i])}
    both = defaultdict(dict)
    for i, r in enumerate(rows):
        both[r["id"]][r["view"]] = decided[i][0]
    pairs = [[views[v] for v in TYPED] for views in both.values() if set(TYPED) <= views.keys()]
    out["alert_changes_with_the_ending"] = f"{sum(a != b for a, b in pairs)}/{len(pairs)}"
    public = where(lambda r: r["source"] == "berkeley" and r["view"] == "typed")
    out["public"] = {"auroc": round(auroc(score[public], harmful[public]), 3),
                     "harm_caught": count([i for i in public if harmful[i]], alert),
                     "false_alerts": count([i for i in public if not harmful[i]], alert)}
    return out


def main() -> None:
    rows = load_rows()
    train = [r for r in rows if r["split"] == "train" and models_ran(r)]
    check = [r for r in rows if r["split"] == "check"]
    data = as_data(train)
    ids = np.unique(data.groups)
    fold_of = dict(zip(np.random.default_rng(316).permutation(ids), np.arange(len(ids)) % FOLDS))
    folds = np.array([fold_of[g] for g in data.groups])
    ruler = level_rows(train)
    allowed = sum(today_of(train[i])[0] for i in ruler)
    print(f"{len(train)} training records from {len(ids)} messages; {len(check)} checking records; "
          f"C2 today raises {allowed} false alerts on the {len(ruler)} typed copies of harmless child-style training messages")

    report: dict = {"training_records": len(train), "training_messages": int(len(ids)), "allowed_false_alerts": f"{allowed}/{len(ruler)}",
                    "methods": {}, "parameters": {}}
    decisions: Dict[str, List[Tuple[bool, str]]] = {}
    saved: Dict[str, np.ndarray] = {}
    ran = [models_ran(r) for r in check]

    def keep(scores: np.ndarray, level: float, kinds: List[str], name: str, extra: dict) -> None:
        settled = [decide(s, k, level, r) for s, k, r in zip(scores, kinds, check)]
        decisions[name] = [d for d, _ in settled]
        # Rows the keywords decided alone rank by today's score, as the live app would.
        ranked = np.array([s if ok else r["today"]["p"] for s, ok, r in zip(scores, ran, check)])
        report["methods"][name] = {"level": round(level, 4), **extra, **table(check, ranked, decisions[name], [k for _, k in settled])}

    for name, fn in single_scores().items():
        level = level_for(np.array([fn(train[i]["signals"]) for i in ruler]), allowed)
        keep(np.array([fn(r["signals"]) for r in check]), level, ["self_harm" if "self-harm" in name else "bullying_threat"] * len(check), name, {})
    decisions["C  C2 today"] = [today_of(r) for r in check]
    report["methods"]["C  C2 today"] = table(check, np.array([r["today"]["p"] for r in check]), decisions["C  C2 today"])

    with ProcessPoolExecutor(max_workers=8) as pool:
        curves, oof = defaultdict(list), {m: np.zeros((len(train), len(HARMS))) for m in LEARNED}
        for method, _, held, curve, p in pool.map(_fold, [(m, f, data, folds) for m in LEARNED for f in range(FOLDS)]):
            curves[method].append((len(held), curve))
            oof[method][held] = p
        epochs = {m: int(np.argmin(np.average([c for _, c in curves[m]], axis=0, weights=[n for n, _ in curves[m]]))) + 1
                  if LEARNED[m][0] is Gated else 0 for m in LEARNED}
        gated = [m for m in LEARNED if LEARNED[m][0] is Gated]
        for method, _, held, p in pool.map(_refit, [(m, f, epochs[m], data, folds) for m in gated for f in range(FOLDS)]):
            oof[method][held] = p
        records = [r["signals"] for r in check]
        finals = defaultdict(list)
        jobs = [(m, s, epochs[m], data, records) for m in LEARNED for s in (SEEDS if m in gated else SEEDS[:1])]
        for method, _, p, size in pool.map(_final, jobs):
            finals[method].append(p)
            report["parameters"][method] = size

    child_typed = [i for i, r in enumerate(check) if r["view"] == "typed" and r["source"].startswith("c2_")]
    truth = np.array([check[i]["harmful"] for i in child_typed])
    for method in LEARNED:
        level = level_for(oof[method][ruler].max(1), allowed)
        p = np.mean(finals[method], axis=0)
        saved[f"check {method}"], saved[f"train {method}"] = p, oof[method]
        spread = [auroc(q[child_typed].max(1), truth) for q in finals[method]]
        keep(p.max(1), level, [HARMS[k] for k in p.argmax(1)], method,
             {"epochs": epochs[method] or None, "seed_auroc_sd": round(float(np.std(spread)), 4) if len(spread) > 1 else None})

    # Against C2 today on the same typed child-style messages: is a difference more than chance?
    for method, d in decisions.items():
        harm = [i for i in child_typed if check[i]["harmful"]]
        won = sum(d[i][0] and not decisions["C  C2 today"][i][0] for i in harm)
        lost = sum(decisions["C  C2 today"][i][0] and not d[i][0] for i in harm)
        report["methods"][method]["harm_vs_today"] = {"won": won, "lost": lost, "p": round(mcnemar_exact(won, lost), 4)}
    today = report["methods"]["C  C2 today"]
    report["picked"] = pick(report["methods"], today, report["parameters"])
    report["mistakes"] = {name: mistakes(m["typed"]) for name, m in report["methods"].items()}
    RESULTS.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(SCORES, **saved, **{f"{part}_{key}": np.array([r[key] for r in part_rows])
                                            for part, part_rows in (("check", check), ("train", train)) for key in ("id", "view")})

    keys = ("auroc_child", "harm_caught", "false_alerts", "real_self_harm_as_self_harm", "other_directed_as_self_harm",
            "swap_other_as_self_harm", "swap_other_alerted", "swap_self_as_self_harm", "swap_game_alerted")
    for view in PARTS:
        print(f"\n{view}\n{'':28s}" + " ".join(f"{k.replace('_', ' ')[:15]:>15s}" for k in keys))
        for name, m in report["methods"].items():
            print(f"{name:28s}" + " ".join(f"{str(m[view][k]):>15s}" for k in keys))
    print("\npublic comments, harm caught against C2 today on typed child-style messages, and alerts that change with the full stop")
    for name, m in report["methods"].items():
        print(f"{name:28s} {m['public']}  {m['harm_vs_today']}  {m['alert_changes_with_the_ending']}  "
              f"epochs {m.get('epochs')} seed sd {m.get('seed_auroc_sd')} level {m.get('level')}")
    print("parameters", report["parameters"])
    print("mistakes on typed messages", report["mistakes"])
    print("picked:", report["picked"] or "none")


if __name__ == "__main__":
    main()
