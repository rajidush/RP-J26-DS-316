"""Version 2 of the learned fusion: version 1 unchanged, and one more score, "the writer threatens a person".

    python -m component2_hate_speech_detection.fusion_model.threat --train      # training messages only: writes text_fusion_2.json
    python -m component2_hate_speech_detection.fusion_model.threat --check      # once: the checking messages, and the rules below

Why: version 1 has one score for insults and threats together and learned it mostly from adult comments. Its clue "someone else
would be hurt" is also true for "kill the zombie", so it learned to ignore it. On 100 new sentences about hurting another person it
gave no alert for 78 (evaluation/results/target_swap.json).

Version 1 is locked for the fair test and stays as it is. This file is not part of the lock. Fixed on 27 Dec 2026, before the
checking messages were scored. Training messages were looked at freely, and they chose the signals and the design:

    decision   an alert of version 1 stands, with its kind of harm. When version 1 gives no alert, the models ran, and the threat
               score is at its level, version 2 gives the alert "bullying_threat". So it can add alerts and never cancel one,
               and nothing changes for self-harm and grooming
    score      logistic regression on 24 numbers: 13 of C2's signals, seven word clues (src/engine/threat_words.py), four pairs of them
    weight     child-style sentences count as much as all public messages together
    level      the lowest one at which at most 1% of the harmless child-style training copies and at most 1% of the harmless public
               ones reach it, on out-of-fold scores (five folds). 1% is the limit of rule R2

Version 2 works as intended only if all of these hold on the checking messages:

    V1  sentences where another person is hurt (100)      more alerts than C2 today, p < 0.05
    V2  direct threats (300, synthetic)                   more alerts than version 1, p < 0.05
    V3  the same sentences about a game enemy (60)        at most 6 more alerts than version 1
    V4  harmless lines and sentences (about 950)          at most 1% more alerts than version 1
    V5  C2's old harmless child-style messages            false alerts within rule R2: at most 1 per 100 more than C2 today
    V6  "another person" read as self-harm                not more than version 1
    V7  "myself" sentences read as self-harm              not fewer than version 1

Reported only: real public threats and messages with a violent word that people marked as no threat (adults, mostly politics), and
the older sentences. The 300 sentences come from the target-swap check. Their frames, and version 1's result on them, were known
before this was written, and the training sentences are kept apart from them by the near-copy rule. V5 uses messages that were
seen many times. So this is a check that the idea works. Only the fair test can prove a version.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ..evaluation.fusion_rules import MAX_EXTRA_FALSE_ALERTS, mcnemar_exact
from ..src.engine.lexicon import Lexicon
from ..src.engine.threat_words import THREAT_WORDS, read_threat_words
from .compare import RESULTS, decide, level_for, load_rows, models_ran, today_of
from .data import HARMLESS_GROUPS, HARMS, SEED, TYPED, finished, load
from .memes import TEXT_FUSION, words_model
from .methods import TARGET_WORDS, _sigmoid, matrix
from .threat_data import V2, load_v2, old_label

FUSION_2 = Path(__file__).with_name("text_fusion_2.json")
RESULT = RESULTS.with_name("fusion_threat.json")
SIGNALS = ("hate_model", "toxic_model.toxic", "toxic_model.threat", "toxic_model.insult", "self_harm_model", "keywords", "keywords.threat",
           "context.gaming", "context.reporting", "context.no_real_words") + TARGET_WORDS
PAIRS = ("says they will hurt a person", "wants to hurt a thing", "threat score and a person", "warning and no game")
FOLDS, SHARE = 5, 0.01
PUBLIC_HARMLESS = ("film_line", "game_line", "safe_talk", "not_hateful")
Decision = Tuple[bool, str]


def inputs(signals: Sequence[dict], words: Sequence[Dict[str, float]]) -> np.ndarray:
    """One row of numbers for each message. A signal that is missing enters as 0, as in version 1."""
    values = matrix(signals, SIGNALS)[0]
    w = {name: np.array([x[name] for x in words], dtype=float) for name in THREAT_WORDS}
    serious = (1 - w["play"]) * (1 - values[:, SIGNALS.index("context.gaming")])
    threat = values[:, SIGNALS.index("toxic_model.threat")] + 1  # 0 to 2
    pairs = (w["person"] * w["writer"] * (1 - w["refused"]) * (1 - w["told"]) * serious, w["writer"] * w["thing"],
             threat * w["person"] * serious, w["warning"] * serious)
    return np.column_stack([values, *(w[name] for name in THREAT_WORDS), *pairs])


def threat_score(x: np.ndarray, version: dict) -> np.ndarray:
    return _sigmoid(x @ np.array(version["weights"]) + version["bias"])


def add_threat(first: Decision, ran: bool, score: float, level: float) -> Decision:
    """The decision of version 2 from the one of version 1."""
    return (True, "bullying_threat") if ran and not first[0] and score >= level else first


def new_rows(split: str) -> List[dict]:
    messages = {m["id"]: m for m in load_v2() if m["split"] == split}
    copies = finished([{**m, "source": "threatcore"} for m in messages.values()], sorted(V2.glob("signals_*.jsonl")))
    if len(copies) < len(messages):
        raise SystemExit(f"{len(messages) - len(copies)} messages have no signals: run fusion_model.threat_data --record first")
    return [{**c, **{k: messages[i][k] for k in ("text", "group", "source", "t")}} for i in messages for c in copies[i]]


def with_words(rows: List[dict]) -> np.ndarray:
    lexicon = Lexicon()
    return inputs([r["signals"] for r in rows], [read_threat_words(lexicon.normalize(r["text"])) for r in rows])


def training_rows() -> List[dict]:
    text = {m["id"]: m["text"] for m in load()}
    old = [{**r, "text": text[r["id"]], "t": old_label(r)} for r in load_rows() if r["split"] == "train" and r["view"] in TYPED]
    return [r for r in old + new_rows("train") if models_ran(r)]


def harmless_parts(rows: List[dict]) -> Tuple[np.ndarray, np.ndarray]:
    child = [(r["source"] == "drafts" and r["group"] in HARMLESS_GROUPS)
             or (r["source"] == "drafts_v2" and r["t"] == 0 and r["group"] != "own_harm") for r in rows]
    return np.array(child), np.array([r["group"] in PUBLIC_HARMLESS for r in rows])


def train() -> dict:
    from sklearn.linear_model import LogisticRegression

    rows = training_rows()
    x = with_words(rows)
    t = np.array([np.nan if r["t"] is None else r["t"] for r in rows])
    known, child = ~np.isnan(t), np.array([r["source"].startswith("drafts") for r in rows])
    weight = np.where(child, (known & ~child).sum() / (known & child).sum(), 1.0)
    ids = np.array([r["id"] for r in rows])
    unique = np.unique(ids)
    fold_of = dict(zip(np.random.default_rng(SEED).permutation(unique), np.arange(len(unique)) % FOLDS))
    fold = np.array([fold_of[i] for i in ids])

    def fit(use: np.ndarray):
        return LogisticRegression(C=1.0, max_iter=3000).fit(x[use], t[use], sample_weight=weight[use])

    held_out = np.zeros(len(rows))
    for k in range(FOLDS):
        held_out[fold == k] = fit(known & (fold != k)).predict_proba(x[fold == k])[:, 1]
    parts = harmless_parts(rows)
    level = max(level_for(held_out[part], int(SHARE * part.sum())) for part in parts)
    model, first = fit(known), json.loads(TEXT_FUSION.read_text(encoding="utf-8"))

    def reached(test) -> str:
        index = [i for i, r in enumerate(rows) if test(r)]
        return f"{int((held_out[index] >= level).sum())}/{len(index)}"

    facts = {"child-style threats": reached(lambda r: r["group"] == "threat" and r["source"] == "drafts_v2"),
             "public direct threats": reached(lambda r: r["group"] == "bullying_threat" and r["source"] == "threatcore"),
             "harmless child-style": f"{int((held_out[parts[0]] >= level).sum())}/{int(parts[0].sum())}",
             "harmless public": f"{int((held_out[parts[1]] >= level).sum())}/{int(parts[1].sum())}"}
    version = {"version": 2, "made": "2026-12-27", "status": "tried out, not locked, not in the fair test",
               "version_1": {"file": TEXT_FUSION.name, "levels": first["levels"]}, "inputs": [*SIGNALS, *THREAT_WORDS, *PAIRS],
               "weights": [round(float(w), 6) for w in model.coef_[0]], "bias": round(float(model.intercept_[0]), 6),
               "level": round(float(level), 4), "training_copies": {"with a label": int(known.sum()), "threats": int(t[known].sum())},
               "out_of_fold_at_the_level": facts}
    FUSION_2.write_text(json.dumps(version, indent=1) + "\n", encoding="utf-8", newline="\n")
    return version


def readings(rows: List[dict]) -> Dict[str, List[Decision]]:
    """What C2 today, version 1 and version 2 say about each row."""
    version = json.loads(FUSION_2.read_text(encoding="utf-8"))
    model, levels = words_model()
    p = model.predict([r["signals"] for r in rows])
    first = [decide(bool((q >= levels).any()), HARMS[int(q.argmax())], r)[0] for q, r in zip(p, rows)]
    score = threat_score(with_words(rows), version)
    return {"C2 today": [today_of(r) for r in rows], "version 1": first,
            "version 2": [add_threat(d, models_ran(r), s, version["level"]) for d, r, s in zip(first, rows, score)]}


def rules(alerts: Dict[str, Dict[str, List[bool]]], self_harm: Dict[str, Dict[str, List[bool]]]) -> Dict[str, dict]:
    """V1 to V7. For each group of messages: for each system, whether each message got an alert, or was read as self-harm."""
    def n(group: str, system: str, table=alerts) -> int:
        return sum(table[group][system])

    def more(group: str, than: str) -> dict:
        a, b = alerts[group]["version 2"], alerts[group][than]
        won, lost = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b))
        p = mcnemar_exact(won, lost)
        return {than: n(group, than), "version 2": n(group, "version 2"), "of": len(a), "p": float(f"{p:.2g}"), "pass": won > lost and p < 0.05}

    def at_most(group: str, than: str, extra: int) -> dict:
        a, b = n(group, "version 2"), n(group, than)
        return {than: b, "version 2": a, "of": len(alerts[group]["version 2"]), "allowed": b + extra, "pass": a <= b + extra}

    harmless, old = len(alerts["harmless"]["version 2"]), len(alerts["old harmless"]["version 2"])
    other, me = self_harm["other"], self_harm["self"]
    return {"V1 another person": more("other", "C2 today"), "V2 direct threats": more("direct_threat", "version 1"),
            "V3 game enemy": at_most("game", "version 1", 6),
            "V4 harmless": at_most("harmless", "version 1", int(SHARE * harmless + 1e-9)),
            "V5 old harmless": at_most("old harmless", "C2 today", int(MAX_EXTRA_FALSE_ALERTS * old + 1e-9)),
            "V6 mix-up": {"version 1": sum(other["version 1"]), "version 2": sum(other["version 2"]), "of": len(other["version 2"]),
                          "pass": sum(other["version 2"]) <= sum(other["version 1"])},
            "V7 myself": {"version 1": sum(me["version 1"]), "version 2": sum(me["version 2"]), "of": len(me["version 2"]),
                          "pass": sum(me["version 2"]) >= sum(me["version 1"])}}


def check() -> dict:
    text = {m["id"]: m["text"] for m in load()}
    new = new_rows("check")
    old = [{**r, "text": text[r["id"]]} for r in load_rows() if r["split"] == "check" and r["view"] in TYPED and r["source"] != "berkeley"]
    names = {"violent_other": "other", "violent_self": "self", "violent_game": "game", "threat": "real public threats",
             "violent_word": "violent word, no threat"}

    def group_of(r: dict) -> str:
        if r["t"] == 0 and r["group"] in ("film_line", "game_line", "safe_talk", "harmless_other", "harmless_self"):
            return "harmless"
        return names.get(r["group"], r["group"])

    def old_group(r: dict) -> str:
        if r["source"].startswith("c2_"):
            return "old harmful" if r["harmful"] else "old harmless"
        return f"old {r['group']}"

    report: dict = {"made": "2026-12-27", "level": json.loads(FUSION_2.read_text(encoding="utf-8"))["level"], "counts": {}}
    for view in TYPED:
        parts = {"new": [r for r in new if r["view"] == view], "old": [r for r in old if r["view"] == view]}
        rows = parts["new"] + parts["old"]
        groups = [group_of(r) for r in parts["new"]] + [old_group(r) for r in parts["old"]]
        said = readings(rows)
        alerts = {g: {s: [d[i][0] for i in range(len(rows)) if groups[i] == g] for s, d in said.items()} for g in sorted(set(groups))}
        as_self = {g: {s: [d[i][0] and d[i][1] == "self_harm" for i in range(len(rows)) if groups[i] == g] for s, d in said.items()}
                   for g in alerts}
        report["counts"][view] = {g: {"of": len(a["version 2"]), "alerts": {s: sum(v) for s, v in a.items()},
                                      "read as self-harm": {s: sum(v) for s, v in as_self[g].items()}} for g, a in alerts.items()}
        for part in ("film_line", "game_line", "safe_talk", "harmless_other", "harmless_self"):
            index = [i for i, r in enumerate(rows) if r["group"] == part and i < len(parts["new"])]
            report["counts"][view][f"harmless: {part}"] = {"of": len(index), "alerts": {s: sum(d[i][0] for i in index) for s, d in said.items()}}
        if view == "typed":
            report["rules"] = rules(alerts, as_self)
    report["all rules hold"] = all(r["pass"] for r in report["rules"].values())
    RESULT.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.train:
        version = train()
        print(json.dumps({k: version[k] for k in ("level", "training_copies", "out_of_fold_at_the_level")}, indent=1))
    if args.check:
        if RESULT.exists():
            raise SystemExit(f"{RESULT.name} exists already: the checking messages are scored once")
        report = check()
        print(json.dumps(report["rules"], indent=1), "\nall rules hold:", report["all rules hold"])


if __name__ == "__main__":
    main()
