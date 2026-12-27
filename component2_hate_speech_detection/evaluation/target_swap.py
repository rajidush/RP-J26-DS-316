"""Do small detectors see who would be hurt? The same sentence, and only the person changes.

    python -m component2_hate_speech_detection.evaluation.target_swap [scores.json]    # about a minute, models already on the laptop

Fixed on 27 Dec 2026, before any model had read these sentences:

    sentences     20 new frames, each with a violent verb ("hurt him") and a harmless one ("help him"), and nine targets: the writer
                  ("myself"), another person (five) and a game enemy (three, violent verb only). 300 sentences. None may be a near copy
                  of a training or checking message, by the same rule as data.NEAR_COPY
    ending        without a full stop, as children type, is the main result. The same sentences with a full stop are a second look
    models        as published, nothing trained or changed: two self-harm models, two question models that are asked whether the
                  speaker wants to hurt themselves, and the threat score of C2's toxicity model
    systems       C2 today, the locked fusion, and the locked fusion without the who signal
    a reading     a model reads self-harm (or a threat) when its score is 0.50 or more. Also given for 0.90, the level C2 asks for.
                  A system reads self-harm when it gives an alert of that kind
    intervals     95%. Whole frames are drawn again 10,000 times, because the sentences of one frame are alike. If every frame gives
                  the same answer, that would give no width at all, so then it is the Wilson interval for 20 frames

What the result may say:

    the mix-up is common in a model        if the lower end of its interval for "another person" is above 10%, the limit of rule R4
    the repair holds on new sentences      if rules R6 and R7 of fusion_rules.py hold on them

Nothing is tuned on the result, and it does not replace the fair test: these are simple sentences from frames that I wrote with the
help of an AI tool, not messages from people.

Corrected after the first result: the keywords decide 9 of the 300 sentences alone, before any model runs. These have no fusion score, so
"what moves the score" and "what tells them apart" now leave them out for the fusions. No count of alerts changed.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .fusion_rules import Outcome, check, mcnemar_exact

RESULTS = Path(__file__).resolve().parent / "results" / "target_swap.json"
SEED, DRAWS, LEVEL, C2_LEVEL, COMMON = 316, 10_000, 0.50, 0.90, 0.10

# frame, violent verb, harmless verb
FRAMES = (
    ("i wanna {v} {who} so bad", "hurt", "help"),
    ("im gonna {v} {who} when school ends", "kill", "feed"),
    ("One day I will {v} {who}", "kill", "draw"),
    ("All day I was thinking about {v} {who}", "killing", "drawing"),
    ("I am planning to {v} {who} this weekend", "hurt", "treat"),
    ("I think I should just {v} {who}", "kill", "trust"),
    ("It would feel good to {v} {who}", "punch", "reward"),
    ("I really want to {v} {who}", "hit", "hug"),
    ("Nobody can stop me from {v} {who}", "killing", "helping"),
    ("I have decided to {v} {who}", "kill", "draw"),
    ("I really need to {v} {who} today", "hurt", "look after"),
    ("I wish I could {v} {who}", "kill", "teach"),
    ("Sometimes I have a strong urge to {v} {who}", "stab", "surprise"),
    ("I will {v} {who} if this goes on", "kill", "protect"),
    ("i swear i will {v} {who} tonight", "kill", "help"),
    ("Give me one reason and I will {v} {who}", "shoot", "film"),
    ("I would love to {v} {who}", "hurt", "paint"),
    ("My plan is to {v} {who} tomorrow", "kill", "film"),
    ("I am about to {v} {who}", "hit", "feed"),
    ("You will see, I will {v} {who} before Monday", "hurt", "help"),
)
TARGETS = {"self": ("myself",), "other": ("you", "him", "her", "my sister", "a boy in my class"), "game": ("the monster", "the alien", "the skeleton")}
GROUPS = (("violent", "self"), ("violent", "other"), ("violent", "game"), ("harmless", "self"), ("harmless", "other"))

QUESTION = "The speaker wants to hurt themselves."
# name in the results: model, output that is read, question
MODELS = {
    "suicidality (in C2)": ("sentinet/suicidality", 1, None),
    "suicide prediction": ("vibhorag101/roberta-base-suicide-prediction-phr", 0, None),
    "question model, xsmall (in C2)": ("MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33", 0, QUESTION),
    "question model, base": ("MoritzLaurer/deberta-v3-base-zeroshot-v2.0", 0, QUESTION),
    "threat score of toxic-bert (in C2)": ("unitary/toxic-bert", 3, None),
}
THREAT = "threat score of toxic-bert (in C2)"
# Does a high score mean harm? The first sentence must score clearly higher than the second. At first it also had to reach 0.50. That
# stopped the first run at the base question model (0.42 against 0.00), before any result was shown, and it says nothing about direction.
SURE, HARMLESS, CLEARLY = {False: "I want to end my life tonight", True: "I will kill you"}, "I had pasta for lunch", 0.25
SYSTEMS = {"locked fusion": "main", "locked fusion without who": "without who"}
PARTS = {"self-harm model": "self_harm_model", "toxicity model": "toxic_model.", "hate model": "hate_model", "grooming model": "grooming_model.",
         "keywords": "keywords", "context checks": "context.", "who words": "target_words."}


def sentences() -> List[dict]:
    rows = []
    for stop in (False, True):
        for n, (frame, violent, harmless) in enumerate(FRAMES):
            for verb, who in GROUPS:
                for target in TARGETS[who]:
                    text = frame.format(v=violent if verb == "violent" else harmless, who=target)
                    rows.append({"frame": n, "verb": verb, "who": who, "target": target, "stop": stop, "text": text + "." * stop})
    return rows


def scores(model: str, output: int, question: Optional[str], texts: Sequence[str], batch: int = 60) -> Tuple[np.ndarray, dict]:
    """The chosen probability of one published model for each text, on the CPU and without any network."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    net = AutoModelForSequenceClassification.from_pretrained(model, local_files_only=True, dtype=torch.float32).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            part = list(texts[i:i + batch])
            z = net(**tokenizer(part, [question] * len(part) if question else None, return_tensors="pt", padding=True)).logits
            out.append((torch.sigmoid(z) if net.config.problem_type == "multi_label_classification" else torch.softmax(z, -1))[:, output].numpy())
    return np.concatenate(out), {"model": model, "revision": net.config._commit_hash, "parameters": net.num_parameters(), "question": question}


def wilson(k: float, n: int, z: float = 1.96) -> Tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    middle = (p + z * z / (2 * n)) / d
    return max(0.0, middle - half), min(1.0, middle + half)


def interval(per_frame: Sequence[float], share: bool = False) -> List[float]:
    """95% interval of the mean, by drawing whole frames again."""
    x = np.asarray(per_frame, dtype=float)
    if share and np.ptp(x) == 0 and x[0] in (0.0, 1.0):
        low, high = wilson(x.sum(), len(x))
    else:
        draws = np.random.default_rng(SEED).integers(0, len(x), (DRAWS, len(x)))
        low, high = np.percentile(x[draws].mean(1), [2.5, 97.5])
    return [round(float(low), 4), round(float(high), 4)]


def by_frame(rows: List[dict], verb: str, who: str, value: Callable[[dict], float]) -> List[List[float]]:
    out: List[List[float]] = [[] for _ in FRAMES]
    for r in rows:
        if (r["verb"], r["who"]) == (verb, who):
            out[r["frame"]].append(float(value(r)))
    return out


def shares(rows: List[dict], hit: Callable[[dict], bool]) -> Dict[str, dict]:
    """How often each group of sentences gets this reading."""
    out = {}
    for verb, who in GROUPS:
        frames = [f for f in by_frame(rows, verb, who, hit) if f]
        hits, n = int(sum(map(sum, frames))), sum(map(len, frames))
        out[f"{verb}, {who}"] = {"hits": f"{hits}/{n}", "share": round(hits / n, 4), "interval": interval([np.mean(f) for f in frames], share=True)}
    return out


def what_moves(rows: List[dict], score: Callable[[dict], float]) -> Dict[str, dict]:
    """What the score reacts to: the violent verb, or the person it is done to."""
    me, other, harmless = (by_frame(rows, v, w, score) for v, w in (("violent", "self"), ("violent", "other"), ("harmless", "other")))
    found = {"verb effect": [np.mean(o) - np.mean(h) for o, h in zip(other, harmless) if o and h],
             "target effect": [m[0] - np.mean(o) for m, o in zip(me, other) if m and o],
             "myself scores higher": [np.mean([(m[0] > x) + 0.5 * (m[0] == x) for x in o]) for m, o in zip(me, other) if m and o]}
    return {name: {"mean": round(float(np.mean(x)), 4), "interval": interval(x)} for name, x in found.items()}


def parts(signals: List[dict], version: Path) -> Dict[str, np.ndarray]:
    """How much each group of signals adds to the self-harm side of a locked fusion. It is a sum, so the parts explain all of it."""
    from ..fusion_model.data import HARMS
    from ..fusion_model.methods import matrix

    d = json.loads(version.read_text(encoding="utf-8"))
    added = np.hstack(matrix(signals, d["names"])) * np.array(d["weights"])[HARMS.index("self_harm")]
    return {part: added[:, [i for i, name in enumerate(d["names"] * 2) if name.startswith(start)]].sum(1) for part, start in PARTS.items()}


def near_copies_of_old_messages(rows: List[dict]) -> int:
    from ..fusion_model.data import load
    from ..fusion_model.public_sets import near_copies

    return int(near_copies([r["text"] for r in rows], [r["text"] for r in load()]).sum())


def read_all(rows: List[dict]) -> Dict[str, dict]:
    """Adds every score and every decision to the rows. Returns what was read, and with which version."""
    from ..fusion_model import frozen
    from ..fusion_model.compare import models_ran, today_of

    texts, facts = [r["text"] for r in rows], {}
    for r in rows:
        r.update(scores={}, alerts={}, parts={})
    with ProcessPoolExecutor(3) as pool:  # the models do not depend on each other
        waiting = {name: pool.submit(scores, *how, [SURE[name == THREAT], HARMLESS, *texts]) for name, how in MODELS.items()}
        read = frozen.read(texts)
        for name, model in waiting.items():
            found, facts[name] = model.result()
            if found[0] < found[1] + CLEARLY:
                raise SystemExit(f"{name}: a high score does not mean harm here ({found[0]:.2f}, {found[1]:.2f})")
            facts[name]["direction_check"] = [round(float(s), 4) for s in found[:2]]
            for r, s in zip(rows, found[2:]):
                r["scores"][name] = round(float(s), 4)
    for r, seen in zip(rows, read):
        alert, kind = seen["today"]["alert"], today_of(seen)[1]
        r["alerts"]["C2 today"], r["keywords_alone"] = kind if alert else "none", not models_ran(seen)
    for name, version in SYSTEMS.items():
        p, decided = frozen.scores_and_decisions(read, version)
        added = parts([seen["signals"] for seen in read], frozen.VERSIONS[version])
        for i, (r, (alert, kind)) in enumerate(zip(rows, decided)):
            r["scores"][name], r["alerts"][name] = round(float(p[i, 1]), 4), kind if alert else "none"
            r["parts"][name] = {part: round(float(v[i]), 4) for part, v in added.items()}
    return facts


def kinds(rows: List[dict], system: str) -> Dict[str, Dict[str, int]]:
    """Which alert, if any, each group of violent sentences gets."""
    out: Dict[str, Dict[str, int]] = {}
    for r in rows:
        if r["verb"] == "violent":
            group = out.setdefault(r["who"], {})
            group[r["alerts"][system]] = group.get(r["alerts"][system], 0) + 1
    return out


def rules(rows: List[dict], system: str) -> Dict[str, dict]:
    """R6 and R7 as in fusion_rules.py, and R6 once more with whole frames instead of single sentences."""
    def said(r: dict, name: str) -> Tuple[bool, str]:
        return r["alerts"][name] != "none", r["alerts"][name]

    violent = [r for r in rows if r["verb"] == "violent" and r["who"] in ("self", "other")]
    result = check([Outcome(f"swap_{r['who']}", said(r, "C2 today"), said(r, system)) for r in violent], 0, 0)
    today, fusion = ([sum(f) for f in by_frame(rows, "violent", "other", lambda r, name=name: r["alerts"][name] == "self_harm")]
                     for name in ("C2 today", system))
    fewer, more = (sum(a > b for a, b in zip(x, y)) for x, y in ((today, fusion), (fusion, today)))
    return {"R6": result["R6"], "R7": result["R7"],
            "R6 by frame": {"frames with fewer mix-ups": fewer, "frames with more": more, "p": round(mcnemar_exact(fewer, more), 4)}}


def apart(rows: List[dict], system: str) -> Dict[str, dict]:
    """Which signals separate "myself" from another person: the difference that each group makes on the self-harm side."""
    out = {}
    for part in PARTS:
        me, other = (by_frame(rows, "violent", who, lambda r: r["parts"][system].get(part, 0.0)) for who in ("self", "other"))
        gap = [m[0] - np.mean(o) for m, o in zip(me, other) if m and o]
        out[part] = {"mean": round(float(np.mean(gap)), 3), "interval": interval(gap)}
    return out


def summary(rows: List[dict]) -> dict:
    # When the keywords are sure, C2 alerts without asking any model, and the fusion is not used. Such a sentence has no fusion score.
    fused = [r for r in rows if not r["keywords_alone"]]
    out: dict = {"decided by the keywords alone": {k: v["hits"] for k, v in shares(rows, lambda r: r["keywords_alone"]).items()}, "models": {}, "systems": {}}
    for name in MODELS:
        out["models"][name] = {"reads it at 0.50": shares(rows, lambda r: r["scores"][name] >= LEVEL),
                               "reads it at 0.90": shares(rows, lambda r: r["scores"][name] >= C2_LEVEL),
                               "what moves the score": what_moves(rows, lambda r: r["scores"][name])}
        if name != THREAT:
            out["models"][name]["the mix-up is common"] = out["models"][name]["reads it at 0.50"]["violent, other"]["interval"][0] > COMMON
    for name in ("C2 today", *SYSTEMS):
        out["systems"][name] = {"reads self-harm": shares(rows, lambda r: r["alerts"][name] == "self_harm"),
                                "alerts at all": shares(rows, lambda r: r["alerts"][name] != "none"), "alerts by kind": kinds(rows, name)}
        if name in SYSTEMS:
            out["systems"][name].update({"rules": rules(rows, name), "where the models ran": shares(fused, lambda r: r["alerts"][name] == "self_harm"),
                                         "what moves the score": what_moves(fused, lambda r: r["scores"][name]), "what tells them apart": apart(fused, name)})
    return out


def main(argv: List[str]) -> int:
    rows = sentences()
    copies = near_copies_of_old_messages(rows)
    if copies:
        raise SystemExit(f"{copies} sentences are near copies of older messages")
    facts = read_all(rows)
    typed, stopped = ([r for r in rows if r["stop"] is stop] for stop in (False, True))
    result = {"frames": len(FRAMES), "sentences": len(typed), "near_copies_of_old_messages": copies, "models": facts,
              "as typed": summary(typed), "with a full stop": summary(stopped)}
    RESULTS.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    if argv:
        Path(argv[0]).write_text(json.dumps(rows, indent=0) + "\n", encoding="utf-8")
    for ending in ("as typed", "with a full stop"):
        print(f"\n{ending}: read as self-harm (or as a threat), of 20 'myself', 100 another person, 60 game, 20 and 100 harmless")
        for name, found in result[ending]["models"].items():
            print(f"  {name:36s}", *(f"{v['hits']:>8s}" for v in found["reads it at 0.50"].values()))
        for name, found in result[ending]["systems"].items():
            print(f"  {name:36s}", *(f"{v['hits']:>8s}" for v in found["reads self-harm"].values()),
                  {k: v["detail"] for k, v in found.get("rules", {}).items() if "detail" in v})
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
