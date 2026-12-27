"""The picture joins the fusion: how much should the meme model's score count next to the words?

    python -m component2_hate_speech_detection.fusion_model.memes freeze            # once: text_fusion.json
    python -m component2_hate_speech_detection.fusion_model.memes pictures          # about 5 minutes, five processes
    python -m component2_hate_speech_detection.fusion_model.memes record --shard 0/3
    python -m component2_hate_speech_detection.fusion_model.memes compare

Fixed on 27 Dec 2026, before the comparison was run:

    words         the text fusion picked in the second round (logistic regression + who would be hurt), frozen in
                  text_fusion.json and not trained again.
                  A message without a picture never reaches this step, so its result can't change
    memes         Hateful Memes with its own labels. Training: 2,000 memes drawn from the meme model's training part, none
                  with a caption that is also in the test part. Checking: the 500 test memes
    words signal  C2 reads each meme with its own OCR, as when a picture is dropped into the app
    picture score the meme model, which reads the picture and the OCR caption together. It was trained on the training memes and scores them
                  far too well, so each of them is scored by a copy trained without it and without its caption (five
                  copies, the same training as the real one). The test memes are scored by the real one
    learned       "small": one weight for the words score, one for the picture score, and a constant.
                  "all signals": one weight for every text signal and the picture score.
                  "all signals" is taken only if its cross-validated AUROC on the training memes is at least 0.01 higher
    alert level   the lowest at which the training memes (cross-validated) get no more false alerts than from C2 today
    safety rule   the picture can add an alert but never cancel one from the words: on a screen, a harmless picture can
                  stand next to a real threat
    kind of harm  a picture alert is always "bullying or threat" (hate is part of it). The memes say nothing about the
                  other two kinds
    does it help  yes, if on the test memes (1) the AUROC is higher than with the words alone and the 95% bootstrap interval
                  of the difference is above 0, and (2) it catches more hateful memes than C2 today with no more false alerts

The test memes choose nothing here. But I have used them before to report the meme model, so this is weaker proof than a
new set. The 140 labelled memes that are in none of these parts are not used and not opened.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from argparse import Namespace
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ..evaluation.fusion_rules import mcnemar_exact
from .compare import LEARNED, RESULTS, SCORES, as_data, auroc, decide, level_for, load_rows, models_ran, today_of
from .data import HARMS, OUT, norm
from .methods import EDGE, SCALE, Frozen, matrix

WORDS = "Dw logistic + who (words)"
FOLDS, SEED, TRAINING_MEMES, ROUNDS = 5, 316, 2000, 2000
CLEARLY_BETTER = 0.01
PICTURES = OUT / "meme_pictures.npz"
TEXT_FUSION = Path(__file__).with_name("text_fusion.json")
MEME_RESULTS = RESULTS.with_name("fusion_memes.json")


# ---------------------------------------------------------------- memes and picture scores

def manifest(split: str) -> List[dict]:
    from ..meme_model.embed import MANIFEST_DIR, read_manifest

    return read_manifest(MANIFEST_DIR / f"{split}.jsonl")


def folds_by_caption(captions: Sequence[str], folds: int = FOLDS, seed: int = SEED) -> np.ndarray:
    """Memes with the same caption are always in the same fold: Hateful Memes repeats captions with other pictures."""
    keys = [norm(c) for c in captions]
    names = sorted(set(keys))
    order = np.random.default_rng(seed).permutation(len(names))
    fold = {names[k]: int(i % folds) for i, k in enumerate(order)}
    return np.array([fold[k] for k in keys])


def chosen(train: List[dict], test: List[dict], n: int = TRAINING_MEMES) -> List[dict]:
    """The memes the fusion learns from: a random part, none with a caption of the test part."""
    taken = {norm(r["text"]) for r in test}
    free = [r for r in train if norm(r["text"]) not in taken]
    return sorted(random.Random(SEED).sample(free, n), key=lambda r: r["id"])


def _probabilities(model, temperature: float, views, index: np.ndarray) -> np.ndarray:
    from ..meme_model.train import predict_logits, sigmoid

    split = {"image": views["image_orig"][index], "text": views["text_ocr"][index], "y": np.zeros(len(index), np.float32)}
    return sigmoid(predict_logits(model, split) / temperature)


def _copy(fold: int) -> Tuple[int, np.ndarray, np.ndarray, int]:
    """Trains the meme model again without one fifth of the memes and scores that fifth."""
    import torch

    from ..meme_model.embed import EMBED_DIR
    from ..meme_model.train import MODEL_DIR, fit_temperature, load_splits, predict_logits, train_one

    torch.set_num_threads(1)
    splits, rows = load_splits("clip-b32"), manifest("train")
    held = folds_by_caption([r["text"] for r in rows]) == fold
    splits["train"] = {k: v[~held] for k, v in splits["train"].items()}
    real = torch.load(MODEL_DIR / "meme_clip-b32_align.pt", map_location="cpu", weights_only=False)
    same = Namespace(**real["config"], lr=1e-4, weight_decay=1e-4, grad_clip=0.1, batch_size=64, epochs=20, patience=5,
                     class_weight=False, rgcl=0.0, device="cpu")
    model, info = train_one(splits, same, real["seed"])
    temperature = fit_temperature(predict_logits(model, splits["val"]), splits["val"]["y"])
    views = np.load(EMBED_DIR / "clip-b32-views.npz")
    place = {int(i): n for n, i in enumerate(views["ids"])}
    ids = np.array([r["id"] for r, h in zip(rows, held) if h])
    return fold, ids, _probabilities(model, temperature, views, np.array([place[i] for i in ids])), info["best_epoch"]


def pictures() -> None:
    import torch

    from ..meme_model.embed import EMBED_DIR
    from ..meme_model.heads import FusionHead
    from ..meme_model.train import MODEL_DIR

    with ProcessPoolExecutor(FOLDS) as pool:
        parts = list(pool.map(_copy, range(FOLDS)))
    real = torch.load(MODEL_DIR / "meme_clip-b32_align.pt", map_location="cpu", weights_only=False)
    model = FusionHead(**real["config"])
    model.load_state_dict(real["state_dict"])
    views = np.load(EMBED_DIR / "clip-b32-views.npz")
    test = np.flatnonzero(views["split"] == "test")
    ids = np.concatenate([p[1] for p in parts] + [views["ids"][test]])
    p = np.concatenate([p[2] for p in parts] + [_probabilities(model, real["temperature"], views, test)])
    fold = np.concatenate([np.full(len(p[1]), p[0]) for p in parts] + [np.full(len(test), -1)])
    np.savez(PICTURES, ids=ids, p=p, fold=fold)
    label = {int(i): int(y) for i, y in zip(views["ids"], views["label"])}
    y = np.array([label[int(i)] for i in ids])
    print("each training meme scored without it: AUROC", [round(auroc(p[fold == f], y[fold == f]), 3) for f in range(FOLDS)],
          "best epochs", [part[3] for part in parts])


# ---------------------------------------------------------------- what C2 reads in each meme

def record(part: int, parts: int, limit: int = 0) -> None:
    """C2's text signals and decision for each meme. Numbers only, no text. Keeps what is finished."""
    os.environ.setdefault("C2_OCR_THREADS", "1")
    os.environ.setdefault("C2_ORT_THREADS", "1")
    from PIL import Image

    from ..meme_model.embed import IMAGE_ROOT
    from ..src.engine.analyzer import Analyzer, Observation
    from ..src.readers.ocr import OcrEngine
    from ..src.readers.screen import ScreenReader
    from .record import AGE

    test = manifest("test")
    rows = (test + chosen(manifest("train"), test))[part::parts]
    out = OUT / f"memes_{part}of{parts}.jsonl"
    done = {json.loads(line)["id"] for line in out.read_text(encoding="utf-8").splitlines()} if out.exists() else set()
    left = [r for r in rows if r["id"] not in done]
    left = left[:limit] if limit else left
    analyzer, ocr = Analyzer(), OcrEngine()

    def now(spans) -> dict:
        v = analyzer.analyze(Observation(spans, source="screen"), AGE)
        return {"alert": v.rung != "L0", "category": v.top_category, "p": v.p}

    with out.open("a", encoding="utf-8", newline="\n") as f:
        for n, row in enumerate(left, 1):
            with Image.open(IMAGE_ROOT / row["img"]) as img:
                spans = [s for s in ScreenReader(ocr).read(img.convert("RGB")).spans if s.text.strip()]
            entry = {"id": row["id"], "today": now(spans),
                     "spans": [{"today": now([s]), "signals": x} for s, x in zip(spans, analyzer.signals(Observation(spans)))]}
            f.write(json.dumps(entry) + "\n")
            if n % 100 == 0:
                f.flush()
                print(f"{n}/{len(left)}", flush=True)


# ---------------------------------------------------------------- learn and compare

def log_odds(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), EDGE, 1 - EDGE)
    return np.log(p / (1 - p)) / SCALE


def read_words(meme: dict, model: Frozen, levels: np.ndarray) -> dict:
    """The words of one meme through the text fusion: its strongest threat score, that part's signals, and any alert."""
    best, signals, alert = None, None, False
    for span in meme["spans"]:
        p = model.predict([span["signals"]])[0]
        reached = models_ran(span) and bool((p >= levels).any())
        alert |= decide(reached, HARMS[int(p.argmax())], span)[0][0]
        if best is None or p[0] > best:
            best, signals = float(p[0]), span["signals"]
    return {"words": best, "signals": signals, "words_alert": alert}


def inputs(memes: List[dict], design: str, names: Sequence[str]) -> np.ndarray:
    """One row for each meme. A meme without readable words gets the neutral value 0 for them."""
    columns = []
    if design.startswith("small"):
        columns.append(np.array([0.0 if m["words"] is None else float(log_odds(m["words"])) for m in memes])[:, None])
    else:
        columns.append(np.hstack(matrix([m["signals"] or dict.fromkeys(names) for m in memes], names)))
    if not design.endswith("without the picture"):
        columns.append(log_odds([m["picture"] for m in memes])[:, None])
    return np.hstack(columns)


def fit(x: np.ndarray, y: np.ndarray):
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(C=1.0, max_iter=5000).fit(x, y)


def out_of_fold(x: np.ndarray, y: np.ndarray, folds: np.ndarray) -> np.ndarray:
    p = np.zeros(len(y))
    for f in np.unique(folds):
        held = folds == f
        p[held] = fit(x[~held], y[~held]).predict_proba(x[held])[:, 1]
    return p


def picture_level(p: np.ndarray, y: np.ndarray, words_alert: np.ndarray, today: np.ndarray) -> float:
    """The lowest level with no more false alerts than C2 today, counting those the words already give."""
    free = (y == 0) & ~words_alert
    allowed = int(today[y == 0].sum() - words_alert[y == 0].sum())
    return level_for(p[free], allowed) if allowed >= 0 else float("inf")


def interval(a: np.ndarray, b: np.ndarray, y: np.ndarray) -> List[float]:
    """AUROC of a minus AUROC of b, with a 95% bootstrap interval over the memes."""
    rng, gaps = np.random.default_rng(SEED), []
    for _ in range(ROUNDS):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            gaps.append(auroc(a[i], y[i]) - auroc(b[i], y[i]))
    return [round(auroc(a, y) - auroc(b, y), 3)] + [round(float(v), 3) for v in np.percentile(gaps, (2.5, 97.5))]


def row(score: np.ndarray, alert: np.ndarray, y: np.ndarray, today: np.ndarray) -> dict:
    won, lost = int((alert & ~today)[y == 1].sum()), int((today & ~alert)[y == 1].sum())
    return {"auroc": round(auroc(score, y), 3), "hateful_caught": f"{int(alert[y == 1].sum())}/{int((y == 1).sum())}",
            "false_alerts": f"{int(alert[y == 0].sum())}/{int((y == 0).sum())}",
            "hateful_against_today": {"won": won, "lost": lost, "p": round(mcnemar_exact(won, lost), 4)}}


def load_memes() -> Dict[str, List[dict]]:
    """Training and test memes with their label, caption key, picture score and recorded signals."""
    found = {}
    for path in sorted(OUT.glob("memes_*of*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            found[entry["id"]] = entry
    z = np.load(PICTURES)
    picture = dict(zip(z["ids"].tolist(), z["p"].tolist()))
    test = manifest("test")
    parts = {"train": chosen(manifest("train"), test), "test": test}
    missing = sum(r["id"] not in found or r["id"] not in picture for rows in parts.values() for r in rows)
    if missing:
        raise SystemExit(f"{missing} memes have no signals or no picture score yet")
    return {name: [{**found[r["id"]], "y": int(r["label"]), "caption": norm(r["text"]), "picture": picture[r["id"]]} for r in rows]
            for name, rows in parts.items()}


def freeze(method: str = WORDS, path: Path = TEXT_FUSION) -> None:
    """Writes a text fusion of the second round as plain numbers, if it gives exactly the scores of that round."""
    rows = load_rows()
    kind, names, _ = LEARNED[method]
    model = kind(names).fit(as_data([r for r in rows if r["split"] == "train" and models_ran(r)])).frozen()
    levels = json.loads(RESULTS.read_text(encoding="utf-8"))["methods"][method]["levels"]
    now, then = model.predict([r["signals"] for r in rows if r["split"] == "check"]), np.load(SCORES)[f"check {method}"]
    limits = np.array([levels[h] for h in HARMS])
    gap, flips = np.abs(now - then).max(), int(((now >= limits) != (then >= limits)).sum())
    if gap > 1e-6 or flips:  # the fitted model rounds to 32 bits
        raise SystemExit(f"not the model of the second round: gap {gap:.1e}, {flips} alerts differ. Run it without a limit on threads")
    path.write_text(json.dumps({"method": method, "result": RESULTS.name, "harms": HARMS, "levels": limits.tolist(),
                                       "names": names, "bias": model.bias.tolist(), "weights": model.weights.tolist()}, indent=1) + "\n",
                           encoding="utf-8")
    print(f"{model.parameters} numbers written, largest difference {gap:.1e}, no alert differs")


def words_model() -> Tuple[Frozen, np.ndarray]:
    d = json.loads(TEXT_FUSION.read_text(encoding="utf-8"))
    return Frozen(tuple(d["names"]), np.array(d["weights"]), np.array(d["bias"])), np.array(d["levels"])


def main_compare() -> None:
    model, levels = words_model()
    memes = {part: [{**m, **read_words(m, model, levels)} for m in rows] for part, rows in load_memes().items()}
    train, test = memes["train"], memes["test"]
    y, yt = (np.array([m["y"] for m in rows]) for rows in (train, test))
    folds = folds_by_caption([m["caption"] for m in train])
    names = model.names
    report: dict = {"training_memes": f"{len(train)}, {int(y.sum())} hateful", "test_memes": f"{len(test)}, {int(yt.sum())} hateful",
                    "without_readable_words": {"training": sum(m["words"] is None for m in train), "test": sum(m["words"] is None for m in test)}}

    designs = ("small", "all signals", "all signals, without the picture")
    oof = {d: out_of_fold(inputs(train, d, names), y, folds) for d in designs}
    alone = {"words": lambda rows: np.array([0.5 if m["words"] is None else m["words"] for m in rows]),
             "meme model": lambda rows: np.array([m["picture"] for m in rows]),
             "today": lambda rows: np.array([m["today"]["p"] for m in rows])}
    report["training_auroc"] = {**{f"{k} alone": round(auroc(f(train), y), 3) for k, f in alone.items()},
                                **{d: round(auroc(p, y), 3) for d, p in oof.items()}}
    gain = auroc(oof["all signals"], y) - auroc(oof["small"], y)
    design = report["design"] = "all signals" if gain >= CLEARLY_BETTER else "small"

    def flags(rows, get) -> np.ndarray:
        return np.array([bool(get(m)) for m in rows])

    today, today_t = (flags(rows, lambda m: today_of(m)[0]) for rows in (train, test))
    words, words_t = (flags(rows, lambda m: m["words_alert"]) for rows in (train, test))
    nothing, nothing_t = np.zeros(len(y), bool), np.zeros(len(yt), bool)
    report["training_false_alerts"] = {"C2 today": f"{int(today[y == 0].sum())}/{int((y == 0).sum())}",
                                       "words": f"{int(words[y == 0].sum())}/{int((y == 0).sum())}"}

    final = fit(inputs(train, design, names), y)
    fused_t = final.predict_proba(inputs(test, design, names))[:, 1]
    level = picture_level(oof[design], y, words, today)
    level_picture = picture_level(alone["meme model"](train), y, nothing, today)
    if design == "small":
        report["weights"] = {"words": round(float(final.coef_[0][0]), 3), "picture": round(float(final.coef_[0][1]), 3),
                             "constant": round(float(final.intercept_[0]), 3)}
    report["parameters"] = int(final.coef_.size + 1)
    report["levels"] = {"words + meme model": round(level, 4), "meme model alone": round(level_picture, 4)}
    scores = {"C2 today": alone["today"](test), "words alone": alone["words"](test), "meme model alone": alone["meme model"](test),
              "words + meme model": fused_t}
    alerts = {"C2 today": today_t, "words alone": words_t, "meme model alone": nothing_t | (scores["meme model alone"] >= level_picture),
              "words + meme model": words_t | (fused_t >= level)}
    seen = {m["caption"] for m in ({"caption": norm(r["text"])} for r in manifest("train"))}
    new = flags(test, lambda m: m["caption"] not in seen)
    report["test"] = {k: row(scores[k], alerts[k], yt, today_t) for k in scores}
    report["test_new_captions"] = {"memes": int(new.sum()), **{k: round(auroc(scores[k][new], yt[new]), 3) for k in scores}}
    quiet = ~today_t & ~words_t
    report["test_words_look_harmless"] = {k: row(scores[k][quiet], alerts[k][quiet], yt[quiet], today_t[quiet])
                                          for k in ("meme model alone", "words + meme model")}
    report["auroc_gain"] = {f"words + meme model against {k}": interval(fused_t, scores[k], yt) for k in ("words alone", "meme model alone", "C2 today")}

    def hits(name: str, what: str) -> int:
        return int(report["test"][name][what].split("/")[0])

    more = hits("words + meme model", "hateful_caught") > hits("C2 today", "hateful_caught")
    report["helps"] = {"higher_auroc_than_words": report["auroc_gain"]["words + meme model against words alone"][1] > 0,
                       "catches_more_than_today": more,
                       "no_more_false_alerts_than_today": hits("words + meme model", "false_alerts") <= hits("C2 today", "false_alerts")}
    report["helps"]["all"] = all(report["helps"].values())
    MEME_RESULTS.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("freeze", "pictures", "record", "compare"))
    parser.add_argument("--shard", default="0/1", help="record: part/parts, counted from 0")
    parser.add_argument("--limit", type=int, default=0, help="record: only the first N, to try it out")
    args = parser.parse_args(argv)
    if args.step == "freeze":
        freeze()
    elif args.step == "pictures":
        pictures()
    elif args.step == "record":
        record(*(int(x) for x in args.shard.split("/")), args.limit)
    else:
        main_compare()


if __name__ == "__main__":
    main()
