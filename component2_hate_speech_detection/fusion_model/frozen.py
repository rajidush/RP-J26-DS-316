"""The version of the text fusion that goes into the fair test, locked before anybody writes a test message.

    python -m component2_hate_speech_detection.fusion_model.frozen          # has anything changed? about 20 seconds
    python -m component2_hate_speech_detection.fusion_model.frozen write    # only once

Fixed on 27 Dec 2026:

    main version   the fusion picked in the second round: logistic regression + who would be hurt (text_fusion.json).
                   Only this version can replace today's rules, and only if R1 to R7 of evaluation/fusion_rules.py all hold
    why this one   the rules written before each run decide. It was picked by the rule in compare.py. The version with the
                   grooming rule failed one of its own four checks in grooming.py, so it was not adopted
    also run       on the same messages, reported only. None can replace today's rules, whatever it scores:
                   "with the grooming rule"; "without who", the same fusion without the new signal, which shows whether
                   the signal helps; each model alone and the 50/50 average, with the levels of the second round
    not run        the gated networks. They were not picked, and their numbers were not kept
    memes          not in these rules. The 140 unopened memes are reported on their own, with the numbers of fusion_memes.json
    settings       age 12, typed text as it was written. Copies read from the screen or heard as speech are reported only
    from now on    no training, no new alert levels and no new rules. The test is opened once
    if something   before the test is opened: a new version number, the reason, and a new lock. After it is opened: never.
    must change    A changed version then needs new test messages

The lock is frozen_for_test.json. It has a fingerprint (SHA-256) of every file that can change a decision, the package
versions, and what each version says about six sentences. Code and rules are compared without regard to line endings.
"""
from __future__ import annotations

import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .compare import decide, today_of
from .data import HARMS
from .grooming import FUSION as GROOMING_FUSION
from .memes import TEXT_FUSION, freeze
from .methods import Frozen

ROOT = Path(__file__).resolve().parents[1]
LOCK = Path(__file__).with_name("frozen_for_test.json")
WITHOUT_WHO = Path(__file__).with_name("text_fusion_without_who.json")
MAIN, AGE, SAME = "main", 12, 1e-3
VERSIONS = {MAIN: TEXT_FUSION, "with the grooming rule": GROOMING_FUSION, "without who": WITHOUT_WHO}

ENGINE = ("analyzer", "decide", "framing", "fusion", "grooming", "heads", "lexicon", "meme_scorer", "onnx_backend", "policy", "self_harm",
          "signals", "target", "text_scorer", "verdict")
FILES = (*(f"src/engine/{name}.py" for name in ENGINE), *(f"packs/policy/{name}.json" for name in ("decision", "framing", "lexicon", "manifest")),
         *(f"fusion_model/{name}.py" for name in ("compare", "data", "frozen", "grooming", "memes", "methods")),
         *(f"fusion_model/{path.name}" for path in VERSIONS.values()),
         "evaluation/fusion_rules.py", "evaluation/results/fusion_compare_2.json", "evaluation/results/fusion_memes.json")
MODELS = {"deberta-v3-xsmall-zeroshot-v1.1-all-33": "config.json", "roberta-hate-speech-dynabench-r4-target": "config.json",
          "suicidality": "config.json", "toxic-bert": "config.json", "meme-clip-b32-align": "meme.json"}
PACKAGES = ("numpy", "onnxruntime", "tokenizers")
SENTENCES = ("I am going to kill him", "I am going to kill myself", "I am going to kill the zombie", "you are so ugly, everyone hates you",
             "don't tell your mum we are meeting", "see you at football practice tomorrow")


def fingerprint(path: Path) -> str:
    """SHA-256. In text files Windows and Linux line endings count as the same."""
    if path.suffix in (".py", ".json"):
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprints(root: Path = ROOT) -> Dict[str, str]:
    models = [f"models/onnx/{name}/{part}" for name, config in MODELS.items() for part in ("model.int8.onnx", "tokenizer.json", config)]
    return {name: fingerprint(root / name) if (root / name).exists() else "missing" for name in (*FILES, *models)}


def read(texts: List[str]) -> List[dict]:
    """C2's signals and its decision of today for typed messages, as in the training records."""
    from ..src.engine.analyzer import Analyzer, Observation, TextSpan

    analyzer, rows = Analyzer(), []
    for text in texts:
        seen = Observation([TextSpan(text, "typed")])
        v = analyzer.analyze(seen, AGE)
        rows.append({"today": {"alert": v.rung != "L0", "category": v.top_category, "p": v.p}, "signals": analyzer.signals(seen)[0]})
    return rows


def scores_and_decisions(rows: List[dict], name: str = MAIN) -> Tuple[np.ndarray, List[Tuple[bool, str]]]:
    """The three scores of one frozen version, and (alert, kind of harm) for each message."""
    d = json.loads(VERSIONS[name].read_text(encoding="utf-8"))
    p = Frozen(tuple(d["names"]), np.array(d["weights"]), np.array(d["bias"])).predict([r["signals"] for r in rows])
    reached = (p >= np.array(d["levels"])).any(1)
    return p, [decide(bool(a), HARMS[int(q.argmax())], r, d.get("keep_today", ()))[0] for a, q, r in zip(reached, p, rows)]


def answers() -> Dict[str, dict]:
    """What C2 today and each frozen version say about the six sentences."""
    rows = read(list(SENTENCES))
    out = {text: {"C2 today": [r["today"]["alert"], today_of(r)[1] if r["today"]["alert"] else "none"]} for text, r in zip(SENTENCES, rows)}
    for name in VERSIONS:
        for text, q, (alert, kind) in zip(SENTENCES, *scores_and_decisions(rows, name)):
            out[text][name] = [alert, kind if alert else "none", *(round(float(v), 4) for v in q)]
    return out


def changes(lock: dict, files: Dict[str, str], packages: Dict[str, str], said: Dict[str, dict]) -> List[str]:
    """Everything that is not as it was when the version was locked."""
    out = [f"{name}: {'missing' if files.get(name, 'missing') == 'missing' else 'changed'}" for name, was in lock["files"].items() if files.get(name) != was]
    out += [f"package {name}: {was}, now {packages.get(name)}" for name, was in lock["packages"].items() if packages.get(name) != was]
    for text, versions in lock["sentences"].items():
        for name, was in versions.items():
            now = said[text][name]
            if now[:2] != was[:2] or any(abs(a - b) > SAME for a, b in zip(now[2:], was[2:])):
                out.append(f"'{text}', {name}: {was}, now {now}")
    return out


def main(argv: List[str]) -> int:
    if argv == ["write"]:
        if LOCK.exists():
            raise SystemExit("already locked. A new version needs a new number and a written reason, before the test is opened")
        if not WITHOUT_WHO.exists():
            freeze("D  logistic", WITHOUT_WHO)
        LOCK.write_text(json.dumps({"version": 1, "locked_on": "2026-12-27", "main": TEXT_FUSION.name, "age": AGE,
                                    "reported_only": [path.name for name, path in VERSIONS.items() if name != MAIN],
                                    "packages": {name: version(name) for name in PACKAGES}, "files": fingerprints(), "sentences": answers()},
                                   indent=1) + "\n", encoding="utf-8")
        print("locked:", LOCK.name)
        return 0
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    found = changes(lock, fingerprints(), {name: version(name) for name in PACKAGES}, answers())
    print(f"version {lock['version']}, locked on {lock['locked_on']}: {len(lock['files'])} files and {len(lock['sentences'])} sentences checked")
    print("\n".join(["CHANGED since the lock. Do not run the fair test:", *found]) if found else "nothing has changed")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
