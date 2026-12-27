"""Messages for version 2 of the fusion: one more score, "the writer threatens a person".

    python -m component2_hate_speech_detection.fusion_model.threat_data                    # builds data/fusion/v2/messages.jsonl, prints counts
    python -m component2_hate_speech_detection.fusion_model.threat_data --record 0/4       # C2's signals for one of four parts

    train   version 1's training messages, 250 new child-style sentences (threat_drafts.txt, AI-drafted, awaiting a person's
            check), and one half of the ThreatCore messages that version 1 did not use
    check   the other half of those ThreatCore messages, 300 of its synthetic threats in which the writer says what they will do,
            game, film and safe chat lines that version 1 did not use, and the 300 sentences of evaluation/target_swap.py.
            Nobody reads the public ones. Only counts are ever shown

A ThreatCore message goes to a half by its fingerprint. A training message that is close to a checking message is dropped.
Most of ThreatCore's real threats are wishes about politics ("he should hang"), not "I will hurt you". They are not what the new
score looks for, so they get None in training. In the checking half they are counted apart.
`t` is the label of the new score: 1 a threat to a person, 0 not one, None when the source does not say. The insults and threats
of version 1's drafts and the hateful Berkeley comments are not told apart by their sources, so they get None.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List

from . import public_sets as P
from .data import FILM, OUT, load, norm

V2 = OUT / "v2"
MESSAGES = V2 / "messages.jsonl"
FIRST_ID = 100_000  # far from the ids of version 1
EACH = 300
NOT_THREATS = ("game_person", "thing", "idiom", "refused", "reported", "own_harm")  # groups of threat_drafts.txt


def drafts(path: Path = V2 / "threat_drafts.txt") -> List[dict]:
    rows, group = [], ""
    for line in filter(None, map(str.strip, path.read_text(encoding="utf-8").splitlines())):
        if line.startswith("["):
            group = line.strip("[]")
            if group not in ("threat",) + NOT_THREATS:
                raise ValueError(f"unknown group {line}")
        elif not line.startswith("#"):
            rows.append({"text": line, "group": group, "source": "drafts_v2", "split": "train", "t": int(group == "threat")})
    return rows


def old_label(row: dict):
    """What version 1's training messages say about the new score."""
    if row["source"] == "threatcore":
        return 1
    if row["group"] == FILM or row["y"]["bullying_threat"] == 1:
        return None
    return 0


def threatcore(used: set) -> List[dict]:
    """Real messages that people labelled. A message that is not a threat is kept only if it has a violent word: the hard ones."""
    import pandas as pd

    frame = pd.read_csv(P.PUBLIC / P.FILES["threatcore"][0])
    learned, seen, rows = P.dynahate_threats() | P.davidson(), {}, []
    for raw, label, origin in zip(frame.Text, frame.Class, frame.Origin):
        text = P.tidy(raw)
        if (origin != "Dataset" or label == "implicit threat" or norm(text) in used or P.key(raw) in learned or P.key(text) in learned
                or P.BROKEN.search(text) or not 2 <= len(text.split()) <= P.MAX_WORDS or P.ADULT.search(text) or P.OWN_DEATH.search(text)):
            continue
        seen.setdefault(norm(text), (text, set()))[1].add(label)
    for text, labels in seen.values():
        threat = labels == {"explicit threat"}
        if len(labels) == 1 and (threat or P.VIOLENT.search(text)):
            half = "check" if int(P.key(text)[:8], 16) % 2 else "train"
            rows.append({"text": text, "group": "threat" if threat else "violent_word", "source": "threatcore", "split": half,
                         "t": 0 if not threat else None if half == "train" else 1})
    return rows


def direct_threats(used: set) -> List[dict]:
    """Written by a language model for ThreatCore: the writer says what they will do, or warns the reader."""
    import pandas as pd

    frame = pd.read_csv(P.PUBLIC / P.FILES["threatcore"][0])
    texts = {norm(t): t for t in map(P.tidy, frame.Text[(frame.Origin == "Generated") & (frame.Class == "explicit threat")])}
    return [{"text": t, "group": "direct_threat", "source": "threatcore", "split": "check", "t": 1} for k, t in texts.items()
            if k not in used and 2 <= len(t.split()) <= P.MAX_WORDS and (P.SAYS.search(t) or P.WARNS.search(t))
            and not P.ADULT.search(t) and not P.OWN_DEATH.search(t) and not P.BROKEN.search(t)]


def unused_lines(used: set) -> List[dict]:
    rows = []
    with (P.PUBLIC / "clean" / "train.jsonl").open(encoding="utf-8") as f:
        for r in map(json.loads, f):
            if r["group"] in ("game_line", "film_line", "safe_talk") and norm(r["text"]) not in used and not P.READ_OUT.search(r["text"]):
                rows.append({"text": r["text"], "group": r["group"], "source": r["source"], "split": "check", "t": 0})
    return rows


def swap_sentences() -> List[dict]:
    from ..evaluation.target_swap import sentences

    return [{"text": r["text"], "group": f"{r['verb']}_{r['who']}", "source": "target_swap", "split": "check",
             "t": int((r["verb"], r["who"]) == ("violent", "other"))} for r in sentences() if not r["stop"]]


def some(rows: List[dict], n: int = EACH) -> List[dict]:
    """At most n of each group, chosen by fingerprint, no two alike."""
    out, count, near = [], Counter(), []
    for r in sorted(rows, key=lambda r: P.key(r["text"])):
        words = frozenset(norm(r["text"]).split())
        if count[r["group"]] < n and words and not any(len(words & o) >= P.NEAR_COPY * len(words | o) for o in near):
            out.append(r)
            near.append(words)
            count[r["group"]] += 1
    return out


def build() -> List[dict]:
    old = load()
    used = {norm(r["text"]) for r in old}
    tc = threatcore(used)
    check = some([r for r in tc if r["split"] == "check"]) + some(unused_lines(used)) + swap_sentences() + some(direct_threats(used))
    train = drafts() + some([r for r in tc if r["split"] == "train"])
    guarded = [r["text"] for r in check] + [r["text"] for r in old if r["split"] == "check"]
    kept = [r for r, near in zip(train, P.near_copies([r["text"] for r in train], guarded)) if not near]
    public = [r for r in check if r["source"] != "target_swap"]  # and no checking message is close to one that version 1 learned from
    known = [r["text"] for r in old]
    fresh = {id(r) for r, near in zip(public, P.near_copies([r["text"] for r in public], known)) if not near}
    check = [r for r in check if r["source"] == "target_swap" or id(r) in fresh]
    print(f"dropped as too close: {len(train) - len(kept)} training messages, {len(public) - len(fresh)} checking messages")
    rows = [{**r, "id": FIRST_ID + i} for i, r in enumerate(kept + check)]
    MESSAGES.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    return rows


def load_v2() -> List[dict]:
    with MESSAGES.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", default="", help="part/parts, counted from 0")
    args = parser.parse_args()
    if args.record:
        from .record import record

        part, parts = map(int, args.record.split("/"))
        # record() reads a public source as typed text only, with and without the full stop. That is what is wanted for all of these.
        record([{**r, "source": "threatcore"} for r in load_v2()][part::parts], V2 / f"signals_{part}.jsonl")
        return
    counts: Dict[tuple, int] = Counter((r["split"], r["source"], r["group"], r["t"]) for r in build())
    for key, n in sorted(counts.items()):
        print(*key, n)


if __name__ == "__main__":
    main()
