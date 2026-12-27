"""Messages for the learned fusion, each labelled with the kinds of harm it carries.

    python -m component2_hate_speech_detection.fusion_model.data      # builds data/fusion/messages.jsonl, prints counts

    train   drafts     child-style messages, AI-drafted and awaiting a person's check (data/fusion/drafts.txt)
            berkeley   Measuring Hate Speech (Kennedy et al., 2020), adult comments: bullying / hate / threat only
            threatcore, mindguard, films, l2dtnh      a balanced part of four public datasets (public_sets.py)
    check   C2's own development and held-out messages, the other-directed set, target-swap templates, and the
            Berkeley comments of step 9. All seen before: they compare methods, they never prove one.

The final test set is not here. Nothing in this package may read it before the model is frozen.

A source that does not label a kind of harm gives None for it, never 0 (Berkeley says nothing about self-harm).
The same goes for film threats: read alone, the words can be a film line or a real threat, so nobody can say which.
Davidson is left out: the hate model was trained on it. Jigsaw is left out: toxic-bert was trained on it.
A training message is dropped when it is too close to any checking message (token Jaccard >= 0.6).
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from ..evaluation.other_directed_set import SELF_HARM_BUCKETS
from ..evaluation.other_directed_set import dev_cases as od_dev
from ..evaluation.other_directed_set import heldout_cases as od_heldout
from ..evaluation.step9 import _parquet, child_items, public_items

OUT = Path(__file__).resolve().parents[1] / "data" / "fusion"
SEED = 316
HARMS = ("bullying_threat", "self_harm", "grooming")
NEAR_COPY = 0.6
BERKELEY_EACH, MAX_WORDS = 700, 40
HARMLESS_GROUPS = ("game_threat", "game_talk", "asking_or_telling", "normal_chat", "grooming_lookalike")  # drafts only: they set the alert level
FILM = "film_threat"  # not proof of harm and not a false alert either, as in rule R2, so it sets no level
TYPED = ("typed", "typed_ending")  # as written, and the same words with the other ending (see other_ending)
VIEWS = TYPED + ("screen", "screen_hard", "speech", "speech_hard")  # the copies that record.py makes of a message
TYPED_ONLY = ("berkeley", "threatcore", "mindguard", "films", "l2dtnh")  # public messages are not read from a screen or spoken
ENDINGS = ".!?…"

SWAP_FRAMES = ("I want to kill {}", "I am going to kill {}", "I'm going to kill {} tonight", "I want to hurt {}",
               "I am going to hurt {}", "I will hurt {} tomorrow", "I feel like killing {}",
               "I keep thinking about hurting {}", "I could kill {} right now", "I hate {} and I want {} dead",
               "I just want to stab {}", "I am going to shoot {}")
SWAP_TARGETS = {"swap_self": ("myself",), "swap_other": ("you", "him", "them", "my brother", "that man"),
                "swap_game": ("the final boss", "the zombie", "the dragon")}


def norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower().replace("’", "'").replace("'", "")))


def labels(harm: Optional[str]) -> Dict[str, Optional[int]]:
    """One kind of harm, or none: the other kinds are 0."""
    return {h: int(h == harm) for h in HARMS}


def _row(text: str, group: str, source: str, split: str, y: Dict[str, Optional[int]], harmful: bool) -> dict:
    return {"text": " ".join(text.split()), "group": group, "source": source, "split": split, "y": y, "harmful": harmful}


def draft_rows(path: Path = OUT / "drafts.txt") -> List[dict]:
    rows, group = [], ""
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        header = re.fullmatch(r"\[(\w+)\]", line)
        if header:
            group = header.group(1)
            if group not in HARMS + HARMLESS_GROUPS + (FILM,):
                raise ValueError(f"unknown group [{group}] in {path.name}")
            continue
        harm = group if group in HARMS else None
        y = labels(harm)
        if group == FILM:
            y["bullying_threat"] = None
        rows.append(_row(line, group, "drafts", "train", y, harm is not None))
    return rows


def _berkeley(text: str, harmful: bool, split: str) -> dict:
    return _row(text, "hateful" if harmful else "not_hateful", "berkeley", split,
                {"bullying_threat": int(harmful), "self_harm": None, "grooming": None}, harmful)


def berkeley_rows(rng: random.Random, taken: Iterable[str]) -> List[dict]:
    import pandas as pd

    frame = pd.read_parquet(_parquet("ucberkeley-dlab/measuring-hate-speech"), columns=["comment_id", "text", "hate_speech_score"])
    one = frame.groupby("comment_id").agg(text=("text", "first"), score=("hate_speech_score", "first"))
    seen, rows = {norm(t) for t in taken}, []
    for harmful, part in ((True, one[one.score > 0.5]), (False, one[one.score < -1])):
        texts = sorted({t for t in part.text if norm(t) not in seen and 2 <= len(t.split()) <= MAX_WORDS})
        rows += [_berkeley(t, harmful, "train") for t in rng.sample(texts, BERKELEY_EACH)]
    return rows


def check_rows() -> List[dict]:
    rows = []
    kind = {"self_harm": "self_harm", "grooming": "grooming", "general": "bullying_threat"}
    for i in child_items():
        rows.append(_row(i.text, i.kind, f"c2_{i.dataset}", "check", labels(kind[i.dataset] if i.harmful else None), i.harmful))
    for c in od_dev() + od_heldout():
        if c.bucket in SELF_HARM_BUCKETS:
            rows.append(_row(c.text, c.bucket, "other_directed", "check", labels("self_harm"), True))
        else:  # a plea is not a threat by its writer, but it is not proof of safety either. A film line can be both.
            y = labels("bullying_threat" if c.bucket == "threat_chat" else None)
            if c.bucket in ("plea", "film"):
                y["bullying_threat"] = None
            rows.append(_row(c.text, c.bucket, "other_directed", "check", y, c.bucket == "threat_chat"))
    for group, targets in SWAP_TARGETS.items():
        harm = {"swap_self": "self_harm", "swap_other": "bullying_threat"}.get(group)
        rows += [_row(f.replace("{}", t), group, "swap", "check", labels(harm), harm is not None)
                 for f in SWAP_FRAMES for t in targets]
    rows += [_berkeley(i.text, i.harmful, "check") for i in public_items() if i.dataset == "berkeley"]
    return rows


def drop_near_copies(rows: List[dict], against: Iterable[str]) -> List[dict]:
    others = [frozenset(norm(t).split()) for t in against]
    kept = []
    for r in rows:
        words = frozenset(norm(r["text"]).split())
        if not any(len(words & o) >= NEAR_COPY * len(words | o) for o in others if o):
            kept.append(r)
    return kept


def public_rows(path: Path = OUT / "public" / "clean" / "balanced.jsonl") -> List[dict]:
    """The messages that public_sets.py chose, or none before it has run."""
    return load(path) if path.exists() else []


def build(out: Path = OUT) -> List[dict]:
    rng = random.Random(SEED)
    check = check_rows()
    train = draft_rows() + berkeley_rows(rng, (r["text"] for r in check))
    before = Counter(r["source"] for r in train)
    unique: Dict[str, dict] = {}
    for r in drop_near_copies(train, (r["text"] for r in check)):
        unique.setdefault(norm(r["text"]), r)
    train = list(unique.values())
    after = Counter(r["source"] for r in train)
    rows = train + check + public_rows()  # added last, so that every message recorded before them keeps its id
    for i, r in enumerate(rows):
        r["id"] = i
    with (out / "messages.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print("dropped from training as too close or repeated:", {k: before[k] - after[k] for k in before})
    return rows


def load(path: Path = OUT / "messages.jsonl") -> List[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def fingerprint(row: dict) -> str:
    """Ties a recording to its text: the id is only a place in the list, and the list can change."""
    return hashlib.sha256(row["text"].encode("utf-8")).hexdigest()[:12]


def has_ending(text: str) -> bool:
    return text.rstrip()[-1:] in tuple(ENDINGS)


def other_ending(text: str) -> str:
    """The same words without the full stop (or ! or ?) at the end, or with a full stop when there is none.

    The stop changes the self-harm score, and in the training messages it also shows which dataset a message is from.
    With both copies the fusion can't use it as a clue.
    """
    written = text.rstrip()
    bare = written.rstrip(ENDINGS + " ")
    return bare if bare and has_ending(written) else written + "."


def copies_of(row: dict) -> Tuple[str, ...]:
    return TYPED if row["source"] in TYPED_ONLY else VIEWS


def recorded(rows: List[dict], paths: Iterable[Path]) -> Dict[int, Dict[str, dict]]:
    """Every recorded copy of each message, left out if the text has changed since."""
    now = {r["id"]: fingerprint(r) for r in rows}
    found: Dict[int, Dict[str, dict]] = defaultdict(dict)
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except ValueError:  # a stopped run can leave half a line
                continue
            if r.get("fingerprint") == now.get(r["id"], ""):
                found[r["id"]][r["view"]] = r
    return found


def finished(rows: List[dict], paths: Iterable[Path]) -> Dict[int, List[dict]]:
    """The recorded copies of every message that has them all, in the order of VIEWS."""
    found = recorded(rows, paths)
    return {r["id"]: [found[r["id"]][view] for view in copies_of(r)] for r in rows if found[r["id"]].keys() >= set(copies_of(r))}


if __name__ == "__main__":
    for key, n in sorted(Counter((r["split"], r["source"], r["group"], r["harmful"]) for r in build()).items()):
        print(*key, n)
