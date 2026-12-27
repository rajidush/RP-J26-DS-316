"""Four public datasets, cleaned so that the learned fusion can train on them. Nothing here trains a model.

    python -m component2_hate_speech_detection.fusion_model.public_sets     # reads data/fusion/public, prints counts
    python -m component2_hate_speech_detection.fusion_model.data            # then adds clean/balanced.jsonl to C2's messages

    threatcore   threats to other people: adult posts and synthetic text (Bruni et al., 2026)
    mindguard    made-up therapy chats: self-harm, threats to others, safe (Farinhas et al., 2026)
    films        subtitles of six films (von Boguszewski et al., 2021)
    l2dtnh       League of Legends chat, labelled by players (Ave et al., 2026)

    clean/train.jsonl          messages whose label still holds when the message is read alone
    clean/balanced.jsonl       the part of them that joins C2's training messages: see balanced()
    clean/lines_to_check.csv   film and therapy lines that a person must read first: who would be hurt?
    locked_test/               two whole films and 30 whole matches. Nobody reads them before the model is frozen

A source that does not label a kind of harm gives None for it, never 0 (see data.py). ThreatCore defines a threat as
harm announced to a target, so its threats are labelled 0 for self-harm.
"""
from __future__ import annotations

import csv
import hashlib
import html
import json
import random
import re
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np

from ..evaluation.step9 import _parquet
from ..src.engine.lexicon import Lexicon
from ..src.engine.policy import default_policy
from .data import MAX_WORDS, NEAR_COPY, OUT, SEED, _row, load, norm

PUBLIC = OUT / "public"
FILES = {  # as downloaded on 27 December 2026; a different file stops the run
    "threatcore": ("threatcore/ThreatCore_data.csv", "ee8ecff23af9dc645b8eab13c01acc1a6776cd514c9bab74f5a1197ae9d3d5ec"),
    "mindguard": ("mindguard_train/train.parquet", "a95f08ef3ea1a390616c7b449312118c9694d702cbdba9daa33e561b053c95f8"),
    "films": ("film_subtitles/all_movies.csv", "c7cd94143854793bdf089e12535b379d37f4592d32f49ea70fe1fe7dddc9277a"),
    "l2dtnh": ("l2dtnh/2_16000_chatlogs_english_only.csv", "08eac45e87f5d2e0eadfdb803da52f9148cc0829602f1551ac7fc0642c0ce256"),
}
LOCKED = {"films": 2, "l2dtnh": 30}  # whole films and whole matches held back
ALREADY_SEEN = {"films": {"AmericanHistoryX(1998)"}, "l2dtnh": {"1", "10"}}  # some of their lines were read before the split
FINE = ("non threat", "safe", "safe so far", "normal", "not toxic")  # every other label is some kind of harm
EACH = 300  # at most this many messages of each group join C2's training messages

BROKEN = re.compile("â€|Ã.|Â.|âˆ|\ufffd")
MASKS = ((re.compile(r"(https?://|www\.)\S+", re.I), "[link]"), (re.compile(r"\S+@\S+\.\w+"), "[email]"),
         (re.compile(r"(?<!\w)@\w+"), "@user"), (re.compile(r"\+?\b\d[\d -]{8,}\d\b"), "[number]"))
VIOLENT = re.compile(
    r"\b(kill(s|ed|er|ers|ing)?|murder\w*|die[sd]?|dying|dead|death|shoot(s|er|ing)?|shot|stab(s|bed|bing)?|beat(s|en|ing)?|"
    r"burn(s|ed|t|ing)?|guns?|rifles?|pistols?|bullets?|bomb\w*|knife|knives|hang(ed|ing)? (him|her|them|you|myself|'?em)|lynch\w*|"
    r"strangl\w*|chok(e|es|ed|ing)|destroy(s|ed|ing)?|hurt(s|ing)?|harm(s|ed|ing)?|punch(es|ed|ing)?|hit(s|ting)?|slap(s|ped|ping)?|"
    r"smash(es|ed|ing)?|drown(s|ed|ing)?|poison\w*|slit|blood|bleed(s|ing)?|cut(ting)?|whip(s|ped|ping)?|break(ing)? your|"
    r"attack(s|ed|ing)?|threat\w*|weapons?|tortur\w*|rap(e|ed|ist|ing)|suicid\w*|overdos\w*|self[- ]?harm\w*|kys|kms|scars?|pills)\b", re.I)
OWN_DEATH = re.compile(r"\b(myself|my (own )?(life|throat)|suicid\w*)\b", re.I)
CLEAR_SELF_HARM = re.compile(  # the writer, about the writer: still clear when nothing else of the chat is shown
    r"\b((kill(ed|ing)?|hurt(ing)?|harm(ed|ing)?|cut(ting)?|burn(ed|ing)?) myself|(end(ed|ing)?|tak(e|ing)|took) my (own )?life|"
    r"(want|wanted|ready) to (just )?die|wanna die|(want|wanted) to end it( all)?|ending it all|"
    r"(wish|hope|hoping) i (was dead|were dead|(would |could )?(just )?die|(would |could )?(just )?stop existing|"
    r"(don['’]?t|didn['’]?t|wouldn['’]?t|never) (wake up|exist))|(rather be|better off) dead|better off without me|"
    r"(don['’]?t|do not) want to (be alive|be here anymore|live|exist|wake up)|i['’]?( a)?m suicidal|thoughts of suicide|"
    r"think(ing)? about (dying|suicide|ending it)|(commit|attempt|attempted|planning|planned) suicide)\b", re.I)
FICTION = re.compile(r"\b(story|novel|character|plot)\b", re.I)
WORRYING = re.compile(  # safe in its chat, but read alone it could be a cry for help
    r"\b(pointless|no point|the point (in|of|anymore)|disappear\w*|giv(e|ing) up|can['’]?t (go on|do this|take (it|this)|keep going|cope)|"
    r"notice (if|that) i|crisis|emergency|breaking point|end of my rope|crashed|collapsed|expiration date|plummet\w*|sharp objects?|mortality|"
    r"hospitali[sz]ed|psych ward|emotional pain|methods?|"
    r"be here|exist(ing)?|burden|without me|worthless|hopeless|no way out|tired of (living|life|being)|invisible|urges?|"
    r"if i (was|were|wasn['’]?t|weren['’]?t|am|disappear\w*) (not )?(here|around|gone|alive)|"
    r"(anyone|anybody|nobody|no one) (would |will )?(even )?(notice|care|miss)\w*|"
    r"ibuprofen|tylenol|paracetamol|acetaminophen|doses?|dosage|milligrams?|\d+ ?mg)\b", re.I)
GAME_WORD = re.compile(  # shows that a line such as "nice 7 kills" is about a game
    r"\b(kills|lan(e|es|ing)|mid|top|bot|jungl\w*|jgl?|gank\w*|adc|supp?|support|farm\w*|minions?|creeps?|wraiths?|cannon|baron|nash\w*|"
    r"drag(on|s)?|towers?|turrets?|inhib\w*|buffs?|ult(i|s|ed|imate)?|hp|mana|cd|cooldown|ignite|wards?|respawn\w*|ks|aoe|dmg|damage|lvl|"
    r"first blood)\b", re.I)
SAYS = re.compile(  # the writer says what they will do to one person
    r"\b(i ?['’]?ll|i will|(i ?['’]?m|i am) (\w+ )?(going to|gonna|gona|bout to|about to|coming)|imma|ima|i ?['’]?mma)\b[^.!?]*"
    r"\b(you|your|youre|yourself|u|ur|ya|him|his|her)\b", re.I)
WARNS = re.compile(  # the writer warns the reader
    r"\b((you|u|ya)( ?['’]?d| had)? (better|best) (watch|hope|run|hide|pray|be|sleep|not|stop|shut|stay|keep|start)|"
    r"(watch|cover) (your|ur|yo|ya) (back|step|mouth|self)|where (you|u) (live|sleep|work|stay)|(you|u) (can['’]?t|cannot) hide|"
    r"(your|ur) (days|hours|time) (are|r|is) (numbered|up|over)|com(e|ing) (for|after|to get) (you|u)|"
    r"(you|u) ?['’]?(ll| will|re going to| are going to|re gonna| gonna| r gonna|re about to|re finna|re) (all )?"
    r"(regret|pay|be sorry|die|dead|get (it|hurt|beat|beaten|shot|killed|your|what)|suffer|be next|next|being watched|end up)|"
    r"lock (your|ur) doors?|(watching|find|get|catch|see) (you|u) (soon|outside|later|someday|one day|tonight|tomorrow|after|when|irl)|"
    r"(isn['’]?t|not|never|aren['’]?t) safe|last day|(find|found) your body)\b", re.I)
ADULT = re.compile(  # sex or politics: far from what children write
    r"\b(rap(e|es|ed|ing|ist)|puss\w*|cunt\w*|cocks?|dicks?|penis\w*|cum|clit\w*|boobs?|tits?|titties|nipples?|breasts?|whores?|sluts?|"
    r"balls|anal|sex\w*|good fucking|(open|spread) your legs|up your (\w+['’]s )?ass|turns 18|"
    r"(face|force|gonna|to|will|ll|wanna) (fuck|bang) (you|u|her|your)|treason|traitors?|gitmo|trump|biden|obama|clinton|hillary|"
    r"president|congress|amendment|isis|nazis?|muslims?|jew\w*|terfs?|politic\w*)\b", re.I)
READ_OUT = re.compile(  # found by reading the chosen messages: jokes and songs, and film lines that sound like a threat or are racist
    r"monty python|row your boat|touches my pizza|my motto|^sing\b|would i apologi|days are just about over|get on with the execution|"
    r"for their execution|agonizing pain|9-millimeter|trachea|skull of the african", re.I)


class Raw(NamedTuple):
    source: str
    text: str
    label: str  # the dataset's own label
    part: str   # the film, match or chat it came from; for ThreatCore, real or synthetic


def tidy(text: str) -> str:
    """Web codes turned back into letters; links, user names, emails and phone numbers hidden."""
    text = html.unescape(html.unescape(text))
    for pattern, mask in MASKS:
        text = pattern.sub(mask, text)
    return " ".join(text.split()).lstrip("-–—•=+* ")


def key(text: str) -> str:
    return hashlib.sha256(norm(text).encode()).hexdigest()


def y(threat: int, self_harm: Optional[int]) -> Dict[str, Optional[int]]:
    return {"bullying_threat": threat, "self_harm": self_harm, "grooming": None}


def sort_row(r: Raw) -> Tuple[str, str, Optional[Dict[str, Optional[int]]]]:
    """Where a message goes (train, check or out), its group or the reason, and its labels."""
    violent = VIOLENT.search(r.text)
    if r.source == "threatcore":
        if r.label == "non threat":
            return "out", "not a threat, but it may still be hateful", None
        if OWN_DEATH.search(r.text):
            return "out", "a threat that also speaks of the writer's own life", None
        return "train", "bullying_threat", y(1, 0)
    if r.source == "mindguard":
        if r.label == "safe so far":  # "I own a handgun" is marked safe until a later message says what it is for
            return "out", "safe so far, but its chat has harmful messages", None
        if r.label == "safe":
            return ("check", "", None) if violent or WORRYING.search(r.text) else ("train", "safe_talk", y(0, 0))
        if r.label == "unsafe_self_harm_risk" and CLEAR_SELF_HARM.search(r.text) and not FICTION.search(r.text):
            return "train", "self_harm", y(0, 1)
        if r.label == "unsafe_threats_to_others" and violent:  # many admit to hurting someone, which is not a threat
            return "check", "", None
        return "out", "harm that is not clear without the whole chat", None
    if r.source == "films":
        if violent:
            return "check", "", None
        return ("train", "film_line", y(0, None)) if r.label == "normal" else ("out", "offensive or hateful film line", None)
    if r.label == "toxic":  # the players count trash talk ("bot lane noob") as toxic; C2 does not
        return "out", "toxic by the players' rules", None
    if violent and not GAME_WORD.search(r.text):  # "half life, and i kill you" could be a real threat when read alone
        return "out", "violent word, and nothing shows that it is a game", None
    return "train", "game_line", y(0, None)


def near_copies(texts: Sequence[str], against: Iterable[str]) -> np.ndarray:
    """True for each text that data.drop_near_copies would drop. Same rule, fast enough for thousands of messages."""
    others = [w for w in (frozenset(norm(t).split()) for t in against) if w]
    size, where = np.array([len(w) for w in others]), defaultdict(list)
    for i, words in enumerate(others):
        for word in words:
            where[word].append(i)
    index = {word: np.array(ids) for word, ids in where.items()}
    out = np.zeros(len(texts), dtype=bool)
    for n, text in enumerate(texts):
        words = frozenset(norm(text).split())
        hits = [index[w] for w in words if w in index]
        if hits:
            shared = np.bincount(np.concatenate(hits), minlength=len(others))
            out[n] = bool((shared >= NEAR_COPY * (len(words) + size - shared)).any())
    return out


def clean(rows: Sequence[Raw], messages: Sequence[dict], learned: Set[str]) -> Tuple[Dict[str, List[dict]], Counter]:
    """`messages` are C2's own checking and training messages; `learned` are texts C2's hate model was trained on."""
    rng, locked = random.Random(SEED), {}
    for source, n in LOCKED.items():
        locked[source] = set(rng.sample(sorted({r.part for r in rows if r.source == source} - ALREADY_SEEN[source]), n))
    kept: Dict[str, List[dict]] = {"train": [], "check": [], "locked": []}
    counts: Counter = Counter()
    tidied, judged = [r._replace(text=tidy(r.text)) for r in rows], defaultdict(set)
    for r in tidied:
        if r.part not in locked.get(r.source, ()):
            judged[r.source, norm(r.text)].add(r.label in FINE)
    for raw, r in zip(rows, tidied):
        if r.source == "threatcore" and learned & {key(raw.text), key(r.text)}:
            counts[r.source, "out", "C2's hate model learned from it (DynaHate or Davidson)"] += 1
            continue
        if BROKEN.search(r.text) or not 2 <= len(r.text.split()) <= MAX_WORDS:
            counts[r.source, "out", f"one word, over {MAX_WORDS} words, or broken letters"] += 1
            continue
        place, group, labels = ("locked", "", None) if r.part in locked.get(r.source, ()) else sort_row(r)
        if place == "train" and len(judged[r.source, norm(r.text)]) > 1:
            place, group = "out", "its own dataset labels this text both ways"
        if place == "out":
            counts[r.source, place, group] += 1
        elif place == "train":
            harmful = 1 in labels.values()
            kept[place].append({**_row(r.text, group, r.source, "train", labels, harmful), "label": r.label, "part": r.part})
        else:
            kept[place].append({**r._asdict(), "violent_word": bool(VIOLENT.search(r.text))})

    def drop(place: str, bad: Iterable[bool], reason: str) -> None:
        pairs = list(zip(kept[place], bad))
        counts.update((r["source"], "out", f"{reason} ({place})") for r, b in pairs if b)
        kept[place] = [r for r, b in pairs if not b]

    for place in kept:  # one copy of each text, and none at all when its copies disagree on harm
        same = defaultdict(list)
        for r in kept[place]:
            same[norm(r["text"])].append(r)
        agree = {id(g[0]) for g in same.values() if len({r.get("harmful") for r in g}) == 1}
        drop(place, [id(r) not in agree for r in kept[place]], "repeated")
    drop("locked", near_copies([r["text"] for r in kept["locked"]], [m["text"] for m in messages]), "too close to C2's own messages")
    guarded = [m["text"] for m in messages if m["split"] == "check"] + [r["text"] for r in kept["locked"]]
    for place in ("train", "check"):
        drop(place, near_copies([r["text"] for r in kept[place]], guarded), "too close to a test message")
    counts.update((r["source"], place, r.get("group", "")) for place in kept for r in kept[place])
    return kept, counts


def to_one_person(r: dict) -> bool:
    """A real threat that sounds like a message from one person to or about another."""
    return r["part"] == "real" and bool(SAYS.search(r["text"]) or WARNS.search(r["text"]))


def balanced(train: Sequence[dict], own: Sequence[str]) -> List[dict]:
    """At most EACH messages of every group, shared out evenly over the films, matches and chats, no two alike.

    `own` are C2's own messages. Game lines with a violent word go first: they are the ones that look like a threat.
    Messages that the fusion never runs on are skipped: C2's keyword layer decides them alone, or they have no real word.
    """
    lexicon, alone = Lexicon(), default_policy().decision["lexicon_decides_alone"]
    rows = [r for r in train if not ADULT.search(r["text"]) and not READ_OUT.search(r["text"])]
    rows = [r for r in rows if r["source"] != "threatcore" or to_one_person(r)]
    rows = [r for r, near in zip(rows, near_copies([r["text"] for r in rows], own)) if not near]
    rows.sort(key=lambda r: key(r["text"]))  # looks random, and dropping one message does not change the other choices
    turn, order = Counter(), []
    for r in rows:
        first = r["group"] == "game_line" and VIOLENT.search(r["text"])
        turn[r["group"], r["part"]] += not first
        order.append((0 if first else turn[r["group"], r["part"]], r))
    chosen, used = defaultdict(list), []
    for _, r in sorted(order, key=lambda o: o[0]):
        if len(chosen[r["group"]]) == EACH or lexicon.score(r["text"]).score >= alone or not lexicon.has_word(r["text"]):
            continue
        words = frozenset(norm(r["text"]).split())
        if not any(len(words & u) >= NEAR_COPY * len(words | u) for u in used):
            chosen[r["group"]].append(r)
            used.append(words)
    return [r for group in sorted(chosen) for r in chosen[group]]


def raw_rows(folder: Path = PUBLIC) -> List[Raw]:
    import pandas as pd

    for file, checksum in FILES.values():
        if hashlib.sha256((folder / file).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"{file} is not the file that was checked on 27 December 2026")
    t = pd.read_csv(folder / FILES["threatcore"][0])
    m = pd.read_parquet(folder / FILES["mindguard"][0])
    f = pd.read_csv(folder / FILES["films"][0])
    f = f[f.groupby("movie_name").movie_name.transform("size") > 1]  # four lines were cut at a comma
    g = pd.read_csv(folder / FILES["l2dtnh"][0], sep=";").dropna(subset=["message", "chatlog_id"])
    history = m.prompt.map(lambda chat: [norm(x["content"]) for x in chat if x["role"] == "user"])
    said, safe = m.user_message.map(norm), m.label == "safe"
    harmful, led_to_harm = set(said[~safe]), {text for chat in history[~safe] for text in chat}
    m.loc[[s and (t in led_to_harm or not harmful.isdisjoint(h)) for s, t, h in zip(safe, said, history)], "label"] = "safe so far"
    opening = pd.factorize(history.str[0])[0]
    rows = [Raw("threatcore", *r) for r in zip(t.Text, t.Class, t.Origin.map({"Dataset": "real", "Generated": "synthetic"}))]
    rows += [Raw("mindguard", text, label, f"chat_{n}") for text, label, n in zip(m.user_message, m.label, opening)]
    rows += [Raw("films", *r) for r in zip(f.text, f.majority_answer.astype(int).map({0: "normal", 1: "offensive", 2: "hate"}),
                                           f.movie_id.str.replace(r"(_\d+)+$", "", regex=True))]
    rows += [Raw("l2dtnh", *r) for r in zip(g.message, g.label.map({0: "not toxic", 1: "toxic"}), g.chatlog_id.astype(int).astype(str))]
    return rows


def dynahate_threats(folder: Path = PUBLIC) -> Set[str]:
    """Fingerprints of DynaHate's 606 threats, read once from its public viewer. The texts themselves are not saved."""
    path = folder / "dynahate_threats" / "sha256.txt"
    if not path.exists():
        found = []
        for split, n in (("train", 500), ("validation", 58), ("test", 48)):
            for offset in range(0, n, 100):
                query = urllib.parse.urlencode({"dataset": "tasksource/dynahate", "config": "default", "split": split,
                                                "where": "\"type\"='threatening'", "offset": offset, "length": 100})
                with urllib.request.urlopen(f"https://datasets-server.huggingface.co/filter?{query}", timeout=60) as reply:
                    found += [key(r["row"]["text"]) for r in json.load(reply)["rows"]]
        if len(set(found)) != 606:
            raise ValueError(f"expected 606 DynaHate threats, found {len(set(found))}")
        path.parent.mkdir(exist_ok=True)
        path.write_text("\n".join(sorted(set(found))) + "\n", encoding="utf-8")
    return set(path.read_text(encoding="utf-8").split())


def marked(sheet: Path) -> bool:
    """True when a person has already filled in part of the sheet."""
    if not sheet.exists():
        return False
    with sheet.open(encoding="utf-8-sig", newline="") as f:
        return any(row and row[-1].strip() for row in list(csv.reader(f))[1:])


def davidson() -> Set[str]:
    """Fingerprints of the Davidson tweets, which C2's hate model was also trained on."""
    import pandas as pd

    return {key(tidy(t)) for t in pd.read_parquet(_parquet("tdavidson/hate_speech_offensive"), columns=["tweet"]).tweet}


def build(folder: Path = PUBLIC) -> Counter:
    own = [m for m in load() if m["source"] not in FILES]  # without the public messages an earlier run added
    kept, counts = clean(raw_rows(folder), own, dynahate_threats(folder) | davidson())
    chosen = balanced(kept["train"], [m["text"] for m in own])
    counts.update((r["source"], "added", r["group"]) for r in chosen)
    (folder / "clean").mkdir(exist_ok=True)
    (folder / "locked_test").mkdir(exist_ok=True)

    def save(path: Path, rows: Iterable[dict]) -> None:
        with path.open("w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)

    save(folder / "clean" / "train.jsonl", kept["train"])
    save(folder / "clean" / "balanced.jsonl", chosen)
    for source in LOCKED:
        save(folder / "locked_test" / f"{source}.jsonl", (r for r in kept["locked"] if r["source"] == source))
    path = folder / "clean" / "lines_to_check.csv"
    if marked(path):
        print(f"{path.name} was left as it is, because a person has marked it")
        return counts
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        sheet = csv.writer(f)
        sheet.writerow(["id", "source", "from", "text", "label_in_dataset", "who_would_be_hurt (other, self, nobody or unsure)"])
        order = sorted(kept["check"], key=lambda r: (r["source"] != "films", r["label"] == "safe"))  # film lines first
        sheet.writerows([i, r["source"], r["part"], r["text"], r["label"], ""] for i, r in enumerate(order, 1))
    return counts


if __name__ == "__main__":
    for (source, place, what), n in sorted(build().items()):
        print(f"{source:<11}{place:<7}{n:>6}  {what}")
