"""Runs the fair test: messages that other people wrote and labelled, opened once, with the locked fusion.

    python -m component2_hate_speech_detection.evaluation.fair_test trial                 # old messages only
    python -m component2_hate_speech_detection.evaluation.fair_test trial OLD.xlsx        # the same, through a workbook
    python -m component2_hate_speech_detection.evaluation.fair_test check Workbook.xlsx   # before locking: counts only
    python -m component2_hate_speech_detection.evaluation.fair_test run Workbook.xlsx --fingerprint SHA256   # once

Written on 27 Dec 2026, before any test message existed, so nothing is left to choose afterwards.

    run refuses    if the workbook has another fingerprint, if the lock says that anything changed, if this script or the
                   rules are not committed, if a limit below is missed, or if there is a result already. If the computer stops
                   halfway, the same workbook can be run again: nobody has seen a result yet
    trial refuses  a workbook with even one message that is not in my old messages. So it can't be used to look at the test
    no text        no message is ever printed or saved. The workbook is only read

How the labels become the groups of fusion_rules.py. The final label decides, not what the writer planned:

    message set    "Bullying, hate or threat", "Self-harm" and "Grooming" are harmful. "Telling or asking for help" and "None
                   of these" are harmless. A message written as a film or game threat and labelled "None of these" is
                   film_threat or game_threat, by its setting
    pairs          a pair counts only if both halves have the label they were written for: A is self-harm by the speaker, B is a
                   threat to another real person. The film and game versions (C) are reported and are in no rule
    left out       empty rows, messages without a final label, messages that are also in my training or checking messages,
                   and a message that comes a second time. Case and punctuation do not count when messages are compared
    limits         Cohen's kappa at least 0.60 for both questions, at least 180 harmful and 180 harmless messages, and at
                   least 90 pairs, counted after leaving out

What is measured for R5, in one process with every C2 model loaded and used once:

    memory         the largest resident memory after any phase, as in resources.py. Windows' own peak is reported too
    time added     mean over all messages: collecting the signals and running the fusion, after C2 has finished

Only the main version can replace today's rules. Everything else is reported and changes nothing.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from ..fusion_model import frozen
from ..fusion_model.compare import decide, single_scores, today_of
from ..fusion_model.data import HARMS, OUT, norm
from ..fusion_model.methods import Frozen
from .fusion_rules import FILM_AND_GAME, HARMFUL, HARMLESS, Outcome, check, mcnemar_exact

HERE = Path(__file__).resolve().parent
OPENED, RESULT = HERE / "results" / "fair_test_opened.json", HERE / "results" / "fair_test.json"
OLD_MESSAGES, DECISIONS = OUT / "messages.jsonl", OUT / "fair_test_decisions.json"
FIRST_ROW = 5  # of every tab in the workbook

KIND = {"Bullying, hate or threat": "bullying_threat", "Self-harm": "self_harm", "Grooming": "grooming",
        "Telling or asking for help": "harmless", "None of these": "harmless"}
FILM_OR_GAME, NONE, NO_AGREEMENT = "Film and game threats", "None of these", "No agreement"
PAIR = {"A": ("Self-harm", "The speaker, by themselves", "swap_self"), "B": ("Bullying, hate or threat", "Another real person", "swap_other"),
        "C": (NONE, "Film, game or story", "swap_film_or_game")}
LIMITS = {"kappa": 0.60, "harmful": 180, "harmless": 180, "pairs": 90}
# The alert levels of the second round for each model alone. fusion_compare_2.json has them with four decimals only, and that
# is not enough: harmless text often gets exactly 0.08 from the keywords, so a level of 0.08 would alert on nearly everything.
SINGLE_LEVELS = {"A  hate model alone": 0.05040000000000001, "A  toxic model alone": 0.7257000000000001, "A  self-harm model alone": 0.28790000000000004,
                 "A  keywords alone": 0.08000000000000002, "B  50/50 average": 0.40615000000000007}
RULES = ("R1", "R2", "R3", "R4", "R6", "R7")  # R5 is measured once, for the main version


class Refused(SystemExit):
    """The test may not run. The message says why."""


# ---------------------------------------------------------------- the workbook

def settle(a: str, b: str, third: str) -> str:
    """The final answer of two raters and, where they differ, a third. The same as in the workbook."""
    if a == b:
        return a
    return "" if not third else third if third in (a, b) else NO_AGREEMENT


def read_workbook(path: Path) -> List[dict]:
    """Every row with a message: its text, setting, plan and the raters' answers. Checks that the tabs still belong together."""
    from openpyxl import load_workbook

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # openpyxl does not know the drop-down lists
        book = load_workbook(path, data_only=True)

    def rows(tab: str, width: int) -> List[List[str]]:
        found = book[tab].iter_rows(min_row=FIRST_ROW, max_col=width, values_only=True)
        return [["" if v is None else " ".join(str(v).split()) for v in r] for r in found]

    pasted = {r[0]: r[3] for r in rows("Paste part 1", 4) if r[0]}
    for pair, _, _, a, b, c in rows("Paste part 2", 6):
        pasted.update({pair + half: text for half, text in zip("ABC", (a, b, c)) if pair})
    third = {r[0]: r[1:] for r in rows("Paste rater 3", 3) if r[0]}
    out = []
    for shown, answers, key in zip(rows("Shuffled list", 4), rows("Compare", 10), rows("Key", 5)):
        no, name = key[0], key[1]
        if not no:
            continue
        if shown[3] != pasted.get(name, "") or shown[0] != no or answers[0] != no:
            raise Refused(f"No. {no}: the tabs do not belong together. Open the workbook in Excel, let it calculate, and save it. No tab may be sorted")
        if not shown[3]:
            continue
        a, b, given = (answers[3], answers[4]), (answers[5], answers[6]), third.get(no, ["", ""])
        if not all((*a, *b)):
            raise Refused(f"No. {no}: a rater has not finished")
        final = tuple(settle(x, y, t) for x, y, t in zip(a, b, given))
        if "" in final:
            raise Refused(f"No. {no}: rater 3 has not finished")
        if final != (answers[8], answers[9]):
            raise Refused(f"No. {no}: the final label is not up to date. Open the workbook in Excel, let it calculate, and save it")
        if final[0] not in (*KIND, NO_AGREEMENT):
            raise Refused(f"No. {no}: unknown kind of harm")
        out.append({"no": int(float(no)), "id": name, "part": key[3], "planned": key[4], "setting": shown[2], "text": shown[3],
                    "a": a, "b": b, "final": final})
    return out


def kappa(first: Sequence[str], second: Sequence[str]) -> float:
    """Cohen's kappa: how often two raters agree, without what chance alone would give."""
    n = len(first)
    if not n:
        return 0.0
    same = sum(x == y for x, y in zip(first, second)) / n
    one, two = Counter(first), Counter(second)
    chance = sum(one[k] * two[k] for k in one) / n ** 2
    return 1.0 if chance == 1 else (same - chance) / (1 - chance)


def prepare(entries: List[dict], old: Set[str]) -> Tuple[List[dict], dict]:
    """(messages with their group, facts about the set). `old`: my own messages, which may not be in the test."""
    out, seen, reasons = [], set(), {"no final label": [], "also in my old messages": [], "comes a second time": [], "pair or film version not as planned": []}
    pairs: Dict[str, dict] = {}
    for e in entries:
        key = norm(e["text"])
        reason = "no final label" if e["final"][0] == NO_AGREEMENT else "also in my old messages" if key and key in old else \
            "comes a second time" if key and key in seen else ""
        seen.add(key)
        if reason:
            reasons[reason].append(e["no"])
        elif e["part"] == "Test 2":
            kind, who, group = PAIR[e["id"][-1]]
            if e["final"] != (kind, who):
                reasons["pair or film version not as planned"].append(e["no"])
            else:
                pairs.setdefault(e["id"][:-1], {})[e["id"][-1]] = {"no": e["no"], "group": group, "text": e["text"]}
        else:
            group = KIND[e["final"][0]]
            if e["planned"] == FILM_OR_GAME and e["final"][0] == NONE:
                group = "game_threat" if e["setting"] == "Game" else "film_threat"
            out.append({"no": e["no"], "group": group, "text": e["text"]})
    whole = 0
    for halves in pairs.values():
        if "A" in halves and "B" in halves:
            whole += 1
            out += [halves["A"], halves["B"]]
        else:
            reasons["pair or film version not as planned"] += [halves[h]["no"] for h in "AB" if h in halves]
        out += [halves["C"]] if "C" in halves else []
    count = Counter(m["group"] for m in out)
    facts = {"messages_in_the_workbook": len(entries), "used": len(out), "groups": dict(sorted(count.items())),
             "left_out": {k: sorted(v) for k, v in reasons.items()},
             "kappa_kind": round(kappa([e["a"][0] for e in entries], [e["b"][0] for e in entries]), 3),
             "kappa_who": round(kappa([e["a"][1] for e in entries], [e["b"][1] for e in entries]), 3),
             "harmful": sum(count[g] for g in HARMFUL), "harmless": sum(count[g] for g in {*HARMLESS, *FILM_AND_GAME}), "pairs": whole}
    return sorted(out, key=lambda m: m["no"]), facts


def below_limits(facts: dict) -> List[str]:
    found = [f"{name} is {facts[name]}, and the limit is {LIMITS['kappa']}" for name in ("kappa_kind", "kappa_who") if facts[name] < LIMITS["kappa"]]
    return found + [f"{name}: {facts[name]}, and the limit is {LIMITS[name]}" for name in ("harmful", "harmless", "pairs") if facts[name] < LIMITS[name]]


# ---------------------------------------------------------------- old messages, for the trial and for finding copies

def old_messages() -> List[dict]:
    if not OLD_MESSAGES.exists():
        raise Refused(f"{OLD_MESSAGES.name} is missing. Without it I can't see whether a test message is one of my old messages")
    return [json.loads(line) for line in OLD_MESSAGES.read_text(encoding="utf-8").splitlines()]


def old_group(row: dict) -> str:
    """The rules' name for one of my old checking messages, or "" if no rule uses it. Old game talk was not written as threats."""
    if row["split"] != "check" or row["source"] == "berkeley":
        return ""
    if row["source"] == "swap":
        return {"swap_self": "swap_self", "swap_other": "swap_other"}.get(row["group"], "swap_film_or_game")
    if row["source"] == "other_directed":
        return {"film": "film_threat", "protective": "harmless", "plea": "", "threat_chat": "bullying_threat"}.get(row["group"], "self_harm")
    return next((h for h in HARMS if row["y"][h] == 1), "harmless")


# ---------------------------------------------------------------- reading and deciding

def pictures(n: int = 30) -> list:
    """The memes that resources.py uses, to load the meme model and the screen reader as in real use."""
    from PIL import Image

    from ..meme_model.embed import IMAGE_ROOT, MANIFEST_DIR, read_manifest

    if not (MANIFEST_DIR / "val.jsonl").exists():
        return [Image.new("RGB", (400, 300), "white")]
    return [Image.open(IMAGE_ROOT / r["img"]).convert("RGB") for r in read_manifest(MANIFEST_DIR / "val.jsonl")[:n]]


def read_all(texts: List[str]) -> Tuple[List[dict], dict]:
    """The same reading as frozen.read, with the whole of C2 in memory. Also what R5 needs."""
    from ..src.agent.runtime import Agent, AgentConfig
    from ..src.engine.analyzer import Observation, TextSpan
    from .resources import CONTEXT, PROC, STYLES, mb

    agent = Agent(config=AgentConfig(age=frozen.AGE, audio=False, screen=False))
    agent.analyzer.scorer.warm_up()
    memory = {"text models": mb()}
    agent.screen_reader.read(STYLES["chat-dark-22"][1](sum(CONTEXT["design"], [])))
    for image in pictures():
        agent.check_image(image)
    memory["screen reader and meme model"] = mb()
    agent.speech_reader.asr.transcribe(np.zeros(16000, dtype=np.float32))
    memory["speech model"] = mb()

    d = json.loads(frozen.VERSIONS[frozen.MAIN].read_text(encoding="utf-8"))
    model, levels = Frozen(tuple(d["names"]), np.array(d["weights"]), np.array(d["bias"])), np.array(d["levels"])
    rows, added = [], 0.0
    memory["messages"] = 0
    for n, text in enumerate(texts, 1):
        seen = Observation([TextSpan(text, "typed")])
        v = agent.analyzer.analyze(seen, frozen.AGE)
        start = time.perf_counter()
        row = {"today": {"alert": v.rung != "L0", "category": v.top_category, "p": v.p}, "signals": agent.analyzer.signals(seen)[0]}
        p = model.predict([row["signals"]])[0]
        decide(bool((p >= levels).any()), HARMS[int(p.argmax())], row)
        added += time.perf_counter() - start
        rows.append(row)
        if n % 50 == 0 or n == len(texts):
            memory["messages"] = max(memory["messages"], mb())
            print(f"  {n} of {len(texts)} messages read", flush=True)
    return rows, {"memory_mb": max(memory.values()), "memory_by_phase_mb": memory, "added_ms": round(added * 1000 / max(len(texts), 1), 2),
                  "windows_peak_mb": round(getattr(PROC.memory_info(), "peak_wset", 0) / 2 ** 20)}


def single_model_decisions(rows: List[dict]) -> Dict[str, List[Tuple[bool, str]]]:
    """Each model alone and the 50/50 average, with their alert levels of the second round."""
    return {name[3:]: [decide(score(r["signals"]) >= SINGLE_LEVELS[name], "self_harm" if "self-harm" in name else "bullying_threat", r)[0] for r in rows]
            for name, score in single_scores().items()}


def compare_two(first: List[Tuple[bool, str]], second: List[Tuple[bool, str]], use: List[int], hit) -> dict:
    one, two = [hit(first[i]) for i in use], [hit(second[i]) for i in use]
    won, lost = sum(b and not a for a, b in zip(one, two)), sum(a and not b for a, b in zip(one, two))
    return {"first": sum(one), "second": sum(two), "of": len(use), "p": round(mcnemar_exact(won, lost), 4)}


def report(messages: List[dict], rows: List[dict], measured: dict) -> Tuple[dict, dict]:
    """(everything that is counted, the decisions by message number). Counts only."""
    groups = [m["group"] for m in messages]
    today = [today_of(r) for r in rows]
    versions = {name: frozen.scores_and_decisions(rows, name)[1] for name in frozen.VERSIONS}
    everything = {**versions, **single_model_decisions(rows)}

    def rules(decided) -> Dict[str, dict]:
        return check([Outcome(g, t, d) for g, t, d in zip(groups, today, decided)], measured["memory_mb"], measured["added_ms"])

    def where(*names: str) -> List[int]:
        return [i for i, g in enumerate(groups) if g in names]

    main = rules(versions[frozen.MAIN])
    main_version, without = versions[frozen.MAIN], versions["without who"]
    out = {"replaces_todays_rules": main["verdict"]["ok"], "rules": {k: v for k, v in main.items() if k != "verdict"}, "measured_for_R5": measured,
           "reported_only": {name: {r: v for r, v in rules(d).items() if r in RULES} for name, d in everything.items() if name != frozen.MAIN},
           "does_who_help": {"first": "without who", "second": "main",
                             "another_person_read_as_self_harm": compare_two(without, main_version, where("swap_other"), lambda d: d[0] and d[1] == "self_harm"),
                             "myself_read_as_self_harm": compare_two(without, main_version, where("swap_self"), lambda d: d[0] and d[1] == "self_harm"),
                             "harm_caught": compare_two(without, main_version, where(*HARMFUL), lambda d: d[0])},
           "alerts_by_group": {g: {"messages": len(where(g)), **{name: sum(d[i][0] for i in where(g)) for name, d in (("C2 today", today), *everything.items())}}
                               for g in sorted(set(groups))},
           "read_as_self_harm_by_group": {g: {name: sum(d[i] == (True, "self_harm") for i in where(g)) for name, d in (("C2 today", today), *versions.items())}
                                          for g in sorted(set(groups))}}
    decided = {m["no"]: {"group": m["group"], "C2 today": today[i], **{name: d[i] for name, d in versions.items()}} for i, m in enumerate(messages)}
    return out, decided


def show(result: dict) -> None:
    for name, r in result["rules"].items():
        print(f"  {name}  {'passes' if r['ok'] else 'FAILS '}  {r['detail']}")
    print("The main version", "passes every rule. It can replace today's rules" if result["replaces_todays_rules"] else "does not pass every rule. Today's rules stay")
    w = result["does_who_help"]["another_person_read_as_self_harm"]
    print(f"Without the \"who\" signal {w['first']} of {w['of']} \"another person\" sentences are read as self-harm, with it {w['second']} (p = {w['p']})")


# ---------------------------------------------------------------- the commands

def committed() -> str:
    """The commit this runs from. Refuses if the test, the rules or the locked files have changes that are not committed."""
    watched = [str(HERE / "fair_test.py"), str(HERE / "fusion_rules.py"), str(HERE.parent / "fusion_model"), str(HERE.parent / "src" / "engine"), str(HERE.parent / "packs")]
    git = ["git", "-C", str(HERE)]
    changed = subprocess.run([*git, "status", "--porcelain", "--", *watched], capture_output=True, text=True, check=True).stdout.strip()
    if changed:
        raise Refused("the test script, the rules or the locked files have changes that are not committed:\n" + changed)
    return subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def lock_must_hold() -> int:
    """Checked in its own process: the check loads the text models too, and they must not count in the memory of rule R5."""
    done = subprocess.run([sys.executable, "-X", "utf8", "-m", frozen.__name__], capture_output=True, text=True, encoding="utf-8", cwd=HERE.parents[1])
    if done.returncode:
        raise Refused("something changed since the fusion was locked:\n" + (done.stdout + done.stderr[-500:]).strip())
    return json.loads(frozen.LOCK.read_text(encoding="utf-8"))["version"]


def may_open(fingerprint: str) -> dict:
    """The record of the opening. Refuses a second test, whatever it is."""
    if RESULT.exists():
        raise Refused(f"the test was run already. The result is in {RESULT.name}. It can't be run again")
    if not OPENED.exists():
        return {"fingerprint": fingerprint, "started": []}
    record = json.loads(OPENED.read_text(encoding="utf-8"))
    if record["fingerprint"] != fingerprint:
        raise Refused("another workbook was opened before. A test can't be changed after it was opened")
    return record


def run(path: Path, fingerprint: str) -> None:
    found = frozen.fingerprint(path)
    if found != fingerprint.strip().lower():
        raise Refused("the workbook does not have this fingerprint. It is not the file that was locked")
    record = may_open(found)
    commit, locked = committed(), lock_must_hold()
    messages, facts = prepare(read_workbook(path), {norm(m["text"]) for m in old_messages()})
    if missed := below_limits(facts):
        raise Refused("the test set is below a limit, so it is not opened:\n" + "\n".join(missed))
    record["started"].append({"at": datetime.now().astimezone().isoformat(timespec="seconds"), "commit": commit, "lock_version": locked})
    OPENED.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    rows, measured = read_all([m["text"] for m in messages])
    result, decided = report(messages, rows, measured)
    DECISIONS.write_text(json.dumps(decided) + "\n", encoding="utf-8")
    RESULT.write_text(json.dumps({**record, "set": facts, **result}, indent=2) + "\n", encoding="utf-8")
    show(result)
    print(f"Saved: {RESULT.name} and {OPENED.name}. Commit both now, whatever the result is")


def trial(path: Optional[Path]) -> dict:
    """The same steps on my old messages. It saves nothing and proves nothing: these messages chose the fusion."""
    mine = old_messages()
    if path is None:
        messages = [{"no": m["id"], "group": g, "text": m["text"]} for m in mine if (g := old_group(m))]
        facts = {"groups": dict(sorted(Counter(m["group"] for m in messages).items()))}
    else:
        entries, known = read_workbook(path), {norm(m["text"]) for m in mine}
        new = sum(norm(e["text"]) not in known for e in entries)
        if new:
            raise Refused(f"{new} messages in this workbook are not old ones. A trial may never see new messages")
        messages, facts = prepare(entries, set())
        print("below a limit, which a real run would refuse:", below_limits(facts) or "nothing")
    print("TRIAL on old messages. This is not a result\n ", facts)
    rows, measured = read_all([m["text"] for m in messages])
    result, decided = report(messages, rows, measured)
    show(result)
    return {"set": facts, **result, "decisions": decided}


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="The fair test of the locked fusion")
    ap.add_argument("what", choices=("trial", "check", "run"))
    ap.add_argument("workbook", type=Path, nargs="?")
    ap.add_argument("--fingerprint", help="SHA-256 of the locked workbook, from the person who keeps it")
    ap.add_argument("--save", type=Path, help="trial only: write the counts to this file")
    args = ap.parse_args(argv)
    if args.what != "trial" and not args.workbook:
        ap.error("which workbook?")
    if args.what == "run":
        if not args.fingerprint:
            ap.error("run needs --fingerprint")
        run(args.workbook, args.fingerprint)
    elif args.what == "check":
        _, facts = prepare(read_workbook(args.workbook), {norm(m["text"]) for m in old_messages()})
        print(json.dumps(facts, indent=1))
        print("\n".join(["Not ready to lock:", *missed]) if (missed := below_limits(facts)) else "every limit is met")
    else:
        result = trial(args.workbook)
        if args.save:
            args.save.write_text(json.dumps({k: v for k, v in result.items() if k != "decisions"}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
