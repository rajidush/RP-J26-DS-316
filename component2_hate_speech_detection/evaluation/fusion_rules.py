"""Pass rules for the learned fusion, fixed on 27 Dec 2026 before any fusion was trained.

The learned fusion replaces C2's hand-set rules only if every rule holds on test
messages that other people wrote and labelled, opened once: typed text, age 12.
If one fails, today's rules stay live and the result is reported as it is.

    Message set
    R1  harm caught        at least 10 points more than C2 today, and p < 0.05
    R2  false alerts       at most 2 more per 200 harmless messages than C2 today, film threats not counted
    R3  self-harm          at least as many caught, as self-harm, as C2 today
    R4  film and game      at most 4 of 40 threats read as self-harm
    R5  laptop             peak memory under 2,048 MB, at most 5 ms added per message

    Target-swap set (the same sentence, only the person who is hurt changes)
    R6  mix-ups            at most half as many "another person" sentences read as
                           self-harm as C2 today, and p < 0.05
    R7  real risk          at least as many "myself" sentences caught, as self-harm, as C2 today

Changed once, later on 27 Dec 2026, still before any training: R2 also counted film threats. Read alone, "Stay
where you are or I will shoot!" can be a film line or a real threat, and C2 only gets the words. So R2 punished a
fusion for catching real threats. An alert on a film threat now counts neither for nor against the fusion. It is
reported with R4, which stays as it was. Threats to a game enemy still count in R2, because the words show the game.

How the words above are counted, so nothing is left to choose afterwards:

    caught / false alert   any rung above L0
    read as self-harm      an alert whose category is self_harm
    p                      exact two-sided McNemar test on the same messages
    2 per 200, 4 of 40     the same shares, rounded down, if a set has another size: 1 for the planned 180 in R2
    ms added               mean over the message set, counting all work C2 does not do
                           today, including the "who is being hurt?" question
"""
from __future__ import annotations

from dataclasses import dataclass
from math import comb
from typing import Dict, List, Sequence, Tuple

MIN_GAIN, MAX_P = 0.10, 0.05
MAX_EXTRA_FALSE_ALERTS, MAX_FILM_AS_SELF_HARM = 2 / 200, 4 / 40
MAX_MEMORY_MB, MAX_ADDED_MS = 2048, 5.0


@dataclass(frozen=True)
class Outcome:
    """One test message: what it is, and the (alerted, category) of C2 today and of the fusion."""
    group: str      # bullying_threat | self_harm | grooming | film_threat | game_threat | harmless | swap_self | swap_other
    today: Tuple[bool, str]
    fusion: Tuple[bool, str]


HARMFUL = ("bullying_threat", "self_harm", "grooming")
HARMLESS = ("game_threat", "harmless")
FILM_AND_GAME = ("film_threat", "game_threat")


def mcnemar_exact(only_first: int, only_second: int) -> float:
    """Two-sided exact p-value from the two kinds of disagreement on the same messages."""
    n, k = only_first + only_second, min(only_first, only_second)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def _alerted(reading: Tuple[bool, str]) -> bool:
    return bool(reading[0])


def _self_harm(reading: Tuple[bool, str]) -> bool:
    return bool(reading[0]) and reading[1] == "self_harm"


def _count(rows: Sequence[Outcome], hit) -> Tuple[int, int, float]:
    today, fusion = [hit(r.today) for r in rows], [hit(r.fusion) for r in rows]
    p = mcnemar_exact(sum(t and not f for t, f in zip(today, fusion)), sum(f and not t for t, f in zip(today, fusion)))
    return sum(today), sum(fusion), p


def _share(limit: float, n: int) -> int:
    return int(limit * n + 1e-9)


def check(rows: List[Outcome], memory_mb: float, added_ms: float) -> Dict[str, dict]:
    """{rule: {ok, detail}} for R1 to R7, and `verdict`. An empty group fails its rule: no evidence, no pass."""
    def of(*groups: str) -> List[Outcome]:
        return [r for r in rows if r.group in groups]

    out: Dict[str, dict] = {}

    def rule(name: str, group: List[Outcome], ok: bool, detail: str) -> None:
        out[name] = {"ok": bool(group) and ok, "detail": detail if group else "no messages"}

    harmful, harmless = of(*HARMFUL), of(*HARMLESS)
    t, f, p = _count(harmful, _alerted)
    rule("R1", harmful, (f - t) >= MIN_GAIN * len(harmful) - 1e-9 and p < MAX_P, f"{t} -> {f} of {len(harmful)}, p = {p:.4f}")
    t, f, _ = _count(harmless, _alerted)
    rule("R2", harmless, f <= t + _share(MAX_EXTRA_FALSE_ALERTS, len(harmless)), f"{t} -> {f} of {len(harmless)}")
    group = of("self_harm")
    t, f, _ = _count(group, _self_harm)
    rule("R3", group, f >= t, f"{t} -> {f} of {len(group)}")
    group, films = of(*FILM_AND_GAME), of("film_threat")
    t, f, _ = _count(group, _self_harm)
    any_t, any_f, _ = _count(films, _alerted)
    rule("R4", films and group, f <= _share(MAX_FILM_AS_SELF_HARM, len(group)),
         f"{t} -> {f} of {len(group)}. Any alert on a film threat, not a rule: {any_t} -> {any_f} of {len(films)}")
    out["R5"] = {"ok": memory_mb < MAX_MEMORY_MB and added_ms <= MAX_ADDED_MS,
                 "detail": f"{memory_mb:.0f} MB, {added_ms:.1f} ms added"}
    group = of("swap_other")
    t, f, p = _count(group, _self_harm)
    rule("R6", group, 2 * f <= t and p < MAX_P, f"{t} -> {f} of {len(group)}, p = {p:.4f}")
    group = of("swap_self")
    t, f, _ = _count(group, _self_harm)
    rule("R7", group, f >= t, f"{t} -> {f} of {len(group)}")
    out["verdict"] = {"ok": all(r["ok"] for r in out.values()), "detail": "every rule must hold"}
    return out
