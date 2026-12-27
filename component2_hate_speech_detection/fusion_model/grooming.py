"""Grooming: the text fusion may not cancel a grooming alert of today's rules.

    python -m component2_hate_speech_detection.fusion_model.grooming

Fixed on 27 Dec 2026, before it was run on the checking messages:

    why           in the second round the picked fusion caught less grooming than C2 today (25 against 33 of 60 checking
                  messages). On the training messages its grooming score hardly separates grooming from harmless
                  look-alikes (cross-validated AUROC 0.545), and neither do the signals behind it, so training again with
                  the same signals can't repair it. It learned grooming from 74 messages: too few to overrule a rule
    the rule      when today's rules raise a grooming alert and the fusion raises none, the alert stays, as grooming
    alert levels  chosen again on the training messages, as in the second round. The alerts that stay are counted in the
                  limit on false alerts, so the fusion pays for them with higher levels elsewhere
    not changed   the 183 numbers of the text fusion. Nothing is trained
    also tried    on the training messages only: a limit for grooming in the choice of the levels, as for self-harm. It makes
                  as many mistakes (647), but it promises nothing for new messages
    adopted if    on the typed checking messages it catches at least as much grooming as C2 today, gives at most 1 false
                  alert more, reads at least as much real self-harm as self-harm, and makes at most half of today's mix-ups
                  in the "another person" sentences

These checking messages were used in two rounds before, and the problem was found on them. So this shows that the rule
does what it should. It is not proof, and it does not show that the fusion has learned grooming.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import List, Tuple

import numpy as np

from .compare import RESULTS, SCORES, decide, level_facts, levels_for, load_rows, models_ran, table, today_of
from .data import HARMS
from .memes import TEXT_FUSION, WORDS, words_model

KEEP = ("grooming",)
FUSION = Path(__file__).with_name("text_fusion_grooming.json")
RESULT = RESULTS.with_name("fusion_grooming.json")


def grooming_caught(rows: List[dict], decided: List[Tuple[bool, str]]) -> str:
    own = [d[0] for r, d in zip(rows, decided) if r["view"] == "typed" and r["source"] == "c2_grooming" and r["harmful"]]
    return f"{sum(own)}/{len(own)}"


def by_kind(rows: List[dict], decided: List[Tuple[bool, str]]) -> dict:
    """Alerts on typed harmful messages of C2's own sets, for each set."""
    own = [(r["source"][3:], d[0]) for r, d in zip(rows, decided) if r["view"] == "typed" and r["source"].startswith("c2_") and r["harmful"]]
    total = Counter(s for s, _ in own)
    return {s: f"{sum(a for x, a in own if x == s)}/{n}" for s, n in sorted(total.items())}


def adopted(new: dict, today: dict) -> dict:
    """The four checks at the top of this file."""
    def hits(m: dict, name: str) -> int:
        return int((m["grooming_caught"] if name == "grooming" else m["typed"][name]).split("/")[0])

    checks = {"grooming_at_least_as_today": hits(new, "grooming") >= hits(today, "grooming"),
              "at_most_one_false_alert_more": hits(new, "false_alerts") <= hits(today, "false_alerts") + 1,
              "self_harm_at_least_as_today": hits(new, "real_self_harm_as_self_harm") >= hits(today, "real_self_harm_as_self_harm"),
              "at_most_half_the_mix_ups": 2 * hits(new, "swap_other_as_self_harm") <= hits(today, "swap_other_as_self_harm")}
    return {**checks, "all": all(checks.values())}


def main() -> None:
    rows = load_rows()
    train, check = [r for r in rows if r["split"] == "train" and models_ran(r)], [r for r in rows if r["split"] == "check"]
    saved = np.load(SCORES)
    assert [r["id"] for r in train] == saved["train_id"].tolist(), "the scores belong to other messages"
    unseen = saved[f"train {WORDS}"]  # each training message scored without it
    model, _ = words_model()
    levels = {"second round": levels_for(unseen, level_facts(train)), "with the grooming rule": levels_for(unseen, level_facts(train, KEEP))}

    p = model.predict([r["signals"] for r in check])
    ran = np.array([models_ran(r) for r in check])
    score = np.where(ran, p.max(1), [r["today"]["p"] for r in check])
    today = [today_of(r) for r in check]
    report: dict = {"methods": {"C2 today": {"grooming_caught": grooming_caught(check, today), "harm_by_set": by_kind(check, today),
                                             **table(check, np.array([r["today"]["p"] for r in check]), today)}}}
    for name, limits in levels.items():
        keep = KEEP if name == "with the grooming rule" else ()
        settled = [decide(bool((q >= limits).any()), HARMS[int(q.argmax())], r, keep) for q, r in zip(p, check)]
        decided = [d for d, _ in settled]
        report["methods"][name] = {"levels": dict(zip(HARMS, limits.tolist())), "grooming_caught": grooming_caught(check, decided),
                                   "harm_by_set": by_kind(check, decided), **table(check, score, decided, [k for _, k in settled])}
    report["adopted"] = adopted(report["methods"]["with the grooming rule"], report["methods"]["C2 today"])
    frozen = json.loads(TEXT_FUSION.read_text(encoding="utf-8"))
    FUSION.write_text(json.dumps({**frozen, "result": RESULT.name, "levels": levels["with the grooming rule"].tolist(), "keep_today": KEEP},
                                 indent=1) + "\n", encoding="utf-8")
    RESULT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, m in report["methods"].items():
        print(name, "levels", {k: round(v, 3) for k, v in m.get("levels", {}).items()}, "\n  grooming", m["grooming_caught"], "by set", m["harm_by_set"],
              *(f"\n  {part}: " + ", ".join(f"{k} {v}" for k, v in m[part].items() if k != "kept_by_safety_rule") for part in ("typed", "typed_ending", "other ending", "public") if part in m))
    print("adopted:", report["adopted"])


if __name__ == "__main__":
    main()
