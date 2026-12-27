"""The learned fusion inside the app, next to today's rules. It is only shown: the rules still decide every alert.

    rules     a person wrote how the scores are joined (text_scorer.py, fusion.py, decide.py)
    learned   a small model learned it from examples: logistic regression over the same scores and who would be hurt

The numbers and the decision code are the locked ones of the fair test (fusion_model/frozen.py). They are used, not
copied, so the app and the test cannot drift apart. No model runs again: every score is already in the cache.

    several lines   each line is judged alone, as in training, and one alert is enough. The rules also read all lines
                    together, so on a full screen the two can differ for that reason alone
    a picture       the meme score joins in a second step (fusion_model/memes.py). It can add an alert, never cancel one
    age             the alert levels were chosen for age 12. The rules use the age that is set in the app
    version 2       the same answer, and one more score for threats to a person (fusion_model/threat.py). It is a candidate that
                    is not locked, was tried on typed text only, and did not pass all of its rules
    reasons         what each source adds to the score, compared with an ordinary message (fusion_model/ordinary.py)

An answer holds numbers and a hash, never the message.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from ...fusion_model.compare import decide, models_ran, today_of
from ...fusion_model.data import HARMS
from ...fusion_model.memes import MEME_RESULTS, log_odds, words_model
from ...fusion_model.methods import matrix
from ...fusion_model.ordinary import ORDINARY
from ...fusion_model.threat import FUSION_2, add_threat, inputs, threat_score
from .analyzer import Analyzer, Observation, fingerprint
from .lexicon import Lexicon
from .target import TARGET_WORDS
from .threat_words import read_threat_words
from .verdict import Verdict

SOURCES = {"hate_model": "hate model", "toxic_model": "toxicity model", "self_harm_model": "self-harm model",
           "grooming_model": "grooming model", "keywords": "keywords", "context": "context",
           "target_words": "who would be hurt"}
OUTCOMES = ("same", "other_kind", "only_rules", "only_fusion")  # how an alert of either side compares with the other


@dataclass(frozen=True)
class SecondAnswer:
    """What version 2 says. It takes over every alert of version 1 and can only add one."""
    alert: bool
    kind: str
    by: str                   # version_1 | threat_score
    score: Optional[float]    # the highest threat score of all lines; None when the language models read none of them
    level: float
    clues: Tuple[str, ...]    # the word clues found in that line (threat_words.py)


@dataclass(frozen=True)
class Answer:
    alert: bool
    kind: str                               # the strongest kind of harm, also when there is no alert
    by: str                                 # learned | picture | safety_rule | rules_only | nothing_to_read
    scores: Dict[str, float]                # of the line that decided; empty when the language models did not read it
    levels: Dict[str, float]                # a kind of harm raises an alert when its score reaches its level
    who: Tuple[str, ...]                    # who would be hurt, from the words: self, other, victim
    explains: str                           # the kind the reasons are about: the one of the rules, if they alert for another
    reasons: Tuple[Tuple[str, float], ...]  # what each source adds to the log-odds of that kind, the strongest first
    picture: Optional[Dict[str, float]]     # the second step, when there is a picture
    compared: str                           # one of OUTCOMES, or "both_quiet"
    fingerprint: str                        # of the lines with an alert of either version, as in Verdict
    second: SecondAnswer

    def to_dict(self) -> dict:
        view = asdict(self)
        view.pop("fingerprint")
        return view


class LearnedFusion:
    def __init__(self) -> None:
        self.model, self.levels = words_model()
        saved = json.loads(MEME_RESULTS.read_text(encoding="utf-8"))
        self.picture_weights, self.picture_level = saved["weights"], saved["levels"]["words + meme model"]
        self.ordinary = np.array(json.loads(ORDINARY.read_text(encoding="utf-8"))["average"])
        self.version_2, self.lexicon = json.loads(FUSION_2.read_text(encoding="utf-8")), Lexicon()
        self.lookups = 0  # reads of the analyzer's cache made here, so that the app's own hit rate stays honest

    def answer(self, analyzer: Analyzer, obs: Observation, verdict: Verdict, age: int) -> Optional[Answer]:
        """What the fusion says about something the rules have just judged. None when there was nothing to judge."""
        spans = [s for s in obs.spans if (s.text or "").strip()]
        if not spans and obs.vision is None:
            return None
        rows = self._rows(analyzer, obs, spans, verdict, age)
        p = self.model.predict([r["signals"] for r in rows]) if rows else np.zeros((0, len(HARMS)))

        lines: List[Tuple[bool, float, str, str]] = []  # alert, how close to a level, kind, decided by
        for row, q in zip(rows, p):
            ran = models_ran(row)
            (alert, kind), kept = decide(bool((q >= self.levels).any()), HARMS[int(q.argmax())], row)
            by = "safety_rule" if kept else "learned" if ran else "rules_only"
            lines.append((bool(alert), float((q / self.levels).max()) if ran else 0.0, kind, by))
        top = max(range(len(lines)), key=lambda i: lines[i][:2], default=None)
        alert, _, kind, by = lines[top] if top is not None else (False, 0.0, HARMS[0], "nothing_to_read")

        picture = None
        if obs.vision is not None:
            picture = self._picture(p, obs.vision.score)
            if not alert and picture["with_words"] >= picture["level"]:
                alert, kind, by = True, HARMS[0], "picture"

        judged = by in ("learned", "safety_rule", "picture") and top is not None and models_ran(rows[top])
        rules = _rules_kind(verdict)
        explains = rules if rules in HARMS else kind
        second, threats = self._second(rows, [s.text for s in spans], (alert, kind))
        flagged = [s.text for s, line in zip(spans, lines) if line[0]] or threats or [f"picture {picture}"]
        return Answer(
            alert=alert, kind=kind, by=by,
            scores={k: round(float(v), 4) for k, v in zip(HARMS, p[top])} if judged else {},
            levels={k: float(v) for k, v in zip(HARMS, self.levels)},
            who=tuple(w for w in TARGET_WORDS if rows[top]["signals"][f"target_words.{w}"]) if top is not None else (),
            explains=explains, reasons=self.reasons(rows[top]["signals"], explains) if judged and by != "picture" else (),
            picture=picture, compared=_against(alert, kind, verdict),
            fingerprint=fingerprint(second.kind, flagged) if second.alert else "", second=second,
        )

    def _second(self, rows: List[dict], texts: List[str], first: Tuple[bool, str]) -> Tuple[SecondAnswer, List[str]]:
        """Version 2, and the lines whose threat score reaches the level."""
        level = self.version_2["level"]
        read = [i for i, r in enumerate(rows) if models_ran(r)]
        if not read:
            return SecondAnswer(*first, "version_1", None, level, ()), []
        words = [read_threat_words(self.lexicon.normalize(texts[i])) for i in read]
        scores = threat_score(inputs([rows[i]["signals"] for i in read], words), self.version_2)
        top = int(scores.argmax())
        said = add_threat(first, True, float(scores[top]), level)
        return (SecondAnswer(*said, "version_1" if said == first else "threat_score", round(float(scores[top]), 4), level,
                             tuple(name for name, found in words[top].items() if found)),
                [texts[i] for i, s in zip(read, scores) if s >= level])

    def _rows(self, analyzer: Analyzer, obs: Observation, spans: list, verdict: Verdict, age: int) -> List[dict]:
        """For each line, the scores and what today's rules say about that line alone, as in the training records."""
        if not spans:
            return []
        alone = len(spans) == 1 and obs.vision is None
        today = [verdict] if alone else [analyzer.analyze(Observation([s], source=obs.source), age) for s in spans]
        signals = analyzer.signals(Observation(spans, source=obs.source))
        self.lookups += len(spans) * (1 if alone else 2)
        return [{"today": {"alert": v.alerts, "category": v.top_category, "p": v.p}, "signals": s}
                for v, s in zip(today, signals)]

    def _picture(self, p: np.ndarray, meme_model: float) -> Dict[str, float]:
        """The strongest "bullying or threat" score of the words joined with the meme score; 0 if there are no words."""
        words = float(log_odds(p[:, 0].max())) if len(p) else 0.0
        w = self.picture_weights
        joined = 1.0 / (1.0 + np.exp(-(w["words"] * words + w["picture"] * float(log_odds(meme_model)) + w["constant"])))
        return {"meme_model": round(float(meme_model), 4), "with_words": round(float(joined), 4),
                "level": self.picture_level}

    def reasons(self, signals: Dict[str, Optional[float]], kind: str) -> Tuple[Tuple[str, float], ...]:
        """How much each source moves the log-odds of `kind`. From an ordinary message they add up to the score exactly."""
        x = np.hstack(matrix([signals], self.model.names))[0] - self.ordinary
        part: Dict[str, float] = {}
        for name, value in zip(self.model.names * 2, self.model.weights[HARMS.index(kind)] * x):
            source = SOURCES[name.split(".")[0]]
            part[source] = part.get(source, 0.0) + float(value)
        return tuple(sorted(((k, round(v, 3)) for k, v in part.items()), key=lambda r: -abs(r[1])))


def _rules_kind(verdict: Verdict) -> str:
    """The kind of harm today's rules alert for, in the words of the fusion. "" when they do not alert."""
    return today_of({"today": {"alert": True, "category": verdict.top_category}})[1] if verdict.alerts else ""


def _against(alert: bool, kind: str, verdict: Verdict) -> str:
    if not alert and not verdict.alerts:
        return "both_quiet"
    if alert != verdict.alerts:
        return "only_fusion" if alert else "only_rules"
    return "same" if _rules_kind(verdict) == kind else "other_kind"
