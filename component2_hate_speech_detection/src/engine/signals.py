"""One flat record of every signal C2 has about a text: the input of the learned fusion.

Nothing here changes a decision. `None` always means "not measured" (a model
that did not run, a reader that gave no confidence), never "zero risk", so the
fusion can tell a missing signal from a harmless one.

The record holds numbers only: no message text, so it is safe to keep.
"""
from __future__ import annotations

from typing import Dict, Optional

from .fusion import Signal
from .target import QUESTIONS, TARGET_WORDS
from .text_scorer import ScoreDetail

TOXIC_LABELS = ("toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate")
GROOMING_TACTICS = ("secrecy", "isolation", "flattery", "risk", "sexual", "inducement", "meeting")
KEYWORD_CATEGORIES = ("bullying", "hate_identity", "threat", "self_harm", "sexual_harassment", "grooming")
SOURCES = ("typed", "ocr", "asr")

SIGNAL_NAMES = (
    ("hate_model",)
    + tuple(f"toxic_model.{label}" for label in TOXIC_LABELS)
    + ("self_harm_model",)
    + tuple(f"grooming_model.{tactic}" for tactic in GROOMING_TACTICS)
    + tuple(f"target_model.{who}" for who in QUESTIONS)
    + tuple(f"target_words.{who}" for who in TARGET_WORDS)
    + ("keywords",) + tuple(f"keywords.{c}" for c in KEYWORD_CATEGORIES)
    + ("meme_model", "read_confidence")
    + tuple(f"source.{s}" for s in SOURCES)
    + ("context.gaming", "context.reporting", "context.self_harm_gate", "context.grooming_gate",
       "context.no_real_words")
)


def _head(values: Dict[str, object], model: str):
    """The entry of the head whose name contains `model`, whichever backend loaded it."""
    return next((v for name, v in values.items() if model in name), None)


def read_signals(detail: ScoreDetail, source: str = "typed", read_confidence: Optional[float] = None,
                 vision: Optional[Signal] = None, target_model: Optional[Dict[str, float]] = None,
                 target_words: Optional[Dict[str, float]] = None) -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = dict.fromkeys(SIGNAL_NAMES)
    out["hate_model"] = _head(detail.head_scores, "roberta-hate-speech")
    toxic = _head(detail.head_labels, "toxic-bert")
    if toxic is not None:
        for label in TOXIC_LABELS:
            out[f"toxic_model.{label}"] = toxic.get(label)
    out["self_harm_model"] = detail.self_harm_score
    for tactic in GROOMING_TACTICS:
        out[f"grooming_model.{tactic}"] = detail.grooming_tactics.get(tactic)
    for who in QUESTIONS:
        out[f"target_model.{who}"] = (target_model or {}).get(who)
    for who in TARGET_WORDS:
        out[f"target_words.{who}"] = (target_words or {}).get(who)
    out["keywords"] = detail.lexicon_score
    for category in KEYWORD_CATEGORIES:
        hit = bool(detail.hits) and detail.lexicon_category == category
        out[f"keywords.{category}"] = detail.lexicon_score if hit else 0.0
    out["meme_model"] = vision.score if vision is not None else None
    out["read_confidence"] = read_confidence
    for name in SOURCES:
        out[f"source.{name}"] = float(source == name)
    out["context.gaming"] = float(detail.gaming)
    out["context.reporting"] = float(bool(detail.framing_reason))
    # The gates are asked only when their model ran.
    out["context.self_harm_gate"] = None if detail.self_harm_score is None else float(bool(detail.self_harm_gate))
    out["context.grooming_gate"] = None if detail.grooming_score is None else float(bool(detail.grooming_gate))
    out["context.no_real_words"] = float(detail.no_real_words)
    return out
