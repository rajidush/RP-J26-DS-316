"""The fusion's input record: every signal kept, missing never confused with harmless."""
from types import SimpleNamespace

import numpy as np
import pytest

from component2_hate_speech_detection.src.engine.analyzer import Analyzer, Observation, TextSpan
from component2_hate_speech_detection.src.engine.fusion import Signal
from component2_hate_speech_detection.src.engine.signals import GROOMING_TACTICS, SIGNAL_NAMES, read_signals
from component2_hate_speech_detection.src.engine.text_scorer import ScoreDetail, TextScorer
from component2_hate_speech_detection.src.readers.asr import SAMPLE_RATE, AsrEngine, confidence_from_segments
from component2_hate_speech_detection.src.readers.screen import group_blocks


class FakeHead:
    def __init__(self, name, score, category, labels):
        self.name, self._reading, self.loaded = name, (score, category, labels), True

    def read(self, text):
        return self._reading


TOXIC = {"toxic": 0.8, "threat": 0.7, "insult": 0.1, "obscene": 0.05, "severe_toxic": 0.02, "identity_hate": 0.01}


def _scorer():
    return TextScorer(heads=[FakeHead("onnx-int8:roberta-hate-speech-dynabench-r4-target", 0.95, None, {"hate": 0.95}),
                             FakeHead("onnx-int8:toxic-bert", 0.8, "threat", TOXIC)])


def test_every_head_label_is_kept_not_only_the_winning_heads():
    s = read_signals(_scorer().score("the weather is nice today"))
    assert s["hate_model"] == 0.95
    assert s["toxic_model.threat"] == 0.7 and s["toxic_model.identity_hate"] == 0.01


def test_a_model_that_did_not_run_is_none_not_zero():
    s = read_signals(TextScorer(use_heads=False).score("the weather is nice today"))
    assert s["hate_model"] is None and s["toxic_model.toxic"] is None and s["self_harm_model"] is None
    assert s["meme_model"] is None and s["read_confidence"] is None and s["context.self_harm_gate"] is None
    assert s["keywords"] is not None


def test_record_has_fixed_names_and_numbers_only():
    s = _scorer().score("you should kys")
    record = read_signals(s, "ocr", 0.9, Signal("vision", 0.4, False, "clip"))
    assert tuple(record) == SIGNAL_NAMES
    assert all(v is None or isinstance(v, (int, float)) for v in record.values())
    assert record["source.ocr"] == 1.0 and record["source.typed"] == 0.0 and record["meme_model"] == 0.4


def test_tactic_names_match_the_policy_pack(decision_params):
    detail = ScoreDetail(0.0, "none", grooming_score=0.6, grooming_tactics={t: 0.6 for t in GROOMING_TACTICS})
    assert all(read_signals(detail)[f"grooming_model.{t}"] == 0.6 for t in GROOMING_TACTICS)
    assert set(GROOMING_TACTICS) == set(decision_params["grooming_model"]["hypotheses"])


def _line(y, text, conf):
    return {"box": [0.1, y, 0.5, y + 0.02], "text": text, "conf": conf}


def test_screen_confidence_is_weighted_by_length_and_skips_the_header():
    spans = group_blocks([_line(0.40, "Dilan Today at 4:12 PM", 0.10), _line(0.42, "x" * 30, 0.90),
                          _line(0.44, "y" * 10, 0.50)])
    assert len(spans) == 1 and spans[0].read_confidence == pytest.approx(0.80)


def test_missing_ocr_confidence_is_none():
    assert group_blocks([_line(0.4, "hello there", 0.0)])[0].read_confidence is None


def test_speech_confidence_is_weighted_by_duration():
    seg = lambda a, b, lp: SimpleNamespace(start=a, end=b, avg_logprob=lp)  # noqa: E731
    assert confidence_from_segments([seg(0, 3, -0.2), seg(3, 4, -0.6)]) == pytest.approx(float(np.exp(-0.3)), abs=1e-4)
    assert confidence_from_segments([]) is None
    assert AsrEngine(transcribe_fn=lambda a: "hi").transcribe(np.zeros(SAMPLE_RATE, np.float32)).confidence is None


def test_reading_confidence_changes_no_decision_yet():
    a = Analyzer(scorer=_scorer())
    verdicts = [a.analyze(Observation([TextSpan("nobody likes you", "ocr", read_confidence=c)], source="screen"), 9)
                for c in (None, 0.1, 0.99)]
    assert len({(v.p, v.rung, v.top_category, v.explanation) for v in verdicts}) == 1
    assert a.signals(Observation([TextSpan("nobody likes you", "ocr", read_confidence=0.1)]))[0]["read_confidence"] == 0.1
