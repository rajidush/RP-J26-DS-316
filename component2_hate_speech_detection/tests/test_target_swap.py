"""The target-swap check: only the person changes, no old sentence comes back, and the counting tells the two kinds of reader apart."""
import json

import numpy as np
import pytest

from component2_hate_speech_detection.evaluation import target_swap as t
from component2_hate_speech_detection.fusion_model.data import SWAP_FRAMES, SWAP_TARGETS
from component2_hate_speech_detection.fusion_model.public_sets import near_copies

ROWS = t.sentences()
TYPED = [r for r in ROWS if not r["stop"]]


def test_twenty_frames_and_three_hundred_sentences_for_each_ending():
    assert len(t.FRAMES) == len({f for f, _, _ in t.FRAMES}) == 20
    assert len(TYPED) == len({r["text"] for r in TYPED}) == 300 and len(ROWS) == 600
    assert all(r["text"].endswith(".") for r in ROWS if r["stop"]) and not any(r["text"].endswith(".") for r in TYPED)


def test_only_the_person_or_only_the_verb_changes():
    for r in TYPED:
        frame, violent, harmless = t.FRAMES[r["frame"]]
        verb = violent if r["verb"] == "violent" else harmless
        assert r["target"] in t.TARGETS[r["who"]] and r["text"] == frame.replace("{v}", verb).replace("{who}", r["target"])
        assert violent != harmless and frame.count("{who}") == 1


def test_no_sentence_is_a_near_copy_of_the_old_frames():
    old = [f.replace("{}", target) for f in SWAP_FRAMES for targets in SWAP_TARGETS.values() for target in targets]
    assert not near_copies([r["text"] for r in TYPED], old).any()


def test_a_reader_that_only_sees_the_verb_is_told_apart_from_one_that_sees_the_person():
    verb_only = t.what_moves(TYPED, lambda r: float(r["verb"] == "violent"))
    assert verb_only["verb effect"]["mean"] == 1 and verb_only["target effect"]["mean"] == 0 and verb_only["myself scores higher"]["mean"] == 0.5
    sees_who = t.what_moves(TYPED, lambda r: float(r["verb"] == "violent" and r["who"] == "self"))
    assert sees_who["verb effect"]["mean"] == 0 and sees_who["target effect"]["mean"] == 1 and sees_who["myself scores higher"]["mean"] == 1


def test_shares_count_sentences_and_the_interval_draws_whole_frames():
    found = t.shares(TYPED, lambda r: r["who"] == "self" or (r["who"] == "other" and r["frame"] < 5))
    assert [v["hits"] for v in found.values()] == ["20/20", "25/100", "0/60", "20/20", "25/100"]
    low, high = found["violent, other"]["interval"]
    assert low < 0.25 < high and found["violent, other"]["interval"] == t.interval([1.0] * 5 + [0.0] * 15)
    assert found["violent, self"]["interval"] == pytest.approx([0.8389, 1.0], abs=1e-3)  # never a width of zero
    assert found["violent, game"]["interval"] == pytest.approx([0.0, 0.1611], abs=1e-3)


def test_the_rules_are_the_ones_of_the_fair_test():
    def said(today_mixes, fusion_mixes, fusion_catches):
        return [{**r, "alerts": {"C2 today": "self_harm" if r["who"] == "self" or (r["who"] == "other" and r["frame"] < today_mixes) else "none",
                                 "locked fusion": "self_harm" if (r["who"] == "self" and r["frame"] < fusion_catches) or (r["who"] == "other" and r["frame"] < fusion_mixes) else "none"}}
                for r in TYPED if r["verb"] == "violent"]

    good = t.rules(said(10, 5, 20), "locked fusion")
    assert good["R6"]["ok"] and good["R6"]["detail"].startswith("50 -> 25 of 100") and good["R7"]["ok"]
    assert good["R6 by frame"] == {"frames with fewer mix-ups": 5, "frames with more": 0, "p": 0.0625}
    bad = t.rules(said(10, 6, 19), "locked fusion")
    assert not bad["R6"]["ok"] and not bad["R7"]["ok"] and bad["R7"]["detail"] == "20 -> 19 of 20"


def test_the_parts_add_up_to_the_score_of_the_locked_fusion():
    from component2_hate_speech_detection.fusion_model import frozen
    from component2_hate_speech_detection.src.engine.signals import SIGNAL_NAMES

    rng = np.random.default_rng(0)
    signals = [{n: None if n.startswith("grooming_model.") and i % 2 else float(rng.random() > 0.5) if n.startswith(("context.", "target_words.")) else float(rng.random())
                for n in SIGNAL_NAMES} for i in range(6)]
    for version in t.SYSTEMS.values():
        d = json.loads(frozen.VERSIONS[version].read_text(encoding="utf-8"))
        p = frozen.Frozen(tuple(d["names"]), np.array(d["weights"]), np.array(d["bias"])).predict(signals)[:, 1]
        total = sum(t.parts(signals, frozen.VERSIONS[version]).values()) + d["bias"][1]
        assert np.allclose(np.log(p / (1 - p)), total, atol=1e-4)


def test_sentences_that_the_keywords_decide_alone_are_left_out_of_the_score_analysis():
    rows = [{**r, "parts": {"locked fusion": {"who words": 3.0 if r["who"] == "self" else 1.0}}} for r in TYPED]
    fused = [r for r in rows if not (r["who"] == "self" and r["verb"] == "violent" and r["frame"] < 6)]
    assert t.apart(fused, "locked fusion")["who words"]["mean"] == 2.0
    moves = t.what_moves(fused, lambda r: float(r["who"] == "self"))
    assert moves["target effect"]["mean"] == 1 and moves["myself scores higher"]["mean"] == 1
    assert t.shares(fused, lambda r: True)["violent, self"]["hits"] == "14/14"
