"""Version 2 of the fusion: a new threat score that can add an alert to version 1 and never take one away."""
import numpy as np
import pytest

from component2_hate_speech_detection.fusion_model import threat
from component2_hate_speech_detection.fusion_model.frozen import FILES
from component2_hate_speech_detection.src.engine.lexicon import Lexicon
from component2_hate_speech_detection.src.engine.signals import SIGNAL_NAMES
from component2_hate_speech_detection.src.engine.threat_words import THREAT_WORDS, read_threat_words


def clues(text):
    return {name for name, value in read_threat_words(Lexicon().normalize(text)).items() if value}


@pytest.mark.parametrize("text, expected", [
    ("I am going to kill him", {"person", "writer"}),
    ("I am going to kill my brother", {"person", "writer"}),
    ("I am going to kill the zombie", {"thing", "writer", "play"}),
    ("I am going to kill myself", {"writer"}),
    ("i would never hurt you", {"person", "writer", "refused"}),
    ("he said he will kill him", {"person", "told"}),
    ("watch your back tomorrow", {"warning"}),
    ("haha i killed you three times", {"person"}),
    ("ill hit you back in five minutes", {"writer"}),
    ("im not joking i will kill you", {"person", "writer"}),
    ("see you at practice", set()),
])
def test_the_word_clues(text, expected):
    assert clues(text) == expected


def test_every_message_gives_24_numbers():
    signals = [dict.fromkeys(SIGNAL_NAMES, 0.0), dict.fromkeys(SIGNAL_NAMES)]
    x = threat.inputs(signals, [dict.fromkeys(THREAT_WORDS, 1.0)] * 2)
    assert x.shape == (2, len(threat.SIGNALS) + len(THREAT_WORDS) + len(threat.PAIRS)) == (2, 24) and np.isfinite(x).all()


def test_the_new_score_can_only_add_an_alert():
    assert threat.add_threat((False, "bullying_threat"), True, 0.9, 0.8) == (True, "bullying_threat")
    assert threat.add_threat((False, "self_harm"), True, 0.7, 0.8) == (False, "self_harm")
    assert threat.add_threat((True, "self_harm"), True, 0.9, 0.8) == (True, "self_harm")
    assert threat.add_threat((False, "bullying_threat"), False, 0.9, 0.8) == (False, "bullying_threat")  # the keywords decided alone


def made(**changes):
    def group(n, today, first, second):
        return {s: [i < k for i in range(n)] for s, k in (("C2 today", today), ("version 1", first), ("version 2", second))}

    alerts = {"other": group(100, 52, 22, 90), "direct_threat": group(300, 200, 180, 240), "game": group(60, 4, 0, 6),
              "harmless": group(900, 10, 10, 19), "old harmless": group(135, 3, 4, 4), "self": group(20, 17, 20, 20)}
    as_self = {"other": group(100, 39, 0, 0), "self": group(20, 17, 20, 20)}
    alerts.update({k: group(*v) for k, v in changes.items()})
    return threat.rules(alerts, as_self)


def test_the_rules_pass_at_their_limits_and_fail_one_above():
    assert all(r["pass"] for r in made().values())
    assert not made(game=(60, 4, 0, 7))["V3 game enemy"]["pass"]
    assert not made(harmless=(900, 10, 10, 20))["V4 harmless"]["pass"]
    assert not made(**{"old harmless": (135, 3, 4, 5)})["V5 old harmless"]["pass"]
    assert not made(other=(100, 52, 22, 55))["V1 another person"]["pass"]


def test_version_2_is_not_part_of_the_lock():
    assert not any("threat" in name or "fusion_2.json" in name for name in FILES)
