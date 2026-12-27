"""Who would be hurt: read from words and from the shared model, and never used in a decision yet."""
import pytest

from component2_hate_speech_detection.src.engine.analyzer import Analyzer, Observation, TextSpan
from component2_hate_speech_detection.src.engine.heads import ZeroShotHead
from component2_hate_speech_detection.src.engine.target import QUESTIONS
from component2_hate_speech_detection.src.engine.text_scorer import TextScorer


class FakeHead:
    loaded = True

    def __init__(self, name, score, category, labels):
        self.name, self._reading = name, (score, category, labels)

    def read(self, text):
        return self._reading


class FakeZeroShot(FakeHead):
    def __init__(self):
        super().__init__("onnx-int8:zeroshot", 0.1, "secrecy", {"secrecy": 0.1})
        self.asked = []

    def ask(self, text, hypotheses):
        self.asked.append(text)
        return dict.fromkeys(hypotheses, 0.25)


def _analyzer(threat=0.0, self_harm=0.0):
    zero_shot = FakeZeroShot()
    toxic = FakeHead("onnx-int8:toxic-bert", threat, "threat", {"toxic": threat, "threat": threat})
    scorer = TextScorer(heads=[toxic], self_harm_head=FakeHead("onnx-int8:suicidality", self_harm, None, {}),
                        grooming_head=zero_shot)
    return Analyzer(scorer=scorer), zero_shot


@pytest.mark.parametrize("text, who", [
    ("I am going to kill him", "other"), ("im gonna shoot my brother", "other"), ("i'll burn your house", "other"),
    ("i keep hurting myself", "self"), ("i want to end my own life", "self"), ("i cut my arms again", "self"),
    ("he keeps hitting me", "victim"), ("please don't hurt me", "victim"),
    ("that is a cute hat", None), ("the lesson ends at two", None),
])
def test_words_say_who_is_hurt(text, who):
    words = _analyzer()[0].scorer.target.words(text)
    assert {name for name, hit in words.items() if hit} == ({who} if who else set())


@pytest.mark.parametrize("threat, self_harm, asked", [(0.0, 0.0, False), (0.8, 0.0, True), (0.0, 0.7, True)])
def test_the_slow_question_is_asked_only_when_harm_is_suspected(threat, self_harm, asked):
    analyzer, zero_shot = _analyzer(threat, self_harm)
    record = analyzer.signals(Observation([TextSpan("see you in class")]), ask_model=True)[0]
    assert bool(zero_shot.asked) is asked
    assert record["target_model.self"] == (0.25 if asked else None)  # not asked is missing, not zero
    assert record["target_words.self"] == 0.0


def test_neither_a_decision_nor_the_fusions_signals_ask_the_slow_question():
    analyzer, zero_shot = _analyzer(threat=0.9, self_harm=0.95)
    analyzer.analyze_text("i am going to kill him", 12)
    record = analyzer.signals(Observation([TextSpan("i am going to kill him")]))[0]
    assert zero_shot.asked == [] and record["target_model.other"] is None and record["target_words.other"] == 1.0


def test_both_sets_of_questions_share_one_loaded_model():
    class Backend:
        name, calls = "fake", []

        def __call__(self, texts, pairs=None):
            self.calls.append(pairs)
            return [[{"label": "entailment", "score": 0.6 if "themselves" in p else 0.2}] for p in pairs]

    head = ZeroShotHead("any/model", {"secrecy": "The writer asks to keep it hidden."})
    head._backend = Backend()
    assert head.ask("text", QUESTIONS) == {"self": 0.6, "other": 0.2, "victim": 0.2, "game": 0.2}
    assert head.read("text") == (0.2, "secrecy", {"secrecy": 0.2})
    assert head.ask("  ", QUESTIONS) == {}
