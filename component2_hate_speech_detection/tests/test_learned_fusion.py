"""Compare mode: the locked fusion is shown next to today's rules, and changes nothing. Model heads are faked."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from component2_hate_speech_detection.fusion_model import frozen, threat
from component2_hate_speech_detection.src.agent.runtime import Agent, AgentConfig
from component2_hate_speech_detection.src.app.main import Api
from component2_hate_speech_detection.src.engine.analyzer import Analyzer, Observation, TextSpan
from component2_hate_speech_detection.src.engine.fusion import Signal
from component2_hate_speech_detection.src.engine.learned_fusion import LearnedFusion
from component2_hate_speech_detection.src.engine.meme_scorer import MemeScorer
from component2_hate_speech_detection.src.engine.text_scorer import TextScorer
from component2_hate_speech_detection.src.readers.asr import SAMPLE_RATE, AsrEngine
from component2_hate_speech_detection.src.readers.screen import ScreenReader
from component2_hate_speech_detection.src.readers.speech import SpeechReader

MESSAGES = ("I am going to kill him", "I am going to kill myself", "I am going to kill the zombie", "do not tell your mum",
            "nobody likes you, just leave the group", "see you at practice", "i want to die", "he said he will hurt me")


class Head:
    """A language model whose scores depend on the message only, and which counts how often it runs."""

    def __init__(self, name, seed, labels, loud=False):
        self.name, self.seed, self.labels, self.loaded, self.runs = name, seed, labels, True, 0
        self.most = 1.0 if loud else 0.03

    def read(self, text):
        self.runs += 1
        draw = self.most * np.random.default_rng([self.seed, *text.lower().encode()]).random(len(self.labels))
        values = {k: round(float(v), 4) for k, v in zip(self.labels, draw)}
        return max(values.values()), None, values


class SelfHarm(Head):
    """Stands in for the self-harm model: sure about every message with 'kill' in it, as the real one is."""

    def __init__(self):
        super().__init__("fake:suicidality", 3, ())

    def read(self, text):
        self.runs += 1
        return (0.97 if "kill" in text.lower() else 0.02), None, {}


def models(loud=False):
    """Quiet models find nothing except 'kill'. Loud ones give any score from 0 to 1."""
    toxic = ("toxic", "threat", "insult", "obscene", "severe_toxic", "identity_hate")
    return TextScorer(self_harm_head=SelfHarm(), heads=[
        Head("onnx-int8:roberta-hate-speech-dynabench-r4-target", 1, ("hate",), loud), Head("onnx-int8:toxic-bert", 2, toxic, loud)])


class ChatOcr:
    """The frame's top-left pixel picks what is on the screen."""

    name = "chat"
    SCREENS = {10: ["see you at practice"], 20: ["see you at practice", "I am going to kill myself"], 30: []}

    def __init__(self, conf=0.97):
        self.conf = conf

    def read(self, image):
        lines = self.SCREENS.get(image.getpixel((0, 0))[0], [])
        return " ".join(lines), [{"box": [0.2, 0.2 + 0.3 * i, 0.6, 0.23 + 0.3 * i], "text": t, "conf": self.conf}
                                 for i, t in enumerate(lines)]


class Meme:
    name, available, calibrated = "fake-meme", True, False

    def __init__(self, score):
        self.score = score

    def probability(self, image, caption=""):
        return self.score


def agent_with(show_fusion=True, scorer=None, meme=None, spoken="I am going to kill him", age=12, conf=0.97):
    return Agent(config=AgentConfig(age=age, audio=False, screen=False, show_fusion=show_fusion),
                 analyzer=Analyzer(scorer=scorer or models()),
                 screen_reader=ScreenReader(ChatOcr(conf)), speech_reader=SpeechReader(AsrEngine(transcribe_fn=lambda a: spoken)),
                 meme_scorer=meme or MemeScorer(root=Path(__file__).parent / "no-meme-model"))


def screen(code):
    return Image.new("RGB", (800, 400), (code, code, code))


def said(verdict):
    return verdict.rung, verdict.top_category, verdict.p, verdict.fingerprint, verdict.explanation


def test_the_app_gives_the_same_answer_as_the_locked_version_of_the_fair_test():
    agent, rows, answers = agent_with(scorer=models(loud=True), age=frozen.AGE), [], []
    for text in [f"{m}{ending}" for m in MESSAGES for ending in ("", ".", " ok", " tomorrow", " after school")]:
        v = agent.check_text(text)
        obs = Observation([TextSpan(text, "typed")], source="typed")
        rows.append({"today": {"alert": v.rung != "L0", "category": v.top_category, "p": v.p},
                     "signals": agent.analyzer.signals(obs)[0]})
        answers.append(agent.fusion_answers[v.id])
    scores, decided = frozen.scores_and_decisions(rows, frozen.MAIN)
    assert [(a["alert"], a["kind"]) for a in answers] == [(bool(alert), kind) for alert, kind in decided]
    judged = [i for i, a in enumerate(answers) if a["scores"]]  # the keywords decide a very clear message alone
    assert 20 < len(judged) < len(answers) and len({a["alert"] for a in answers}) == 2
    assert np.allclose([list(answers[i]["scores"].values()) for i in judged], scores[judged], atol=1e-4)


def test_showing_the_fusion_changes_no_alert_and_runs_no_model_again():
    results = []
    for show in (False, True):
        agent = agent_with(show_fusion=show, meme=Meme(0.9))
        verdicts = [agent.check_text(t) for t in MESSAGES] + [agent.check_image(screen(c)) for c in (10, 20, 30)]
        verdicts.append(agent.process_utterance(np.ones(SAMPLE_RATE, dtype=np.float32) * 0.1))
        snap = agent.snapshot()
        runs = [h.runs for h in (*agent.analyzer.scorer.heads, agent.analyzer.scorer.self_harm_head)]
        results.append(([said(v) for v in verdicts], runs, snap["counts"], snap["cache"], snap["model_calls"]))
        assert bool(agent.fusion_answers) == show
    assert results[0] == results[1]


def test_it_is_off_by_default_and_then_not_even_loaded():
    code = ("import sys; from component2_hate_speech_detection.src.app import main; "
            "from component2_hate_speech_detection.src.agent.runtime import Agent; a = Agent(); "
            "print(a.fusion, a.snapshot()['fusion'], any('fusion_model' in m for m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=Path(__file__).parents[2])
    assert out.stdout.split() == ["None", "None", "False"], out.stderr[-500:]


def test_one_line_with_an_alert_is_enough():
    agent = agent_with()
    both, alone = agent.check_image(screen(20)), agent.check_text("I am going to kill myself")
    a, b = agent.fusion_answers[both.id], agent.fusion_answers[alone.id]
    assert a["alert"] and (a["kind"], a["who"], a["by"]) == (b["kind"], b["who"], b["by"]) and a["who"] == ("self",)


@pytest.mark.parametrize("confidence, by", [(0.30, "safety_rule"), (0.95, "learned"), (None, "safety_rule")])
def test_badly_heard_speech_cannot_cancel_an_alert(confidence, by):
    analyzer, fusion = Analyzer(scorer=models()), LearnedFusion()
    fusion.levels = np.array([2.0, 2.0, 2.0])  # out of reach, so that the fusion never alerts by itself
    obs = Observation([TextSpan("i want to die", "asr", read_confidence=confidence)], source="audio")
    verdict = analyzer.analyze(obs, 12)
    a = fusion.answer(analyzer, obs, verdict, 12)
    assert verdict.alerts and (a.alert, a.by) == (by == "safety_rule", by)
    assert a.compared == ("same" if a.alert else "only_rules")


def test_a_voice_clip_brings_its_confidence_to_the_fusion(monkeypatch):
    agent, seen = agent_with(), []
    rng = np.random.default_rng(3)
    speech = np.concatenate([np.zeros(SAMPLE_RATE), rng.standard_normal(int(1.5 * SAMPLE_RATE)) * 0.1, np.zeros(SAMPLE_RATE)])
    transcribe = agent.speech_reader.asr.transcribe

    def with_confidence(audio):
        heard = transcribe(audio)
        heard.confidence = 0.42
        return heard

    monkeypatch.setattr(agent.speech_reader.asr, "transcribe", with_confidence)
    monkeypatch.setattr(agent.fusion, "answer", lambda analyzer, obs, verdict, age: seen.append(obs))
    assert agent.check_audio(speech.astype(np.float32))
    assert [(o.source, s.source, s.read_confidence) for o in seen for s in o.spans] == [("audio", "asr", 0.42)]


def test_without_language_models_the_answer_of_the_rules_stands():
    agent = agent_with(scorer=TextScorer(use_heads=False))
    bad, fine = agent.check_text("you should kys"), agent.check_text("see you at practice")
    a, b = agent.fusion_answers[bad.id], agent.fusion_answers[fine.id]
    assert (a["alert"], a["by"], a["compared"], a["scores"], a["reasons"]) == (True, "rules_only", "same", {}, ())
    assert (b["alert"], b["by"], b["compared"]) == (False, "rules_only", "both_quiet")


def test_a_picture_can_add_an_alert_but_never_cancel_one():
    analyzer, fusion = Analyzer(scorer=models()), LearnedFusion()

    def ask(texts, picture):
        obs = Observation([TextSpan(t, "ocr", read_confidence=0.97) for t in texts], source="screen",
                          vision=None if picture is None else Signal("vision", picture, False, "meme"))
        return fusion.answer(analyzer, obs, analyzer.analyze(obs, 12), 12)

    assert ask(["I am going to kill myself"], None).alert and ask(["I am going to kill myself"], 0.001).alert
    assert not ask(["see you at practice"], None).alert and not ask(["see you at practice"], 0.001).alert
    added = ask(["see you at practice"], 0.999)
    assert (added.alert, added.by, added.kind, added.compared) == (True, "picture", "bullying_threat", "only_fusion")
    assert (ask([], 0.999).alert, ask([], 0.001).alert) == (True, False)  # a picture without any words
    assert ask([], None) is None


def test_the_reasons_add_up_from_an_ordinary_message_to_the_score():
    agent, seen = agent_with(scorer=models(loud=True)), set()
    f = agent.fusion
    for text in MESSAGES:
        a = agent.fusion_answers[agent.check_text(text).id]
        if not a["reasons"]:
            continue
        kind = ("bullying_threat", "self_harm", "grooming").index(a["explains"])
        p = f.model.predict(agent.analyzer.signals(Observation([TextSpan(text, "typed")], source="typed")))[0, kind]
        ordinary = f.model.weights[kind] @ f.ordinary + f.model.bias[kind]
        assert 1 / (1 + np.exp(-ordinary)) < f.levels[kind] / 2  # an ordinary message is far below the alert level
        assert sum(v for _, v in a["reasons"]) + ordinary == pytest.approx(np.log(p / (1 - p)), abs=0.01)
        seen.add(a["explains"])
    assert {"bullying_threat", "self_harm"} <= seen


def test_when_the_rules_alert_for_another_kind_the_reasons_are_about_theirs():
    agent = agent_with()
    him = agent.fusion_answers[agent.check_text("I am going to kill him").id]
    assert (him["compared"], him["kind"], him["explains"]) == ("only_rules", "bullying_threat", "self_harm")
    moved = dict(him["reasons"])
    assert moved["self-harm model"] > 0 > moved["who would be hurt"]


def test_an_answer_holds_no_text_and_only_the_last_200_are_kept():
    agent = agent_with()
    v = agent.check_text("I am going to kill Nimal")
    assert "nimal" not in json.dumps(agent.fusion_answers[v.id]).lower()
    for i in range(205):
        agent.check_text(f"message {i}")
    assert len(agent.fusion_answers) == 200 and v.id not in agent.fusion_answers


def test_a_mistake_in_the_comparison_never_stops_the_protection(monkeypatch):
    agent = agent_with()

    def broken(*args):
        raise RuntimeError("no answer")

    monkeypatch.setattr(agent.fusion, "answer", broken)
    assert agent.check_text("you should kys").alerts and agent.stats.counts["alerts"] == 1
    assert agent.snapshot()["fusion"]["failed"] == 1


def test_a_message_that_stays_on_the_screen_counts_once():
    agent = agent_with()
    codes = iter([20, 10, 20])
    agent.screen_source = type("Frames", (), {"grab": lambda self: screen(next(codes))})()
    agent.context = lambda: {"exe": "Discord.exe", "category": "chat", "title_hash": ""}
    agent.locked = lambda: False
    before = sum(agent.fusion_counts.values())
    for _ in range(3):
        agent.screen_tick()
    assert sum(agent.fusion_counts.values()) == before + 1


def test_the_app_gives_the_same_answer_as_version_2():
    agent, rows, answers = agent_with(scorer=models(loud=True)), [], []
    for text in [f"{m}{ending}" for m in MESSAGES for ending in ("", " ok", " tomorrow", " after school")]:
        v = agent.check_text(text)
        rows.append({"text": text, "today": {"alert": v.rung != "L0", "category": v.top_category, "p": v.p},
                     "signals": agent.analyzer.signals(Observation([TextSpan(text, "typed")], source="typed"))[0]})
        answers.append(agent.fusion_answers[v.id])
    expected = threat.readings(rows)
    assert [(a["alert"], a["kind"]) for a in answers] == [(bool(x), kind) for x, kind in expected["version 1"]]
    assert [(a["second"]["alert"], a["second"]["kind"]) for a in answers] == [(bool(x), kind) for x, kind in expected["version 2"]]


def test_version_2_can_only_add_an_alert_and_every_line_counts():
    agent, quiet = agent_with(), agent_with()
    him = agent.fusion_answers[agent.check_text("I am going to kill him").id]
    assert him["second"]["clues"] == ("person", "writer") and him["second"]["score"] > 0
    agent.fusion.version_2["level"], quiet.fusion.version_2["level"] = 0.0, 2.0  # always reached, never reached
    for text in MESSAGES:
        low, high = (a.fusion_answers[a.check_text(text).id] for a in (agent, quiet))
        assert (high["second"]["alert"], high["second"]["kind"], high["second"]["by"]) == (high["alert"], high["kind"], "version_1")
        if low["alert"] or not low["scores"]:
            assert (low["second"]["alert"], low["second"]["kind"]) == (low["alert"], low["kind"])
        else:
            assert (low["second"]["alert"], low["second"]["kind"], low["second"]["by"]) == (True, "bullying_threat", "threat_score")
    assert agent.snapshot()["fusion"]["added_by_version_2"] > 0 == quiet.snapshot()["fusion"]["added_by_version_2"]


def test_version_2_takes_the_line_with_the_highest_threat_score():
    analyzer, fusion = Analyzer(scorer=models()), LearnedFusion()

    def ask(*texts):
        obs = Observation([TextSpan(t, "ocr", read_confidence=0.97) for t in texts], source="screen")
        return fusion.answer(analyzer, obs, analyzer.analyze(obs, 12), 12).second

    him, both = ask("I am going to kill him"), ask("see you at practice", "I am going to kill him", "nice goal")
    assert (both.score, both.clues) == (him.score, him.clues) and him.score > ask("see you at practice").score


def test_without_language_models_version_2_has_no_score():
    agent = agent_with(scorer=TextScorer(use_heads=False))
    second = agent.fusion_answers[agent.check_text("you should kys").id]["second"]
    assert (second["alert"], second["by"], second["score"], second["clues"]) == (True, "version_1", None, ())


def test_the_window_gets_the_answer_only_in_compare_mode():
    for show in (True, False):
        api = Api(agent_with(show_fusion=show))
        view = api.check_text("you should kys")
        json.dumps(view)  # what the window receives must be plain data
        assert ("fusion" in view) == show and ("fusion" in api.feed(0)[0]) == show
    assert (api.status()["fusion"] is None) and Api(agent_with()).status()["fusion"]["same"] == 0
