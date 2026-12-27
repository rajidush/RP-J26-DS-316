"""The picture in the fusion: fair picture scores, and a picture that can add an alert but never cancel one."""
import numpy as np
import pytest

from component2_hate_speech_detection.fusion_model import memes as m
from component2_hate_speech_detection.fusion_model.data import norm
from component2_hate_speech_detection.fusion_model.methods import BASE, TARGET_WORDS
from component2_hate_speech_detection.src.engine.signals import SIGNAL_NAMES

NAMES = BASE + TARGET_WORDS


def _signals(**given) -> dict:
    return {**dict.fromkeys(SIGNAL_NAMES, 0.0), "read_confidence": 0.99, "source.ocr": 1.0, **given}


class _Words:
    """Stands in for the text fusion: its threat score is C2's hate score, the other kinds stay low."""

    def predict(self, records):
        return np.array([[r["hate_model"] or 0.0, 0.01, 0.01] for r in records])


def _meme(*hate, alert=False, confidence=0.99) -> dict:
    spans = [{"today": {"alert": alert, "category": "bullying", "p": 0.5}, "signals": _signals(hate_model=h, read_confidence=confidence)} for h in hate]
    return {"id": 1, "today": {"alert": alert, "category": "bullying", "p": 0.5}, "spans": spans}


def test_memes_with_the_same_caption_share_a_fold():
    captions = [f"caption {i % 40}" for i in range(200)] + ["Caption 3!", "CAPTION 3"]
    folds = m.folds_by_caption(captions)
    assert len({f for c, f in zip(captions, folds) if norm(c) == "caption 3"}) == 1
    assert set(folds) == set(range(m.FOLDS))


def test_no_training_meme_has_a_caption_of_the_test_part():
    train = [{"id": i, "text": f"text {i}"} for i in range(50)]
    picked = m.chosen(train, [{"id": 99, "text": "Text 7."}], 49)
    assert len(picked) == 49 and all(r["text"] != "text 7" for r in picked)


def test_the_strongest_part_of_the_words_counts():
    levels = np.array([0.6, 0.3, 0.7])
    out = m.read_words(_meme(0.2, 0.9, 0.1), _Words(), levels)
    assert out["words"] == pytest.approx(0.9) and out["words_alert"] and out["signals"]["hate_model"] == 0.9
    assert not m.read_words(_meme(0.2), _Words(), levels)["words_alert"]
    assert m.read_words(_meme(), _Words(), levels) == {"words": None, "signals": None, "words_alert": False}


def test_badly_read_words_keep_the_alert_of_today():
    levels = np.array([0.6, 0.3, 0.7])
    assert m.read_words(_meme(0.2, alert=True, confidence=0.5), _Words(), levels)["words_alert"]
    assert not m.read_words(_meme(0.2, alert=True), _Words(), levels)["words_alert"], "clearly read: the fusion may cancel it"


def test_a_meme_without_words_is_neutral_and_the_picture_can_be_left_out():
    memes = [{"words": None, "signals": None, "picture": 0.9}, {"words": 0.9, "signals": _signals(), "picture": 0.5}]
    small = m.inputs(memes, "small", NAMES)
    assert small.shape == (2, 2) and small[0, 0] == 0 and small[1, 0] > 0 and small[0, 1] > 0 and small[1, 1] == pytest.approx(0)
    full = m.inputs(memes, "all signals", NAMES)
    assert full.shape == (2, 2 * len(NAMES) + 1)
    assert np.array_equal(full[:, :-1], m.inputs(memes, "all signals, without the picture", NAMES))


def test_the_picture_gets_no_more_false_alerts_than_today():
    y = np.array([0] * 10 + [1] * 5)
    p = np.concatenate([np.linspace(0.05, 0.5, 10), np.linspace(0.3, 0.9, 5)])
    today = np.array([True] * 3 + [False] * 12)
    words = np.array([True] + [False] * 14)
    level = m.picture_level(p, y, words, today)
    assert (words | (p >= level))[y == 0].sum() == 3
    assert m.picture_level(p, y, np.array([True] * 4 + [False] * 11), today) == float("inf"), "the words used up the limit"


def test_the_frozen_text_fusion_is_the_picked_one():
    model, levels = m.words_model()
    assert model.names == NAMES and model.parameters == 183
    report = m.json.loads(m.RESULTS.read_text(encoding="utf-8"))
    assert report["picked"] == m.WORDS and list(report["methods"][m.WORDS]["levels"].values()) == levels.tolist()
    rows = [_signals(hate_model=h, **{"target_words.other": 1.0}) for h in (0.05, 0.95)]
    p = model.predict(rows)
    assert p.shape == (2, 3) and p[1, 0] > p[0, 0]


def test_freezing_keeps_every_score():
    from component2_hate_speech_detection.fusion_model.methods import Data, Logistic

    rng = np.random.default_rng(2)
    records = [_signals(hate_model=float(rng.uniform()), self_harm_model=float(rng.uniform())) for _ in range(60)]
    y = np.column_stack([rng.integers(0, 2, 60) for _ in range(3)]).astype(float)
    fitted = Logistic(NAMES).fit(Data(records, y, np.arange(60)))
    assert np.allclose(fitted.frozen().predict(records), fitted.predict(records), atol=1e-12)


def test_the_small_fusion_learns_that_the_picture_matters():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 600)
    memes = [{"words": float(rng.uniform(0.1, 0.9)), "signals": None, "picture": float(np.clip(0.3 + 0.4 * t + rng.normal(0, 0.15), 0.01, 0.99))} for t in y]
    x = m.inputs(memes, "small", NAMES)
    p = m.out_of_fold(x, y, np.arange(600) % 5)
    assert m.auroc(p, y) > 0.9
    words, picture = m.fit(x, y).coef_[0]
    assert picture > 5 * abs(words)
    gain, low, high = m.interval(p, np.array([r["words"] for r in memes]), y)
    assert low < gain < high and low > 0.2


def test_the_picture_scores_of_the_training_memes_are_from_copies_that_did_not_see_them():
    if not m.PICTURES.exists():
        pytest.skip("the picture scores are only on the laptop")
    z = np.load(m.PICTURES)
    fold = dict(zip(z["ids"].tolist(), z["fold"].tolist()))
    train = m.manifest("train")
    assert len(z["ids"]) == len(fold) == len(train) + 500 and ((z["p"] > 0) & (z["p"] < 1)).all()
    by_caption = {}
    for r in train:
        assert 0 <= fold[r["id"]] < m.FOLDS
        assert by_caption.setdefault(norm(r["text"]), fold[r["id"]]) == fold[r["id"]]
    assert all(fold[r["id"]] == -1 for r in m.manifest("test")), "the real model scores the test memes"
