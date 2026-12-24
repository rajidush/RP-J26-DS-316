"""
Tests for adult (18+) content detection: src/adult_detector.py, the
violence + adult combination in component1.py, the payload category, the
--no-adult flag and the dashboard helpers.

The NSFW model is NEVER downloaded: AdultContentDetector is tested with
transformers' from_pretrained mocked (exact scores, label order) and with a
tiny randomly-initialised ViT saved to a temp folder; everything else uses
fake detectors. No adult images are used — only blank test images.
"""
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from component1_screen_monitoring.src import config  # noqa: E402
from component1_screen_monitoring.src.adult_detector import (  # noqa: E402  (real class, bound
    AdultContentDetector as RealAdultContentDetector,             #  before conftest swaps it)
)
from component1_screen_monitoring.src.capture import RawFrame  # noqa: E402
from component1_screen_monitoring.src.component1 import (  # noqa: E402
    IncidentTracker,
    build_payload,
    combine_detections,
    detection_action,
    run_monitoring_loop,
    simulate_screen_capture,
    validate_payload,
)
from component1_screen_monitoring.src.detector import Detection  # noqa: E402
from component1_screen_monitoring.src.response_policy import decide  # noqa: E402

T0 = datetime(2026, 11, 30, 10, 0, 0, tzinfo=timezone.utc)


def _frame(seconds=0.0):
    return RawFrame(image=Image.new("RGB", (64, 40)),
                    timestamp=(T0 + timedelta(seconds=seconds)).isoformat(),
                    frame_reference=f"frame_{seconds}")


def _violence(p, threshold=config.THRESHOLD):
    flagged = p >= threshold
    return Detection(category="violence" if flagged else "safe", confidence=p, flagged=flagged,
                     inference_ms=40.0, region="full", n_crops=1)


def _adult(p, threshold=config.ADULT_BLOCK_THRESHOLD):
    flagged = p >= threshold
    return Detection(category="adult_content" if flagged else "safe", confidence=p,
                     flagged=flagged, inference_ms=30.0, model_version="nsfw_image_detection")


# ---------------------------------------------------------------------------
# AdultContentDetector — mocked transformers (no download)
# ---------------------------------------------------------------------------

def _mock_transformers(monkeypatch, id2label, logits):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    calls = {}

    class Inputs(dict):
        def to(self, device):
            return self

    class FakeProcessor:
        def __call__(self, images, return_tensors):
            calls["image_mode"] = images.mode
            return Inputs(pixel_values=torch.zeros(1, 3, 4, 4))

    class FakeModel:
        config = SimpleNamespace(id2label=id2label)

        def to(self, device):
            return self

        def eval(self):
            return self

        def __call__(self, **inputs):
            return SimpleNamespace(logits=torch.tensor([logits], dtype=torch.float32))

    def proc_from_pretrained(name, *a, **k):
        calls["processor_from"] = name
        return FakeProcessor()

    def model_from_pretrained(name, *a, **k):
        calls["model_from"] = name
        return FakeModel()

    monkeypatch.setattr(transformers.AutoImageProcessor, "from_pretrained", proc_from_pretrained)
    monkeypatch.setattr(transformers.AutoModelForImageClassification, "from_pretrained",
                        model_from_pretrained)
    return calls


def test_loads_falconsai_with_auto_classes_by_default(monkeypatch):
    calls = _mock_transformers(monkeypatch, {0: "normal", 1: "nsfw"}, [0.0, 0.0])
    det = RealAdultContentDetector(device="cpu")
    assert calls["processor_from"] == calls["model_from"] == "Falconsai/nsfw_image_detection"
    assert det.model_version == "nsfw_image_detection" and det.threshold == 0.50


def test_nsfw_index_read_from_id2label_not_hard_coded(monkeypatch):
    import math
    # "nsfw" deliberately at index 0 (Falconsai has it at 1) and upper-case.
    _mock_transformers(monkeypatch, {0: "NSFW", 1: "normal"}, [2.0, 0.0])
    det = RealAdultContentDetector(device="cpu")
    assert det.nsfw_idx == 0
    out = det.predict(Image.new("RGBA", (50, 30)))
    expected = 1 / (1 + math.exp(-2.0))                     # softmax([2, 0])[0] ≈ 0.8808
    assert out.confidence == round(expected, 4)
    assert out.flagged and out.category == "adult_content"
    assert out.model_version == "nsfw_image_detection" and out.inference_ms >= 0


def test_score_below_threshold_is_safe(monkeypatch):
    _mock_transformers(monkeypatch, {0: "normal", 1: "nsfw"}, [3.0, 0.0])   # P(nsfw) ≈ 0.047
    out = RealAdultContentDetector(device="cpu").predict(Image.new("RGB", (8, 8)))
    assert 0.0 <= out.confidence < 0.1 and not out.flagged and out.category == "safe"


def test_threshold_is_inclusive(monkeypatch):
    _mock_transformers(monkeypatch, {0: "normal", 1: "nsfw"}, [0.0, 0.0])   # P(nsfw) = 0.5
    assert RealAdultContentDetector(threshold=0.5, device="cpu").predict(Image.new("RGB", (8, 8))).flagged


def test_converts_screenshot_to_rgb(monkeypatch):
    calls = _mock_transformers(monkeypatch, {0: "normal", 1: "nsfw"}, [0.0, 0.0])
    RealAdultContentDetector(device="cpu").predict(Image.new("RGBA", (8, 8)))
    assert calls["image_mode"] == "RGB"


def test_model_without_nsfw_label_rejected(monkeypatch):
    _mock_transformers(monkeypatch, {0: "safe", 1: "violent"}, [0.0, 0.0])
    with pytest.raises(ValueError, match="no 'nsfw' class"):
        RealAdultContentDetector(device="cpu")


def test_bad_threshold_rejected(monkeypatch):
    _mock_transformers(monkeypatch, {0: "normal", 1: "nsfw"}, [0.0, 0.0])
    with pytest.raises(ValueError):
        RealAdultContentDetector(threshold=1.2, device="cpu")


def test_runs_a_real_tiny_local_model(tmp_path):
    """End-to-end through the real Auto* classes, with a tiny local ViT (no download)."""
    pytest.importorskip("torch")
    from transformers import ViTConfig, ViTForImageClassification, ViTImageProcessor

    cfg = ViTConfig(image_size=32, patch_size=8, hidden_size=32, num_hidden_layers=1,
                    num_attention_heads=2, intermediate_size=64, num_labels=2,
                    id2label={0: "normal", 1: "nsfw"}, label2id={"normal": 0, "nsfw": 1})
    ViTForImageClassification(cfg).save_pretrained(tmp_path)
    ViTImageProcessor(size={"height": 32, "width": 32}).save_pretrained(tmp_path)

    det = RealAdultContentDetector(tmp_path, device="cpu")
    assert det.nsfw_idx == 1 and det.labels == {0: "normal", 1: "nsfw"}
    img = Image.new("RGBA", (640, 400), (10, 20, 30, 255))
    a, b = det.predict(img), det.predict(img)
    assert 0.0 <= a.confidence <= 1.0 and a.confidence == b.confidence
    assert a.flagged == (a.confidence >= det.threshold)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def test_adult_settings_live_next_to_violence_thresholds():
    assert config.ADULT_BLOCK_THRESHOLD == 0.50                          # Bayes rule (results/11_thresholds)
    assert config.ADULT_MODEL_ID == "Falconsai/nsfw_image_detection"
    assert config.ADULT_DETECTION_ENABLED is True
    assert (config.THRESHOLD, config.BLOCK_THRESHOLD) == (0.5, 0.95)      # blur kept; block by Neyman–Pearson
    assert "explicit_visual" in config.BLOCK_CATEGORIES


# ---------------------------------------------------------------------------
# combine_detections — the stronger response wins
# ---------------------------------------------------------------------------

def test_adult_off_returns_violence_unchanged():
    v = _violence(0.7)
    assert combine_detections(v, None) is v


def test_neither_flagged_keeps_violence_result_with_both_scores():
    out = combine_detections(_violence(0.3), _adult(0.4))
    assert (out.category, out.confidence, out.flagged) == ("safe", 0.3, False)
    assert out.scores == {"violence": 0.3, "adult_content": 0.4}
    assert out.inference_ms == 70.0                                    # both models' time


def test_only_violence_flagged_is_unchanged_violence():
    out = combine_detections(_violence(0.7), _adult(0.2))
    assert (out.category, out.confidence) == ("violence", 0.7)
    assert detection_action(out) == "blur"


def test_only_adult_flagged_wins():
    out = combine_detections(_violence(0.1), _adult(0.9))
    assert (out.category, out.confidence, out.flagged) == ("adult_content", 0.9, True)
    assert detection_action(out) == "block"


def test_adult_block_beats_violence_blur():
    out = combine_detections(_violence(0.84), _adult(0.81))
    assert out.category == "adult_content" and detection_action(out) == "block"


def test_both_block_higher_score_wins():
    assert combine_detections(_violence(0.95), _adult(0.85)).category == "violence"
    assert combine_detections(_violence(0.96), _adult(0.97)).category == "adult_content"


def test_both_block_equal_scores_prefers_violence():
    assert combine_detections(_violence(0.97), _adult(0.97)).category == "violence"


def test_adult_has_no_blur_tier():
    assert detection_action(_adult(0.49)) is None                  # below 0.50 → nothing
    assert detection_action(_adult(0.50)) == "block"               # at 0.50 → block


def test_combine_works_with_namespace_detections():
    v = SimpleNamespace(category="safe", confidence=0.1, flagged=False, inference_ms=1.0,
                        region="full", region_box=None, n_crops=1)
    out = combine_detections(v, _adult(0.95))
    assert out.category == "adult_content" and out.scores["violence"] == 0.1


# ---------------------------------------------------------------------------
# Payload — category in context_metadata, existing fields unchanged
# ---------------------------------------------------------------------------

def test_adult_payload_is_schema_valid_explicit_visual_and_blocked():
    det = combine_detections(_violence(0.1), _adult(0.93))
    payload = build_payload(_frame(), det, session_id="s1", model_version="violence-vit-screen-ft-v2")
    assert payload == {
        "session_id": "s1",
        "timestamp": T0.isoformat(),
        "source_component": "component1_screen_monitoring",
        "content_type": "image",
        "risk_category": "explicit_visual",
        "confidence_score": 0.93,
        "context_metadata": {"duration_visible_ms": 0, "model_version": "nsfw_image_detection",
                             "category": "adult_content"},
    }
    assert decide(payload) == "block"


def test_violence_payload_keeps_existing_fields_and_adds_category():
    payload = build_payload(_frame(), combine_detections(_violence(0.7), _adult(0.1)),
                            session_id="s2", model_version="violence-vit-screen-ft-v2")
    assert payload["risk_category"] == "violence" and payload["confidence_score"] == 0.7
    assert payload["context_metadata"] == {"duration_visible_ms": 0,
                                           "model_version": "violence-vit-screen-ft-v2",
                                           "category": "violence"}
    assert decide(payload) == "blur"


def _schema():
    return json.loads(config.SCHEMA_PATH.read_text())


def test_payload_top_level_keys_unchanged_for_component3():
    """C3 builds TriggerPayload(**payload): a new top-level key would crash it."""
    allowed = set(_schema()["properties"])
    for det in (_violence(0.9), combine_detections(_violence(0.1), _adult(0.9))):
        assert set(build_payload(_frame(), det)) <= allowed
    assert set(simulate_screen_capture()) <= allowed


def test_mock_trigger_is_an_adult_content_example():
    payload = validate_payload(simulate_screen_capture())
    assert payload["risk_category"] == "explicit_visual"
    assert payload["context_metadata"]["category"] == "adult_content"
    assert payload["confidence_score"] >= config.ADULT_BLOCK_THRESHOLD


def test_schema_documents_context_metadata_category():
    prop = _schema()["properties"]["context_metadata"]["properties"]["category"]
    assert prop["enum"] == ["violence", "adult_content", "weapon"]      # "weapon" added 2026-12-19


def test_mock_demo_payloads_carry_category():
    from component1_screen_monitoring.src.response import mock_payload

    assert mock_payload("explicit_visual", 0.88, "s")["context_metadata"]["category"] == "adult_content"
    assert mock_payload("violence", 0.7, "s")["context_metadata"]["category"] == "violence"
    validate_payload(mock_payload("explicit_visual", 0.88, "s"))


# ---------------------------------------------------------------------------
# Monitoring loop — both detectors, same in-memory frame, nothing on disk
# ---------------------------------------------------------------------------

class ViolenceStub:
    threshold, model_version = config.THRESHOLD, "violence-vit-screen-ft-v2"

    def __init__(self, probs):
        self._probs, self.images = iter(probs), []

    def predict_regions(self, image, prev_image=None, strategy="full"):
        self.images.append(image)
        return _violence(next(self._probs))


class AdultStub:
    threshold = config.ADULT_BLOCK_THRESHOLD

    def __init__(self, probs):
        self._probs, self.images = iter(probs), []

    def predict(self, image):
        self.images.append(image)
        return _adult(next(self._probs))


def _clock_frames():
    n = {"i": 0}

    def capture():
        f = _frame(2 * n["i"])
        n["i"] += 1
        return f
    return capture


def test_loop_runs_both_detectors_on_the_same_frame_and_never_saves(monkeypatch):
    def no_save(*a, **k):
        raise AssertionError("a screenshot was written to disk")
    monkeypatch.setattr(Image.Image, "save", no_save)

    v, a = ViolenceStub([0.1, 0.1, 0.7, 0.1]), AdultStub([0.2, 0.95, 0.1, 0.1])
    payloads, results = [], []
    stats = run_monitoring_loop(v, max_iterations=4, capture_fn=_clock_frames(),
                                sleep_fn=lambda s: None, on_payload=payloads.append,
                                on_result=lambda f, d, p: results.append(d), adult_detector=a)
    assert stats == {"frames": 4, "payloads": 2, "errors": 0, "skipped": 0}
    assert all(x is y for x, y in zip(v.images, a.images)) and len(a.images) == 4
    assert [p["context_metadata"]["category"] for p in payloads] == ["adult_content", "violence"]
    assert [p["risk_category"] for p in payloads] == ["explicit_visual", "violence"]
    assert payloads[0]["session_id"] == payloads[1]["session_id"]    # consecutive flags: one incident
    assert results[0].scores == {"violence": 0.1, "adult_content": 0.2}
    for p in payloads:
        validate_payload(p)


def test_loop_without_adult_detector_behaves_as_before():
    payloads = []
    run_monitoring_loop(ViolenceStub([0.9, 0.2]), max_iterations=2, capture_fn=_clock_frames(),
                        sleep_fn=lambda s: None, on_payload=payloads.append)
    assert len(payloads) == 1
    assert payloads[0]["risk_category"] == "violence" and payloads[0]["confidence_score"] == 0.9


def test_capture_and_classify_uses_adult_detector():
    from component1_screen_monitoring.src.component1 import capture_and_classify

    payload = capture_and_classify(ViolenceStub([0.2]), capture_fn=_clock_frames(),
                                   adult_detector=AdultStub([0.85]))
    assert payload["risk_category"] == "explicit_visual"


# ---------------------------------------------------------------------------
# run_monitor.py --no-adult
# ---------------------------------------------------------------------------

def _run_monitor_once(monkeypatch, extra_argv):
    from component1_screen_monitoring.src import detector as det_mod, run_monitor
    seen = {}

    class Det:
        device, model_version = "cpu", "fake"

        def __init__(self, model_dir, threshold):
            pass

    monkeypatch.setattr(det_mod, "ViolenceDetector", Det)
    monkeypatch.setattr(run_monitor, "capture_and_classify",
                        lambda d, strategy, adult_detector=None, weapon_detector=None:
                        seen.update(adult=adult_detector, weapon=weapon_detector))
    monkeypatch.setattr(sys, "argv", ["run_monitor.py", "--once", *extra_argv])
    run_monitor.main()
    return seen


def test_adult_detection_on_by_default(monkeypatch, no_adult_model_download):
    seen = _run_monitor_once(monkeypatch, [])
    assert isinstance(seen["adult"], no_adult_model_download)
    assert seen["adult"].threshold == 0.50 and seen["adult"].device == "cpu"


def test_no_adult_flag_turns_it_off(monkeypatch, no_adult_model_download):
    seen = _run_monitor_once(monkeypatch, ["--no-adult"])
    assert seen["adult"] is None and no_adult_model_download.instances == []


def test_adult_threshold_flag(monkeypatch):
    assert _run_monitor_once(monkeypatch, ["--adult-threshold", "0.9"])["adult"].threshold == 0.9


def test_adult_model_load_failure_exits_with_hint(monkeypatch):
    from component1_screen_monitoring.src import adult_detector

    def offline(*a, **k):
        raise OSError("no network")
    monkeypatch.setattr(adult_detector, "AdultContentDetector", offline)
    with pytest.raises(SystemExit, match="--no-adult"):
        _run_monitor_once(monkeypatch, [])


# ---------------------------------------------------------------------------
# Dashboard helpers
# ---------------------------------------------------------------------------

def test_dashboard_reading_has_both_scores_and_category():
    from component1_screen_monitoring.src.dashboard_state import ReadingHistory, process_frame

    v, a, cap, tracker = ViolenceStub([0.2, 0.3]), AdultStub([0.1, 0.9]), _clock_frames(), IncidentTracker()
    h = ReadingHistory()
    r1, _, prev = process_frame(v, cap, tracker, "full", None, a)
    r2, _, _ = process_frame(v, cap, tracker, "full", prev, a)
    h.add(r1)
    h.add(r2)
    assert (r1.p_violent, r1.p_adult, r1.category, r1.flagged) == (0.2, 0.1, "safe", False)
    assert (r2.p_violent, r2.p_adult, r2.category, r2.flagged) == (0.3, 0.9, "adult_content", True)
    assert r2.payload["context_metadata"]["category"] == "adult_content"
    assert h.chart_rows(0.5, 0.8)[1] == {"seconds": 2.0, "p_violent": 0.3, "threshold": 0.5,
                                         "p_nsfw": 0.9, "adult_threshold": 0.8}


def test_dashboard_reading_with_adult_off():
    from component1_screen_monitoring.src.dashboard_state import process_frame

    r, _, _ = process_frame(ViolenceStub([0.7]), _clock_frames(), IncidentTracker(), "full")
    assert r.p_adult is None and r.category == "violence" and r.p_violent == 0.7
