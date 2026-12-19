"""
Tests for Function 1's output path: RawFrame + Detection → schema-valid payload,
and the continuous monitoring loop.

Uses fake detections and fake frames, so the real model and screen are not needed.
"""
import copy
import json
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from jsonschema import Draft7Validator, ValidationError
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from component1_screen_monitoring.src.capture import RawFrame
from component1_screen_monitoring.src.component1 import (
    build_payload,
    capture_and_classify,
    run_monitoring_loop,
    simulate_screen_capture,
    validate_payload,
)
from component1_screen_monitoring.src.config import SCHEMA_PATH, THRESHOLD

T0 = datetime(2026, 10, 7, 10, 0, 0, tzinfo=timezone.utc)


def _frame(seconds=0.0):
    ts = (T0 + timedelta(seconds=seconds)).isoformat()
    return RawFrame(image=Image.new("RGB", (64, 40)), timestamp=ts, frame_reference=f"frame_{seconds}")


def _detection(p_violent, threshold=THRESHOLD):
    flagged = p_violent >= threshold
    return SimpleNamespace(category="violence" if flagged else "safe",
                           confidence=p_violent, flagged=flagged, inference_ms=12.0,
                           region="full", region_box=None, n_crops=1)


def _independent_validator():
    """Validate with a fresh validator built here, not the one under test."""
    schema = json.loads(SCHEMA_PATH.read_text())
    return Draft7Validator(schema, format_checker=Draft7Validator.FORMAT_CHECKER)


# ---------------------------------------------------------------------------
# build_payload / validate_payload
# ---------------------------------------------------------------------------

def test_flagged_payload_matches_schema():
    payload = build_payload(_frame(), _detection(0.93), session_id="abc", duration_visible_ms=4000)
    _independent_validator().validate(payload)
    assert payload == {
        "session_id": "abc",
        "timestamp": T0.isoformat(),
        "source_component": "component1_screen_monitoring",
        "content_type": "image",
        "risk_category": "violence",
        "confidence_score": 0.93,
        "context_metadata": {"duration_visible_ms": 4000, "model_version": "violence-vit-screen-ft-v2",
                             "category": "violence"},
    }


def test_flagged_payload_gets_fresh_session_id_by_default():
    a = build_payload(_frame(), _detection(0.9))
    b = build_payload(_frame(), _detection(0.9))
    assert a["session_id"] != b["session_id"]


def test_not_flagged_frame_gives_no_payload():
    assert build_payload(_frame(), _detection(0.2)) is None


def test_threshold_boundary_is_inclusive():
    assert build_payload(_frame(), _detection(THRESHOLD)) is not None


def test_mock_payload_still_valid():
    validate_payload(simulate_screen_capture())


def _valid():
    return build_payload(_frame(), _detection(0.9), session_id="s")


@pytest.mark.parametrize("mutate", [
    lambda p: p.pop("session_id"),
    lambda p: p.pop("confidence_score"),
    lambda p: p.update(risk_category="safe"),
    lambda p: p.update(content_type="screenshot"),
    lambda p: p.update(source_component="component2_hate_speech_detection"),
    lambda p: p.update(confidence_score=1.5),
    lambda p: p.update(confidence_score=-0.1),
    lambda p: p.update(confidence_score="0.9"),
    lambda p: p.update(timestamp="not-a-date"),
    lambda p: p["context_metadata"].update(duration_visible_ms=1.5),
], ids=["no_session_id", "no_confidence", "safe_category", "bad_content_type",
        "wrong_source", "confidence_gt_1", "confidence_lt_0", "confidence_str",
        "bad_timestamp", "duration_not_int"])
def test_invalid_payloads_rejected(mutate):
    payload = copy.deepcopy(_valid())
    mutate(payload)
    with pytest.raises(ValidationError):
        validate_payload(payload)


# ---------------------------------------------------------------------------
# capture_and_classify
# ---------------------------------------------------------------------------

class FakeDetector:
    """Returns p_violent values from a list, one per predict()/predict_regions() call."""

    threshold = THRESHOLD

    def __init__(self, probs):
        self._probs = iter(probs)
        self.region_calls = []                 # (prev_image, strategy) per predict_regions call

    def predict(self, image):
        return _detection(next(self._probs))

    def predict_regions(self, image, prev_image=None, strategy="tiles+motion"):
        self.region_calls.append((prev_image, strategy))
        return self.predict(image)


def test_capture_and_classify_flagged_and_not():
    assert capture_and_classify(FakeDetector([0.1]), capture_fn=_frame) is None
    payload = capture_and_classify(FakeDetector([0.8]), capture_fn=_frame)
    _independent_validator().validate(payload)


# ---------------------------------------------------------------------------
# run_monitoring_loop
# ---------------------------------------------------------------------------

def _clock_frames():
    """capture_fn yielding frames 2 s apart."""
    n = {"i": 0}

    def capture():
        f = _frame(seconds=2 * n["i"])
        n["i"] += 1
        return f
    return capture


def test_loop_stops_after_max_iterations():
    sleeps, payloads = [], []
    stats = run_monitoring_loop(FakeDetector([0.1] * 10), interval=2.0, max_iterations=4,
                                on_payload=payloads.append, capture_fn=_clock_frames(),
                                sleep_fn=sleeps.append)
    assert stats == {"frames": 4, "payloads": 0, "errors": 0, "skipped": 0}
    assert len(sleeps) == 3                    # no sleep after the last frame
    assert payloads == []


def test_loop_groups_consecutive_flagged_frames_into_incidents():
    payloads = []
    probs = [0.9, 0.95, 0.1, 0.8, 0.85]       # incident A (2 frames), safe, incident B (2)
    stats = run_monitoring_loop(FakeDetector(probs), max_iterations=5,
                                on_payload=payloads.append, capture_fn=_clock_frames(),
                                sleep_fn=lambda s: None)
    assert stats["payloads"] == 4
    v = _independent_validator()
    for p in payloads:
        v.validate(p)
    a1, a2, b1, b2 = payloads
    assert a1["session_id"] == a2["session_id"] != b1["session_id"] == b2["session_id"]
    assert [p["context_metadata"]["duration_visible_ms"] for p in payloads] == [0, 2000, 0, 2000]


def test_loop_logs_not_flagged_at_debug(caplog):
    with caplog.at_level(logging.DEBUG, logger="component1_screen_monitoring.src.component1"):
        run_monitoring_loop(FakeDetector([0.2]), max_iterations=1,
                            capture_fn=_clock_frames(), sleep_fn=lambda s: None)
    debug = [r for r in caplog.records if r.levelno == logging.DEBUG]
    assert any("not flagged" in r.getMessage() for r in debug)


def test_loop_exits_cleanly_on_ctrl_c():
    calls = {"n": 0}

    def capture():
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt
        return _frame(calls["n"])

    stats = run_monitoring_loop(FakeDetector([0.1] * 5), max_iterations=None,
                                capture_fn=capture, sleep_fn=lambda s: None)
    assert stats["frames"] == 2


def test_loop_survives_a_failing_frame():
    class Flaky(FakeDetector):
        def predict(self, image):
            p = next(self._probs)
            if p is None:
                raise RuntimeError("boom")
            return _detection(p)

    stats = run_monitoring_loop(Flaky([0.1, None, 0.9]), max_iterations=3,
                                on_payload=lambda p: None, capture_fn=_clock_frames(),
                                sleep_fn=lambda s: None)
    assert stats == {"frames": 3, "payloads": 1, "errors": 1, "skipped": 0}


def test_loop_passes_small_previous_frame_and_strategy():
    def capture():
        return RawFrame(image=Image.new("RGB", (1440, 900), "white"),
                        timestamp=T0.isoformat(), frame_reference="f")

    det = FakeDetector([0.1, 0.1, 0.1])
    run_monitoring_loop(det, max_iterations=3, capture_fn=capture, sleep_fn=lambda s: None,
                        strategy="tiles")
    prevs = [p for p, _ in det.region_calls]
    assert prevs[0] is None                    # first frame has no previous frame
    assert all(p.mode == "L" and p.width <= 160 for p in prevs[1:])   # downscaled copy only
    assert {s for _, s in det.region_calls} == {"tiles"}


# ---------------------------------------------------------------------------
# model_version in the payload, detection modes
# ---------------------------------------------------------------------------

def test_payload_reports_default_model_version():
    from component1_screen_monitoring.src.config import MODEL_DIR, MODEL_VERSION
    assert MODEL_VERSION == MODEL_DIR.name == "violence-vit-screen-ft-v2"
    payload = build_payload(_frame(), _detection(0.9))
    assert payload["context_metadata"]["model_version"] == "violence-vit-screen-ft-v2"


def test_payload_reports_the_detectors_model():
    det = FakeDetector([0.9])
    det.model_version = "violence-vit-screen-ft-v1"           # e.g. run_monitor --model-dir <ft-v1>
    payload = capture_and_classify(det, capture_fn=_frame)
    _independent_validator().validate(payload)
    assert payload["context_metadata"]["model_version"] == "violence-vit-screen-ft-v1"
    payloads = []
    det = FakeDetector([0.9]); det.model_version = "custom-model"
    run_monitoring_loop(det, max_iterations=1, on_payload=payloads.append, capture_fn=_frame,
                        sleep_fn=lambda s: None)
    assert payloads[0]["context_metadata"]["model_version"] == "custom-model"


def test_modes_default_is_whole_screen():
    from component1_screen_monitoring.src import config
    assert config.MODES == {"default": "full", "strict": "tiles"}
    assert config.DEFAULT_MODE == "default" and config.REGION_STRATEGY == "full"
    assert config.THRESHOLD == 0.5
    assert config.PRETRAINED_MODEL_DIR.name == "violence-vit-pretrained-hf"
    assert config.RLVS_FT_V1_MODEL_DIR.name == "violence-vit-screen-ft-v1"


@pytest.mark.parametrize("argv, strategy", [([], "full"), (["--mode", "strict"], "tiles"),
                                            (["--mode", "strict", "--strategy", "motion"], "motion")])
def test_run_monitor_mode_selects_strategy(monkeypatch, capsys, argv, strategy):
    from component1_screen_monitoring.src import detector as det_mod, run_monitor
    seen = {}

    class Det:
        device, model_version = "cpu", "fake"
        def __init__(self, model_dir, threshold):
            seen["model_dir"] = model_dir

    monkeypatch.setattr(det_mod, "ViolenceDetector", Det)
    monkeypatch.setattr(run_monitor, "capture_and_classify",
                        lambda d, strategy, adult_detector=None, weapon_detector=None:
                        seen.update(strategy=strategy))
    monkeypatch.setattr(sys, "argv", ["run_monitor.py", "--once", *argv])
    run_monitor.main()
    assert seen["strategy"] == strategy
    from component1_screen_monitoring.src.config import MODEL_DIR
    assert seen["model_dir"] == MODEL_DIR


def test_run_monitor_missing_model_exits_with_download_hint(monkeypatch, tmp_path):
    from component1_screen_monitoring.src import run_monitor
    monkeypatch.setattr(sys, "argv", ["run_monitor.py", "--once", "--model-dir", str(tmp_path / "violence-vit-screen-ft-v2")])
    with pytest.raises(SystemExit) as e:
        run_monitor.main()
    msg = str(e.value)
    assert "config.json is missing" in msg and "pp1_component1/checkpoints/violence-vit-screen-ft-v2" in msg


def test_on_result_called_for_every_frame_with_payload_or_none():
    seen = []
    run_monitoring_loop(FakeDetector([0.1, 0.9, 0.2]), max_iterations=3, capture_fn=_clock_frames(),
                        sleep_fn=lambda s: None, on_payload=lambda p: None,
                        on_result=lambda f, d, p: seen.append(p))
    assert len(seen) == 3
    assert seen[0] is None and seen[2] is None
    validate_payload(seen[1])
    assert "image" not in seen[1] and all(not hasattr(v, "size") for v in seen[1].values())


def test_should_stop_ends_loop():
    n = {"i": 0}

    def stop():
        n["i"] += 1
        return n["i"] > 2

    stats = run_monitoring_loop(FakeDetector([0.1] * 9), capture_fn=_clock_frames(),
                                sleep_fn=lambda s: None, should_stop=stop)
    assert stats["frames"] == 2


def test_cli_respond_requires_live_or_mock():
    import subprocess
    script = Path(__file__).resolve().parents[1] / "src" / "run_monitor.py"
    r = subprocess.run([sys.executable, str(script), "--once", "--respond"],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "--respond works with --live or --mock" in r.stderr

@pytest.mark.parametrize("argv, strategy", [(["--live", "--respond"], "full"),
                                            (["--live", "--mode", "strict", "--respond", "block"], "tiles"),
                                            (["--mock", "--respond", "auto", "--max-iterations", "3"], "full")])
def test_run_monitor_mode_model_dir_and_respond_together(monkeypatch, tmp_path, argv, strategy):
    """--mode / --model-dir decide the detector + strategy that the Function 2 overlay path uses."""
    from component1_screen_monitoring.src import detector as det_mod, run_monitor
    seen = {}

    class Det:
        device, model_version = "cpu", "fake"
        def __init__(self, model_dir, threshold):
            seen["model_dir"] = model_dir
        def predict_regions(self, image, prev_image=None, strategy="full"):     # warm-up call
            seen["warmup_strategy"] = strategy

    monkeypatch.setattr(det_mod, "ViolenceDetector", Det)
    monkeypatch.setattr(run_monitor, "run_with_overlay",
                        lambda args, detector=None, adult_detector=None, weapon_detector=None:
                        seen.update(args=args, detector=detector))
    model_dir = tmp_path / "some-model"
    monkeypatch.setattr(sys, "argv", ["run_monitor.py", *argv, "--model-dir", str(model_dir)])
    run_monitor.main()
    args = seen["args"]
    assert args.strategy == strategy and args.respond in ("auto", "block")
    if args.live:
        assert seen["model_dir"] == model_dir and isinstance(seen["detector"], Det)
        assert seen["warmup_strategy"] == strategy
    else:                                   # mock: no model loaded
        assert "model_dir" not in seen and args.max_iterations == 3
