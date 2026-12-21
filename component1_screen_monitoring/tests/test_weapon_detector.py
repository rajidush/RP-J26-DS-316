"""
Tests for weapon (gun) detection: src/weapon_detector.py (safe loading, gun-class-only
score), the violence + adult + weapon combination, the weapon payload, the blur-only
response, --no-weapon and the dashboard helpers.

The RF-DETR weights are NEVER loaded: the loader is tested on tiny checkpoints written to a
temp folder, the model class is replaced by a fake, and everything else uses fake detectors.
"""
import argparse
import hashlib
import sys
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from component1_screen_monitoring.src import config  # noqa: E402
from component1_screen_monitoring.src import weapon_detector as wd  # noqa: E402
from component1_screen_monitoring.src.capture import RawFrame  # noqa: E402
from component1_screen_monitoring.src.component1 import (  # noqa: E402
    build_payload,
    classify_frame,
    combine_detections,
    detection_action,
    run_monitoring_loop,
    validate_payload,
)
from component1_screen_monitoring.src.detector import Detection  # noqa: E402
from component1_screen_monitoring.src.response import ResponseController  # noqa: E402
from component1_screen_monitoring.src.response_policy import decide  # noqa: E402

RealWeaponDetector = wd.WeaponDetector          # bound before conftest swaps it in each test
T0 = datetime(2026, 12, 20, 10, 0, 0, tzinfo=timezone.utc)


def _frame(seconds=0.0, size=(64, 40)):
    return RawFrame(image=Image.new("RGB", size), timestamp=(T0 + timedelta(seconds=seconds)).isoformat(),
                    frame_reference=f"frame_{seconds}")


def _violence(p):
    flagged = p >= config.THRESHOLD
    return Detection(category="violence" if flagged else "safe", confidence=p, flagged=flagged,
                     inference_ms=40.0)


def _adult(p):
    flagged = p >= config.ADULT_BLOCK_THRESHOLD
    return Detection(category="adult_content" if flagged else "safe", confidence=p, flagged=flagged,
                     inference_ms=30.0, model_version="nsfw_image_detection")


def _weapon(p):
    flagged = p >= config.WEAPON_GUN_THRESHOLD
    return Detection(category="weapon" if flagged else "safe", confidence=p, flagged=flagged,
                     inference_ms=60.0, model_version="weapon-threat-rfdetr")


# ---------------------------------------------------------------------------
# Safe loading: SHA-256 first, then weights_only=True with argparse.Namespace only
# ---------------------------------------------------------------------------

def _save_ckpt(path, obj):
    import torch
    torch.save(obj, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ckpt():
    import torch
    return {"model": {"w": torch.zeros(2, 2)}, "args": argparse.Namespace(resolution=384, class_names=["Gun"])}


def test_missing_weights_file_says_how_to_get_them(tmp_path):
    with pytest.raises(FileNotFoundError, match="--no-weapon"):
        wd.load_checkpoint(tmp_path / "nope.pth", "0" * 64)


def test_hash_mismatch_refuses_before_unpickling(tmp_path, monkeypatch):
    import torch
    p = tmp_path / "w.pth"
    _save_ckpt(p, _ckpt())
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("torch.load called before the hash check"))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        wd.load_checkpoint(p, "0" * 64)


def test_load_uses_weights_only_true(tmp_path, monkeypatch):
    import torch
    p = tmp_path / "w.pth"
    digest = _save_ckpt(p, _ckpt())
    real_load, seen = torch.load, {}

    def spy(*a, **k):
        seen.update(k)
        return real_load(*a, **k)
    monkeypatch.setattr(torch, "load", spy)
    ck = wd.load_checkpoint(p, digest)
    assert seen["weights_only"] is True and vars(ck["args"])["resolution"] == 384


def test_only_argparse_namespace_is_allowed(tmp_path):
    p = tmp_path / "w.pth"
    digest = _save_ckpt(p, {"model": {}, "args": types.SimpleNamespace(resolution=384)})
    with pytest.raises(Exception):                 # SimpleNamespace is not on the allow-list
        wd.load_checkpoint(p, digest)


def test_sha256_in_config_is_the_downloaded_file():
    assert len(config.WEAPON_MODEL_SHA256) == 64
    assert config.WEAPON_MODEL_FILE == "checkpoint_best_total.pth" and config.WEAPON_GUN_CLASS_ID == 1


# ---------------------------------------------------------------------------
# WeaponDetector (real class, fake RF-DETR model)
# ---------------------------------------------------------------------------

class _FakeNet:
    def __init__(self, missing=(), unexpected=()):
        self._r = (list(missing), list(unexpected))

    def load_state_dict(self, sd, strict=True):
        assert strict is False
        return self._r

    def parameters(self):
        import torch
        return [torch.zeros(3, 2)]


class _FakeRFDETR:
    """Stands in for rfdetr.RFDETRNano. predict() returns class ids / confidences."""

    net = _FakeNet()
    result = SimpleNamespace(class_id=[2, 1, 1, 4], confidence=[0.95, 0.6, 0.75, 0.9])

    def __init__(self, pretrain_weights, num_classes, resolution, device):
        assert pretrain_weights is None and num_classes == 4
        self.kwargs = dict(resolution=resolution, device=device)
        self.model = SimpleNamespace(model=_FakeRFDETR.net)
        self.images = []

    def predict(self, image, threshold):
        self.images.append(image)
        r = _FakeRFDETR.result
        return SimpleNamespace(class_id=_L(r.class_id), confidence=_L(r.confidence))


class _L(list):
    def tolist(self):
        return list(self)


@pytest.fixture
def fake_rfdetr(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "rfdetr", SimpleNamespace(RFDETRNano=_FakeRFDETR))
    _FakeRFDETR.net = _FakeNet(missing=["_kp_active_mask"])
    p = tmp_path / "weapon-threat-rfdetr" / "checkpoint_best_total.pth"
    p.parent.mkdir()
    return p, _save_ckpt(p, _ckpt())


def test_gun_class_only_and_threshold(fake_rfdetr):
    path, digest = fake_rfdetr
    det = RealWeaponDetector(path, threshold=0.7, device="cpu", expected_sha256=digest)
    img = Image.new("RGB", (1280, 800))
    d = det.predict(img)
    # explosive 0.95 (id 2) and knife 0.9 (id 4) are ignored; best gun box (id 1) = 0.75
    assert (d.category, d.confidence, d.flagged, d.model_version) == ("weapon", 0.75, True, "weapon-threat-rfdetr")
    assert det.model.images[0].size == (1280, 800)           # whole screen, one call
    assert det.model.kwargs == {"resolution": 384, "device": "cpu"} and det.parameters == 6
    det.threshold = 0.8
    assert det.predict(img).category == "safe"


def test_no_gun_box_scores_zero(fake_rfdetr, monkeypatch):
    path, digest = fake_rfdetr
    monkeypatch.setattr(_FakeRFDETR, "result", SimpleNamespace(class_id=[2], confidence=[0.99]))
    d = RealWeaponDetector(path, device="cpu", expected_sha256=digest).predict(Image.new("RGB", (8, 8)))
    assert d.confidence == 0.0 and not d.flagged


def test_state_dict_mismatch_is_rejected(fake_rfdetr):
    path, digest = fake_rfdetr
    _FakeRFDETR.net = _FakeNet(missing=["transformer.class_embed.weight"])
    with pytest.raises(RuntimeError, match="does not match"):
        RealWeaponDetector(path, device="cpu", expected_sha256=digest)


def test_bad_threshold():
    with pytest.raises(ValueError):
        RealWeaponDetector(threshold=1.5)


# ---------------------------------------------------------------------------
# combine_detections — weapon only blurs, stronger response wins
# ---------------------------------------------------------------------------

def test_weapon_off_keeps_old_behaviour():
    v = _violence(0.7)
    assert combine_detections(v, None) is v and combine_detections(v, None, weapon=None) is v


def test_weapon_only_fires_blurs():
    out = combine_detections(_violence(0.2), None, weapon=_weapon(0.92))
    assert out.category == "weapon" and out.confidence == 0.92 and detection_action(out) == "blur"
    assert out.scores == {"violence": 0.2, "weapon": 0.92} and out.inference_ms == 100.0


def test_weapon_below_threshold_is_safe():
    out = combine_detections(_violence(0.2), _adult(0.1), weapon=_weapon(0.69))
    assert not out.flagged and out.scores == {"violence": 0.2, "adult_content": 0.1, "weapon": 0.69}


def test_violence_blur_tie_goes_to_violence_even_with_higher_gun_score():
    out = combine_detections(_violence(0.6), None, weapon=_weapon(0.99))
    assert out.category == "violence" and out.confidence == 0.6 and detection_action(out) == "blur"


def test_violence_block_beats_weapon():
    out = combine_detections(_violence(0.96), None, weapon=_weapon(0.8))
    assert out.category == "violence" and detection_action(out) == "block"


def test_adult_block_beats_weapon():
    out = combine_detections(_violence(0.1), _adult(0.85), weapon=_weapon(0.95))
    assert out.category == "adult_content" and detection_action(out) == "block"


def test_adult_and_violence_rules_unchanged_with_weapon_present():
    assert combine_detections(_violence(0.95), _adult(0.85), weapon=_weapon(0.1)).category == "violence"
    assert combine_detections(_violence(0.86), _adult(0.97), weapon=_weapon(0.9)).category == "adult_content"


# ---------------------------------------------------------------------------
# Payload + Function 2
# ---------------------------------------------------------------------------

def _weapon_payload(gun=0.93):
    det = combine_detections(_violence(0.1), None, weapon=_weapon(gun))
    return build_payload(_frame(), det, session_id="00000000-0000-0000-0000-000000000001",
                         model_version="violence-vit-screen-ft-v2")


def test_weapon_payload_schema_valid_violence_category_weapon():
    p = _weapon_payload()
    assert set(p) == {"session_id", "timestamp", "source_component", "content_type", "risk_category",
                      "confidence_score", "context_metadata"}              # no new top-level keys
    assert p["risk_category"] == "violence" and p["confidence_score"] == 0.93
    assert p["context_metadata"]["category"] == "weapon"
    assert p["context_metadata"]["model_version"] == "weapon-threat-rfdetr"
    validate_payload(p)


def test_violence_payload_when_both_fire_names_violence_model():
    det = combine_detections(_violence(0.7), None, weapon=_weapon(0.9))
    p = build_payload(_frame(), det, model_version="violence-vit-screen-ft-v2")
    assert p["context_metadata"]["category"] == "violence"
    assert p["context_metadata"]["model_version"] == "violence-vit-screen-ft-v2"


def test_weapon_only_payload_is_never_blocked():
    assert decide(_weapon_payload(0.99)) == "blur"
    assert decide(_weapon_payload(0.99), override="block") == "block"     # explicit override still wins
    violence = dict(_weapon_payload(0.99), context_metadata={"category": "violence"})
    assert decide(violence) == "block"                                     # same score, violence → block


class _Overlay:
    def __init__(self):
        self.calls = []

    def show_blur(self, image, caption, on_visible=None):
        self.calls.append("blur")

    def show_block(self, message, on_visible=None):
        self.calls.append("block")

    def hide(self):
        self.calls.append("hide")


def test_controller_blurs_weapon_keeps_frame_score_and_respects_dismissal():
    t = {"now": 0.0}
    overlay = _Overlay()
    c = ResponseController(overlay, clock=lambda: t["now"])
    p = _weapon_payload(0.95)
    assert c.on_payload(p, _frame()) == "blur" and overlay.calls == ["blur"]
    sent = c.sent_payload(p)
    assert sent["context_metadata"]["frame_score"] == 0.95 and sent["context_metadata"]["category"] == "weapon"
    assert set(sent) == set(p)
    c.on_dismiss()
    t["now"] = 1.0
    assert c.on_payload(_weapon_payload(0.99), _frame(1)) is None          # 0.99 ≥ 0.95 but weapon-only:
    assert overlay.calls == ["blur", "hide"]                               # no override of the dismissal


# ---------------------------------------------------------------------------
# Loop: whole screen only, same in-memory frame
# ---------------------------------------------------------------------------

class _ViolenceStub:
    threshold, model_version = config.THRESHOLD, "violence-vit-screen-ft-v2"

    def __init__(self, probs):
        self._probs, self.strategies = iter(probs), []

    def predict_regions(self, image, prev_image=None, strategy="full"):
        self.strategies.append(strategy)
        return _violence(next(self._probs))


def test_weapon_sees_the_whole_frame_even_in_strict_mode(no_weapon_model_load):
    w = no_weapon_model_load(p=0.8)
    frame = _frame(size=(1280, 800))
    v = _ViolenceStub([0.1])
    out = classify_frame(v, frame.image, None, "tiles", None, w)
    assert v.strategies == ["tiles"] and w.images == [frame.image] and out.category == "weapon"


def test_loop_emits_weapon_payload(no_weapon_model_load):
    w = no_weapon_model_load(p=0.75)
    payloads = []
    stats = run_monitoring_loop(_ViolenceStub([0.1, 0.1]), max_iterations=2,
                                capture_fn=lambda: _frame(), sleep_fn=lambda s: None,
                                on_payload=payloads.append, weapon_detector=w)
    assert stats["payloads"] == 2 and {p["context_metadata"]["category"] for p in payloads} == {"weapon"}
    for p in payloads:
        validate_payload(p)


# ---------------------------------------------------------------------------
# run_monitor.py --no-weapon / --weapon-threshold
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
                        seen.update(weapon=weapon_detector))
    monkeypatch.setattr(sys, "argv", ["run_monitor.py", "--once", "--no-adult", *extra_argv])
    run_monitor.main()
    return seen


def test_weapon_detection_on_by_default(monkeypatch, no_weapon_model_load):
    w = _run_monitor_once(monkeypatch, [])["weapon"]
    assert isinstance(w, no_weapon_model_load) and w.threshold == 0.70 and w.device == "cpu"


def test_no_weapon_flag_turns_it_off(monkeypatch, no_weapon_model_load):
    assert _run_monitor_once(monkeypatch, ["--no-weapon"])["weapon"] is None
    assert no_weapon_model_load.instances == []


def test_weapon_threshold_flag(monkeypatch):
    assert _run_monitor_once(monkeypatch, ["--weapon-threshold", "0.8"])["weapon"].threshold == 0.8


def test_weapon_model_load_failure_exits_with_hint(monkeypatch):
    def bad(*a, **k):
        raise ValueError("SHA-256 mismatch")
    monkeypatch.setattr(wd, "WeaponDetector", bad)
    with pytest.raises(SystemExit, match="--no-weapon"):
        _run_monitor_once(monkeypatch, [])


# ---------------------------------------------------------------------------
# Dashboard helpers
# ---------------------------------------------------------------------------

def test_process_frame_records_gun_score(no_weapon_model_load):
    from component1_screen_monitoring.src.component1 import IncidentTracker
    from component1_screen_monitoring.src.dashboard_state import ReadingHistory, process_frame

    reading, _, _ = process_frame(_ViolenceStub([0.1]), lambda: _frame(), IncidentTracker(), "full",
                                  weapon_detector=no_weapon_model_load(p=0.9))
    assert reading.p_gun == 0.9 and reading.category == "weapon" and reading.payload is not None
    h = ReadingHistory()
    h.add(reading)
    row = h.chart_rows(0.5, None, 0.7)[0]
    assert row["p_gun"] == 0.9 and row["weapon_threshold"] == 0.7 and "p_nsfw" not in row


def test_requirements_list_rfdetr_but_not_ultralytics():
    lines = [ln.split("#", 1)[0].strip() for ln in
             (config.COMPONENT_ROOT / "requirements.txt").read_text().splitlines()]
    pkgs = {ln.split("=")[0].split(">")[0].split("<")[0] for ln in lines if ln}
    assert "rfdetr" in pkgs and "ultralytics" not in pkgs
