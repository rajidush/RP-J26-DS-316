"""
Component 1 (Screen Monitoring) — owned by IT23377844.

Turns screen frames into TriggerPayloads that match
docs/interface-contracts/comp1_to_comp3.schema.json exactly. Component 3 only
depends on that schema, so it needs no changes.

Two modes
---------
* Mock — ``simulate_screen_capture()`` returns a fixed payload from
  mock_inputs/sample_trigger.json (no model, no screen access).
* Real — ``capture_and_classify()`` (one frame) and ``run_monitoring_loop()``
  (continuous) capture the screen, run the fine-tuned ViolenceDetector and —
  unless turned off — the AdultContentDetector on the SAME in-memory frame,
  and emit a schema-validated payload for every flagged frame.

Two detectors
-------------
``combine_detections()`` merges the two results into one Detection: the one
whose response is stronger wins (block > blur; on a tie, the higher score).
Violence: blur at ≥ config.THRESHOLD, block at ≥ config.BLOCK_THRESHOLD.
Adult content: block at ≥ config.ADULT_BLOCK_THRESHOLD (no blur tier). With
adult detection off — or not flagged — the violence result passes through
unchanged, so violence behaves exactly as before. One payload per frame.

A frame that is not flagged produces NO payload: the schema describes a
risk trigger and has no "safe" category. Raw frames are never written to
disk or included in a payload. ``context_metadata.model_version`` names the
checkpoint that made the decision (e.g. "violence-vit-screen-ft-v2"); the
schema allows extra context_metadata keys, so Component 3 is unaffected.

``context_metadata.category`` is ``"violence"`` or ``"adult_content"`` — which
model triggered. Adult payloads carry ``risk_category: "explicit_visual"``
(already in the schema enum, always blocked by Function 2). It lives in
context_metadata, not at the top level, because Component 3 builds its
TriggerPayload dataclass with ``TriggerPayload(**payload)``.
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import is_dataclass, replace
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

try:
    from .config import (BLOCK_THRESHOLD, CAPTURE_INTERVAL_S, MODEL_VERSION,  # as package
                         REGION_STRATEGY, SCHEMA_PATH)
    from .regions import motion_reference
except ImportError:
    from config import (BLOCK_THRESHOLD, CAPTURE_INTERVAL_S, MODEL_VERSION,   # from src/
                        REGION_STRATEGY, SCHEMA_PATH)
    from regions import motion_reference

log = logging.getLogger(__name__)

MOCK_INPUTS = Path(__file__).resolve().parents[1] / "mock_inputs"

SOURCE_COMPONENT = "component1_screen_monitoring"
CONTENT_TYPE = "image"

#: Detector category → schema risk_category. The detector category itself is
#: sent as context_metadata.category.
_RISK_CATEGORY = {"violence": "violence", "adult_content": "explicit_visual"}

#: Response severity, same order as response_policy.SEVERITY (not imported:
#: response_policy imports this module).
_SEVERITY = {"blur": 1, "block": 2}


# ---------------------------------------------------------------------------
# Mock mode
# ---------------------------------------------------------------------------

def simulate_screen_capture(mock_file: str = "sample_trigger.json") -> dict:
    with open(MOCK_INPUTS / mock_file) as f:
        payload = json.load(f)
    # fresh session id + timestamp each run, so integration demos don't collide
    payload["session_id"] = str(uuid.uuid4())
    payload["timestamp"] = datetime.now(timezone.utc).isoformat()
    return payload


# ---------------------------------------------------------------------------
# Payload building + validation
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _validator():
    from jsonschema import Draft7Validator

    with open(SCHEMA_PATH) as f:
        schema = json.load(f)
    Draft7Validator.check_schema(schema)
    # FORMAT_CHECKER makes "format": "date-time" an actual check
    # (needs rfc3339-validator installed; otherwise it is silently skipped).
    return Draft7Validator(schema, format_checker=Draft7Validator.FORMAT_CHECKER)


def validate_payload(payload: dict) -> dict:
    """
    Validate *payload* against comp1_to_comp3.schema.json.

    Returns the payload unchanged; raises ``jsonschema.ValidationError`` if invalid.
    """
    _validator().validate(payload)
    return payload


def build_payload(
    frame: Any,
    detection: Any,
    session_id: str | None = None,
    duration_visible_ms: int = 0,
    model_version: str | None = None,
) -> dict | None:
    """
    Build a schema-valid TriggerPayload from a ``capture.RawFrame`` and a
    ``detector.Detection``. Returns ``None`` if the frame is not flagged.

    *model_version* defaults to config.MODEL_VERSION; callers that hold a
    detector pass ``detector.model_version`` so --model-dir is reported correctly.
    A detection that names its own ``model_version`` (the adult detector's) wins.
    ``context_metadata.category`` is the detector category ("violence" /
    "adult_content").
    """
    if not detection.flagged:
        return None

    payload = {
        "session_id": session_id or str(uuid.uuid4()),
        "timestamp": frame.timestamp,
        "source_component": SOURCE_COMPONENT,
        "content_type": CONTENT_TYPE,
        "risk_category": _RISK_CATEGORY.get(detection.category, "unknown_flagged"),
        "confidence_score": float(detection.confidence),
        "context_metadata": {"duration_visible_ms": int(duration_visible_ms),
                             "model_version": (getattr(detection, "model_version", None)
                                               or model_version or MODEL_VERSION),
                             "category": detection.category},
    }
    return validate_payload(payload)


def detection_action(detection: Any, block_threshold: float = BLOCK_THRESHOLD) -> str | None:
    """
    The response a flagged detection gets: "block" / "blur", or ``None`` if not flagged.
    Mirrors response_policy.decide(): adult content is always blocked (its
    threshold IS the block threshold); violence blocks at ≥ *block_threshold*.
    """
    if not detection.flagged:
        return None
    if detection.category == "adult_content":
        return "block"
    return "block" if detection.confidence >= block_threshold else "blur"


def _with(detection: Any, **changes) -> Any:
    """Copy of a Detection (or a test's SimpleNamespace) with *changes* applied."""
    if is_dataclass(detection):
        return replace(detection, **changes)
    return SimpleNamespace(**{**vars(detection), **changes})


def combine_detections(violence: Any, adult: Any | None = None,
                       block_threshold: float = BLOCK_THRESHOLD) -> Any:
    """
    Merge the violence and adult results for ONE frame into one Detection.

    * ``adult is None`` (adult detection off) → *violence*, unchanged.
    * Neither flagged → the violence result (category "safe").
    * One flagged → that one.
    * Both flagged → the stronger response (block > blur); on a tie the higher
      score, and violence if the scores are equal too.

    The result carries ``scores = {"violence": p, "adult_content": p}`` and
    ``inference_ms`` = both models' time together.
    """
    if adult is None:
        return violence
    flagged = [d for d in (violence, adult) if d.flagged]
    winner = (max(flagged, key=lambda d: (_SEVERITY[detection_action(d, block_threshold)],
                                          d.confidence))
              if flagged else violence)
    return _with(winner,
                 scores={"violence": violence.confidence, "adult_content": adult.confidence},
                 inference_ms=round(violence.inference_ms + adult.inference_ms, 1))


def classify_frame(detector: Any, image: Any, prev_image: Any | None, strategy: str,
                   adult_detector: Any | None = None) -> Any:
    """
    Run the violence detector (region *strategy*) and, if given, the adult
    detector (whole frame) on the same in-memory image; return the combined Detection.
    """
    violence = detector.predict_regions(image, prev_image, strategy)
    adult = adult_detector.predict(image) if adult_detector is not None else None
    return combine_detections(violence, adult)


def _scores_text(detection: Any) -> str:
    scores = getattr(detection, "scores", None)
    if not scores:
        return f"p_violent={detection.confidence:.4f}"
    return f"p_violent={scores['violence']:.4f} p_nsfw={scores['adult_content']:.4f}"


class IncidentTracker:
    """
    Groups consecutive flagged frames into one incident.

    Every payload in an incident shares a ``session_id``;
    ``duration_visible_ms`` is the time since the incident's first flagged
    frame. A frame that is not flagged ends the incident.
    """

    def __init__(self) -> None:
        self.session_id: str | None = None
        self._started: datetime | None = None

    def update(self, frame: Any, flagged: bool) -> tuple[str, int] | None:
        if not flagged:
            self.session_id = self._started = None
            return None
        ts = datetime.fromisoformat(frame.timestamp)
        if self.session_id is None:
            self.session_id, self._started = str(uuid.uuid4()), ts
        return self.session_id, int((ts - self._started).total_seconds() * 1000)


# ---------------------------------------------------------------------------
# Real mode
# ---------------------------------------------------------------------------

def _default_capture():
    try:
        from .capture import capture_frame
    except ImportError:
        from capture import capture_frame
    return capture_frame(monitor_index=1)


def capture_and_classify(
    detector: Any,
    capture_fn: Callable[[], Any] | None = None,
    strategy: str = REGION_STRATEGY,
    adult_detector: Any | None = None,
) -> dict | None:
    """
    Capture one real frame, classify it, and return a payload (or ``None`` if not flagged).

    A single frame has no previous frame, so the "motion" region is skipped.
    *adult_detector* (optional) also runs on the same frame — see combine_detections.
    """
    frame = (capture_fn or _default_capture)()
    detection = classify_frame(detector, frame.image, None, strategy, adult_detector)
    log.info("frame %s → %s (%s, violence region %s, %d crops, %.0f ms)", frame.frame_reference,
             detection.category, _scores_text(detection), detection.region, detection.n_crops,
             detection.inference_ms)
    return build_payload(frame, detection, model_version=getattr(detector, "model_version", None))


def run_monitoring_loop(
    detector: Any,
    interval: float = CAPTURE_INTERVAL_S,
    max_iterations: int | None = None,
    on_payload: Callable[[dict], None] | None = None,
    capture_fn: Callable[[], Any] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    strategy: str = REGION_STRATEGY,
    on_result: Callable[[Any, Any, dict | None], None] | None = None,
    should_stop: Callable[[], bool] = lambda: False,
    frame_gate: Callable[[], bool] | None = None,
    adult_detector: Any | None = None,
) -> dict:
    """
    Sample the screen every *interval* seconds and emit a payload per flagged frame.

    Each frame is classified with ``detector.predict_regions`` (*strategy*).
    Only the latest frame plus a small grayscale copy of the previous one (for
    motion) are held in memory, and nothing is saved to disk.
    Not-flagged frames are logged at DEBUG. Ctrl+C stops the loop cleanly.

    Parameters
    ----------
    detector : object with ``predict(image) -> Detection`` (e.g. ViolenceDetector)
    interval : seconds between samples (default: config.CAPTURE_INTERVAL_S)
    max_iterations : stop after this many frames; ``None`` runs until Ctrl+C
    on_payload : called with each validated payload (default: log it)
    capture_fn, sleep_fn : injectable for tests
    strategy : region strategy (default: config.REGION_STRATEGY)
    on_result : optional ``on_result(frame, detection, payload_or_None)`` called for
        EVERY frame, after on_payload — used by Function 2 (overlay) to count safe
        frames and blur the frame locally. The downstream payload never contains
        the image.
    should_stop : polled every iteration; return True to end the loop (e.g. GUI closed)
    frame_gate : optional; called before each capture — False skips the iteration
        entirely (no capture, no classification; counted in "skipped"). Used by
        Function 2's "pause" fallback while an un-excludable overlay is visible.
    adult_detector : optional AdultContentDetector, run on the same in-memory
        frame; ``None`` = violence only (run_monitor.py --no-adult)

    Returns
    -------
    dict
        ``{"frames": n, "payloads": n, "errors": n, "skipped": n}``
    """
    capture_fn = capture_fn or _default_capture
    on_payload = on_payload or (lambda p: log.info("payload %s", json.dumps(p)))
    tracker = IncidentTracker()
    stats = {"frames": 0, "payloads": 0, "errors": 0, "skipped": 0}
    prev = None                                   # small grayscale copy of the last frame

    log.info("monitoring started — interval=%ss, max_iterations=%s, threshold=%s, strategy=%s, "
             "adult detection=%s", interval, max_iterations, getattr(detector, "threshold", "?"),
             strategy, "off" if adult_detector is None
             else f"on (block at {getattr(adult_detector, 'threshold', '?')})")
    try:
        while (max_iterations is None or stats["frames"] < max_iterations) and not should_stop():
            t0 = time.monotonic()
            if frame_gate is not None and not frame_gate():
                stats["skipped"] += 1
                sleep_fn(interval)
                continue
            try:
                frame = capture_fn()                  # replaces the previous frame
                detection = classify_frame(detector, frame.image, prev, strategy, adult_detector)
                prev = motion_reference(frame.image)
                incident = tracker.update(frame, detection.flagged)
                payload = None
                if incident:
                    payload = build_payload(frame, detection, *incident,
                                            model_version=getattr(detector, "model_version", None))
                    on_payload(payload)
                    stats["payloads"] += 1
                else:
                    log.debug("frame %s not flagged (%s, violence region %s, %d crops, %.0f ms)",
                              frame.frame_reference, _scores_text(detection), detection.region,
                              detection.n_crops, detection.inference_ms)
                if on_result is not None:
                    on_result(frame, detection, payload)
            except Exception:
                stats["errors"] += 1
                log.exception("frame %d failed", stats["frames"] + 1)
            stats["frames"] += 1

            if max_iterations is not None and stats["frames"] >= max_iterations:
                break
            sleep_fn(max(0.0, interval - (time.monotonic() - t0)))
    except KeyboardInterrupt:
        log.info("interrupted by user")

    log.info("monitoring stopped — %(frames)d frames, %(payloads)d payloads, "
             "%(errors)d errors, %(skipped)d skipped", stats)
    return stats
