"""
Shared fixtures for Component 1 tests.

Adult detection is ON by default, so any test that drives run_monitor.main()
would otherwise load — and download — the real Falconsai/nsfw_image_detection
model. This autouse fixture replaces AdultContentDetector with a fake for every
test; tests of the real class (test_adult_detector.py) build it from a tiny
local model instead and never touch the network.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


class FakeAdultDetector:
    """Stands in for AdultContentDetector: P(nsfw) = *p* for every frame."""

    model_id = "fake/nsfw_image_detection"
    model_version = "nsfw_image_detection"
    instances: list = []

    def __init__(self, model_id=None, threshold=0.80, device=None, p=0.0):
        self.threshold, self.device, self.p = threshold, device or "cpu", p
        FakeAdultDetector.instances.append(self)

    def predict(self, image):
        from component1_screen_monitoring.src.detector import Detection

        flagged = self.p >= self.threshold
        return Detection(category="adult_content" if flagged else "safe", confidence=self.p,
                         flagged=flagged, inference_ms=5.0, model_version=self.model_version)


@pytest.fixture(autouse=True)
def no_adult_model_download(monkeypatch):
    from component1_screen_monitoring.src import adult_detector

    FakeAdultDetector.instances = []
    monkeypatch.setattr(adult_detector, "AdultContentDetector", FakeAdultDetector)
    yield FakeAdultDetector
