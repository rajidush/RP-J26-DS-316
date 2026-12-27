"""
weapon_detector.py — Weapon (gun) detector for Component 1 (Screen Monitoring).

The third model, run alongside ViolenceDetector (and AdultContentDetector) on the SAME
in-memory screenshot — see component1.combine_detections. It is the pretrained RF-DETR
Nano Subh775/Threat-Detection-RFDETR (MIT licence; package ``rfdetr``, Apache-2.0); no
fine-tuning of ours. Only the GUN class is used (model-card class id 1 — the class_names
list saved in the checkpoint is offset by one), on the WHOLE screen only, even in strict
mode. Its score is the highest gun-box confidence, 0..1.

Rule (config): flag when gun ≥ WEAPON_GUN_THRESHOLD (0.70). A weapon-only frame is always
blurred, never blocked; when the violence model also fires, the stronger response wins.

Safe loading
------------
The weights file (``config.WEAPON_MODEL_DIR / config.WEAPON_MODEL_FILE``, not in git) is
checked against ``config.WEAPON_MODEL_SHA256`` BEFORE it is opened, then loaded with
``torch.load(weights_only=True)`` allowing ONLY ``argparse.Namespace`` (the saved training
args). No pickle fallback. Download it once with ``python component1_screen_monitoring/setup_models.py``
(pinned to config.WEAPON_MODEL_REVISION, SHA-256 checked) →
component1_screen_monitoring/models/weapon-threat-rfdetr/checkpoint_best_total.pth

CLI
---
    python component1_screen_monitoring/src/weapon_detector.py path/to/image.png
"""
from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path
from typing import Any

try:
    from .config import (WEAPON_GUN_CLASS_ID, WEAPON_GUN_THRESHOLD, WEAPON_MODEL_DIR,
                         WEAPON_MODEL_FILE, WEAPON_MODEL_SHA256, WEAPON_MODEL_SOURCE)
    from .detector import Detection, _pick_device
except ImportError:
    from config import (WEAPON_GUN_CLASS_ID, WEAPON_GUN_THRESHOLD, WEAPON_MODEL_DIR,
                        WEAPON_MODEL_FILE, WEAPON_MODEL_SHA256, WEAPON_MODEL_SOURCE)
    from detector import Detection, _pick_device

#: Detection.category when the gun class fires; also context_metadata.category.
WEAPON_CATEGORY = "weapon"
#: RF-DETR class ids per the model card: 1 Gun, 2 Explosive, 3 Grenade, 4 Knife.
NUM_CLASSES = 4
#: Gun boxes below this are dropped inside the model call (the threshold is applied after).
SCORE_FLOOR = 0.05
#: The only state-dict key the checkpoint may lack (a keypoint buffer of newer rfdetr).
ALLOWED_MISSING_KEYS = {"_kp_active_mask"}


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def load_checkpoint(path: Path, expected_sha256: str = WEAPON_MODEL_SHA256) -> dict:
    """
    SHA-256 check, then ``torch.load(weights_only=True)`` with only argparse.Namespace
    allowed. Raises FileNotFoundError / ValueError (hash mismatch) before unpickling anything.
    """
    import torch

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"weapon model weights not found: {path}\nRun `python component1_screen_monitoring/setup_models.py` "
            f"(downloads {WEAPON_MODEL_FILE} from https://huggingface.co/{WEAPON_MODEL_SOURCE}), "
            "or run with --no-weapon.")
    digest = sha256_of(path)
    if digest != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {path.name}: {digest} != expected {expected_sha256} "
                         "— refusing to load it.")
    with torch.serialization.safe_globals([argparse.Namespace]):
        return torch.load(path, map_location="cpu", weights_only=True)


class WeaponDetector:
    """Wraps the RF-DETR Nano threat detector; reports the GUN class only. Load once."""

    def __init__(
        self,
        weights: str | Path = WEAPON_MODEL_DIR / WEAPON_MODEL_FILE,
        threshold: float = WEAPON_GUN_THRESHOLD,
        device: str | None = None,
        expected_sha256: str = WEAPON_MODEL_SHA256,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        ckpt = load_checkpoint(Path(weights), expected_sha256)

        from rfdetr import RFDETRNano

        self.threshold = threshold
        self.weights = Path(weights)
        self.model_version = Path(weights).parent.name        # "weapon-threat-rfdetr", reported in payloads
        self.device = _pick_device(device)
        self.resolution = int(vars(ckpt["args"])["resolution"])
        self.model = RFDETRNano(pretrain_weights=None, num_classes=NUM_CLASSES,
                                resolution=self.resolution, device=self.device)
        net = self.model.model.model
        missing, unexpected = net.load_state_dict(ckpt["model"], strict=False)
        if unexpected or set(missing) - ALLOWED_MISSING_KEYS:
            raise RuntimeError(f"weapon checkpoint does not match RF-DETR Nano: "
                               f"missing {missing}, unexpected {unexpected}")
        self.parameters = sum(p.numel() for p in net.parameters())

    def score(self, image: Any) -> tuple[float, float]:
        """(highest gun-box confidence, ms) for one PIL image — the whole screen."""
        t0 = time.perf_counter()
        dets = self.model.predict(image.convert("RGB"), threshold=SCORE_FLOOR)
        gun = max((float(c) for k, c in zip(dets.class_id.tolist(), dets.confidence.tolist())
                   if int(k) == WEAPON_GUN_CLASS_ID), default=0.0)
        return gun, (time.perf_counter() - t0) * 1000

    def predict(self, image: Any) -> Detection:
        """Classify the whole frame. ``confidence`` is the gun score."""
        gun, ms = self.score(image)
        flagged = gun >= self.threshold
        return Detection(category=WEAPON_CATEGORY if flagged else "safe", confidence=round(gun, 4),
                         flagged=flagged, inference_ms=round(ms, 1), model_version=self.model_version)


def main() -> None:
    ap = argparse.ArgumentParser(description="Component 1 weapon (gun) detector")
    ap.add_argument("image", help="image file to classify")
    ap.add_argument("--threshold", type=float, default=WEAPON_GUN_THRESHOLD)
    ap.add_argument("--device", default=None, help="cpu / mps / cuda (default: auto)")
    args = ap.parse_args()

    from PIL import Image

    det = WeaponDetector(threshold=args.threshold, device=args.device)
    print(det.predict(Image.open(args.image)))


if __name__ == "__main__":
    main()
