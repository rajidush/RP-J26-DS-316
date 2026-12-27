"""
adult_detector.py — Adult (18+) content detector for Component 1 (Screen Monitoring).

The second model, run alongside ViolenceDetector on the SAME in-memory
screenshot (see component1.combine_detections). Loads the pretrained Hugging
Face model Falconsai/nsfw_image_detection (config.ADULT_MODEL_ID) with
AutoImageProcessor + AutoModelForImageClassification. No fine-tuning of ours.

The weights (~340 MB) are downloaded to the Hugging Face cache on first use
(~/.cache/huggingface/hub); later runs load from the cache. A local folder
holding config.json works too.

Label names are read from ``model.config.id2label`` (not hard-coded); the
score is P("nsfw"), 0..1. A frame is flagged — and blocked, there is no blur
tier — at ``config.ADULT_BLOCK_THRESHOLD`` (0.50).

Requires transformers<5 (same as the violence checkpoint).

CLI
---
    python component1_screen_monitoring/src/adult_detector.py path/to/image.png
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

try:
    from .config import ADULT_BLOCK_THRESHOLD, ADULT_MODEL_ID, ADULT_MODEL_REVISION
    from .detector import Detection, _pick_device
except ImportError:
    from config import ADULT_BLOCK_THRESHOLD, ADULT_MODEL_ID, ADULT_MODEL_REVISION
    from detector import Detection, _pick_device

#: Detection.category when the frame is flagged; also context_metadata.category.
ADULT_CATEGORY = "adult_content"

#: Label (lower-case) whose probability is the score.
NSFW_LABEL = "nsfw"


class AdultContentDetector:
    """Wraps the pretrained NSFW classifier. Load once, call predict() per frame."""

    def __init__(
        self,
        model_id: str | Path = ADULT_MODEL_ID,
        threshold: float = ADULT_BLOCK_THRESHOLD,
        device: str | None = None,
    ) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")

        self.threshold = threshold
        self.model_id = str(model_id)
        self.model_version = Path(self.model_id).name     # "nsfw_image_detection", reported in payloads
        self.device = _pick_device(device)
        # The default Hub model is loaded at its pinned commit (config.ADULT_MODEL_REVISION);
        # a local folder or another model id is loaded as given.
        revision = ADULT_MODEL_REVISION if self.model_id == ADULT_MODEL_ID else None
        self.processor = AutoImageProcessor.from_pretrained(model_id, revision=revision)
        self.model = (AutoModelForImageClassification.from_pretrained(model_id, revision=revision)
                      .to(self.device).eval())

        id2label = {int(i): str(name).lower() for i, name in self.model.config.id2label.items()}
        matches = [i for i, name in id2label.items() if name == NSFW_LABEL]
        if not matches:
            raise ValueError(f"Model labels {id2label} have no '{NSFW_LABEL}' class")
        self.nsfw_idx = matches[0]
        self.labels = id2label
        self._torch = torch

    def score(self, image: Any) -> tuple[float, float]:
        """(P(nsfw), ms) for one PIL image (any mode/size)."""
        torch = self._torch
        t0 = time.perf_counter()
        inputs = self.processor(images=image.convert("RGB"), return_tensors="pt").to(self.device)
        with torch.inference_mode():
            probs = self.model(**inputs).logits.float().softmax(-1)[0]
        p_nsfw = float(probs[self.nsfw_idx].cpu())
        if self.device == "cuda":
            torch.cuda.synchronize()
        return p_nsfw, (time.perf_counter() - t0) * 1000

    def predict(self, image: Any) -> Detection:
        """Classify the whole frame. ``confidence`` is P(nsfw)."""
        p_nsfw, ms = self.score(image)
        flagged = p_nsfw >= self.threshold
        return Detection(
            category=ADULT_CATEGORY if flagged else "safe",
            confidence=round(p_nsfw, 4),
            flagged=flagged,
            inference_ms=round(ms, 1),
            model_version=self.model_version,
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Component 1 adult content detector")
    ap.add_argument("image", help="image file to classify")
    ap.add_argument("--model-id", default=ADULT_MODEL_ID)
    ap.add_argument("--threshold", type=float, default=ADULT_BLOCK_THRESHOLD)
    ap.add_argument("--device", default=None, help="cpu / mps / cuda (default: auto)")
    args = ap.parse_args()

    from PIL import Image

    det = AdultContentDetector(args.model_id, threshold=args.threshold, device=args.device)
    print(det.predict(Image.open(args.image)))


if __name__ == "__main__":
    main()
