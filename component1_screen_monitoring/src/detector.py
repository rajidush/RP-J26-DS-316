"""
detector.py — Violence detector for Component 1 (Screen Monitoring).

Loads a fine-tuned ViT checkpoint (default: config.MODEL_DIR, the screen
fine-tune violence-vit-screen-ft-v2 from notebooks/finetune_violence.ipynb
section 15) and classifies a single frame (PIL image) as "violent" or "safe".

Checkpoints are NOT in git (≈330 MB). Download V2 (with the other live models) by running
``python component1_screen_monitoring/setup_models.py`` — from the public Hugging Face repo
j26-ds-316/violence-vit-screen-ft-v2, pinned and SHA-256 checked — so that config.json sits in:

    component1_screen_monitoring/models/violence-vit-screen-ft-v2/

(V1, for comparisons, is only on Google Drive: pp1_component1/checkpoints/violence-vit-screen-ft-v1/.)

Requires transformers<5 (the checkpoint was saved with 4.57).

CLI
---
    python src/detector.py path/to/image.png      # classify one image
    python src/detector.py --benchmark 20         # capture + classify 20 live frames, report latency

predict() classifies one image as-is. predict_regions() classifies several
crops of a screen frame (tiles and/or the moving region, see regions.py) in
one batched forward pass and reports the highest-scoring crop.
"""
from __future__ import annotations

import argparse
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from .config import MODEL_DIR, MODEL_DOWNLOAD_HINT, REGION_STRATEGY, THRESHOLD, model_version
    from .regions import region_boxes
except ImportError:
    from config import MODEL_DIR, MODEL_DOWNLOAD_HINT, REGION_STRATEGY, THRESHOLD, model_version
    from regions import region_boxes

DEFAULT_MODEL_DIR = MODEL_DIR


@dataclass
class Detection:
    """Result of classifying one frame."""

    category: str          # "violence" / "adult_content" / "weapon" if flagged, else "safe"
    confidence: float      # probability of the detector's harmful class, 0..1
    flagged: bool          # confidence >= threshold
    inference_ms: float    # model time for this frame (preprocess + forward)
    region: str = "full"                                # crop that scored highest
    region_box: tuple[int, int, int, int] | None = None # its (left, top, right, bottom)
    n_crops: int = 1                                    # crops classified for this frame
    #: Set by component1.combine_detections when the adult / weapon models also ran:
    #: {"violence": p_violent, "adult_content": p_nsfw, "weapon": p_gun} (models that
    #: ran), and the model that decided.
    scores: dict[str, float] | None = None
    model_version: str | None = None


def _pick_device(requested: str | None = None) -> str:
    import torch

    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"            # Apple-silicon GPU
    return "cpu"


class ViolenceDetector:
    """Wraps the fine-tuned ViT. Load once, call predict() per frame."""

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_MODEL_DIR,
        threshold: float = THRESHOLD,
        device: str | None = None,
    ) -> None:
        import torch
        from transformers import ViTForImageClassification, ViTImageProcessor

        model_dir = Path(model_dir)
        if not (model_dir / "config.json").exists():
            raise FileNotFoundError(
                f"No model found at {model_dir} (config.json is missing). For the live model run "
                f"`python component1_screen_monitoring/setup_models.py`; otherwise download the "
                f"'{model_dir.name}' folder from {MODEL_DOWNLOAD_HINT.format(name=model_dir.name)}/ "
                f"(config.json, model.safetensors, preprocessor_config.json) into {model_dir}/."
            )
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")

        self.threshold = threshold
        self.model_version = model_version(model_dir)     # reported in payloads
        self.device = _pick_device(device)
        self.processor = ViTImageProcessor.from_pretrained(model_dir)
        self.model = ViTForImageClassification.from_pretrained(model_dir).to(self.device).eval()

        label2id = {k.lower(): v for k, v in self.model.config.label2id.items()}
        if "violent" not in label2id:
            raise ValueError(f"Checkpoint labels {label2id} have no 'violent' class")
        self.violent_idx = int(label2id["violent"])
        self._torch = torch

    def predict(self, image: Any) -> Detection:
        """Classify one PIL image (any mode/size)."""
        torch = self._torch
        t0 = time.perf_counter()
        inputs = self.processor(images=image.convert("RGB"), return_tensors="pt").to(self.device)
        with torch.inference_mode():
            probs = self.model(**inputs).logits.float().softmax(-1)[0]
        p_violent = float(probs[self.violent_idx].cpu())
        if self.device == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000

        flagged = p_violent >= self.threshold
        return Detection(
            category="violence" if flagged else "safe",
            confidence=round(p_violent, 4),
            flagged=flagged,
            inference_ms=round(ms, 1),
        )

    def predict_regions(
        self,
        image: Any,
        prev_image: Any | None = None,
        strategy: str = REGION_STRATEGY,
    ) -> Detection:
        """
        Classify several crops of a screen frame in ONE forward pass.

        Parameters
        ----------
        image : current frame (PIL image)
        prev_image : previous frame, or its ``regions.motion_reference()`` copy;
            needed for the "motion" region, ignored otherwise
        strategy : "full", "tiles", "motion" or "tiles+motion" (see regions.py)

        Returns
        -------
        Detection whose ``confidence`` is the MAX P(violent) over all crops,
        with ``region`` / ``region_box`` naming the crop that produced it.
        """
        torch = self._torch
        t0 = time.perf_counter()
        rgb = image.convert("RGB")
        boxes = region_boxes(rgb, prev_image, strategy)
        crops = [rgb.crop(box) for _, box in boxes]
        inputs = self.processor(images=crops, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            probs = self.model(**inputs).logits.float().softmax(-1)[:, self.violent_idx].cpu()
        if self.device == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000

        best = int(probs.argmax())
        p_violent = float(probs[best])
        flagged = p_violent >= self.threshold
        return Detection(
            category="violence" if flagged else "safe",
            confidence=round(p_violent, 4),
            flagged=flagged,
            inference_ms=round(ms, 1),
            region=boxes[best][0],
            region_box=boxes[best][1],
            n_crops=len(crops),
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _benchmark(detector: ViolenceDetector, n: int) -> None:
    try:
        from .capture import capture_frame          # run as module
    except ImportError:
        from capture import capture_frame           # run as script from src/

    detector.predict(capture_frame(monitor_index=1).image)   # warm-up
    cap_ms, inf_ms = [], []
    for _ in range(n):
        t0 = time.perf_counter()
        frame = capture_frame(monitor_index=1)
        cap_ms.append((time.perf_counter() - t0) * 1000)
        inf_ms.append(detector.predict(frame.image).inference_ms)

    total = [c + i for c, i in zip(cap_ms, inf_ms)]
    print(f"Device: {detector.device}   frames: {n}   frame size: {frame.metadata['width']}x{frame.metadata['height']}")
    for name, xs in [("capture", cap_ms), ("inference", inf_ms), ("total", total)]:
        print(f"  {name:<10} mean {statistics.mean(xs):7.1f} ms   median {statistics.median(xs):7.1f} ms   max {max(xs):7.1f} ms")


def main() -> None:
    ap = argparse.ArgumentParser(description="Component 1 violence detector")
    ap.add_argument("image", nargs="?", help="image file to classify")
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    ap.add_argument("--device", default=None, help="cpu / mps / cuda (default: auto)")
    ap.add_argument("--benchmark", type=int, metavar="N", help="capture + classify N live frames")
    args = ap.parse_args()

    det = ViolenceDetector(args.model_dir, threshold=args.threshold, device=args.device)
    if args.benchmark:
        _benchmark(det, args.benchmark)
    elif args.image:
        from PIL import Image
        print(det.predict(Image.open(args.image)))
    else:
        ap.error("give an image path or --benchmark N")


if __name__ == "__main__":
    main()
