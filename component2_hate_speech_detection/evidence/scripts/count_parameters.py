"""Count the parameters and output classes of every model C2 runs, from the model files themselves.

    python -m component2_hate_speech_detection.evidence.scripts.count_parameters

Needs `onnx` and the exported models (see "How to run" in the component README).
Writes `evidence/01_what_was_built/model_parameters.json`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import onnx

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "evidence" / "01_what_was_built" / "model_parameters.json"
FLOATS = (onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16, onnx.TensorProto.DOUBLE)


def parameters(path: Path) -> int:
    """Weights stored in the graph. The OCR exports keep them in Constant nodes, the others as initializers."""
    graph = onnx.load(str(path)).graph
    weights = [t for t in graph.initializer if t.data_type in FLOATS]
    if not weights:
        weights = [a.t for n in graph.node if n.op_type == "Constant" for a in n.attribute
                   if a.name == "value" and a.t.data_type in FLOATS]
    return sum(math.prod(t.dims) for t in weights)


def megabytes(path: Path) -> float:
    return round(path.stat().st_size / 2 ** 20, 1)


def main() -> None:
    report = {}
    for folder in sorted((ROOT / "models" / "onnx").iterdir()):
        config = folder / "config.json"
        labels = json.loads(config.read_text(encoding="utf-8"))["id2label"] if config.exists() else {"0": "hateful (one score)"}
        report[folder.name] = {
            # Counted on the full-precision export: INT8 stores the same weights in 8 bits.
            "parameters": parameters(folder / "model.onnx"),
            "outputs": list(labels.values()),
            "shipped_int8_mb": megabytes(folder / "model.int8.onnx"),
        }
    import rapidocr

    ocr = Path(rapidocr.__file__).parent / "models"
    for part in ("det", "rec"):
        path = ocr / f"PP-OCRv6_{part}_tiny.onnx"
        report[path.stem] = {"parameters": parameters(path), "outputs": None, "shipped_mb": megabytes(path)}
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, r in report.items():
        print(f"{name:45s} {r['parameters']:>12,}  {r['outputs'] or ''}")


if __name__ == "__main__":
    main()
