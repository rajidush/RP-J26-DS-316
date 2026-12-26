"""
The fine-tuned assessor arm (ticket pp2-validation/14, spec stories 27, 28): DistilRoBERTa-base with one head per
codebook part, trained by finetuned_arm.py on GoEmotions and the owner's train/dev reply labels (owner, 26 Dec 2026),
run here on onnxruntime (CPU). It reads the educator line each reply answered paired with the reply, and each part
is its head's top label, with the head's top two labels and probabilities as evidence. The session label is the
shared derivation (ADR 0006) and the plan the shared check (plan_check.assess_plan), as for every arm.

The model folder (models/finetuned_arm/, gitignored) holds model_quantized.onnx (int8), model.onnx (fp32),
tokenizer.json, labels.json and training.json, as notebooks/finetuned_arm_colab.ipynb writes them.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Sequence

from .assessor import ReplyAssessment, SessionAssessment, derive_emotional_state
from .codebook import DISTRESS_SEVERITIES, DISTRESS_SEVERITY, EXPRESSED_EMOTION, EXPRESSED_EMOTIONS, STANCE, STANCES
from .plan_check import assess_plan

if TYPE_CHECKING:
    from .fsm_controller import Turn

# The heads, in the model's output order, each over its part's codebook values in codebook order.
PART_LABELS = {EXPRESSED_EMOTION: EXPRESSED_EMOTIONS, DISTRESS_SEVERITY: DISTRESS_SEVERITIES, STANCE: STANCES}
MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "finetuned_arm"
MODEL_FILE = "model_quantized.onnx"
EVIDENCE_LABELS = 2   # the head's top labels given as evidence

Scores = dict[str, dict[str, float]]


def softmax(logits: Sequence[float]) -> list[float]:
    top = max(logits)
    exps = [math.exp(x - top) for x in logits]
    return [e / sum(exps) for e in exps]


class FineTunedOnnx:
    """(educator line, reply) -> {part: {label: probability}} on onnxruntime. Loaded on first use."""

    def __init__(self, folder: Path = MODEL_DIR, model_file: str = MODEL_FILE):
        self.folder, self.model_file = Path(folder), model_file
        self._session = self._tokenizer = None

    def _load(self):
        import onnxruntime   # optional dependency: only the model arms need it
        from tokenizers import Tokenizer
        if not (self.folder / self.model_file).exists():
            raise FileNotFoundError(f"{self.folder / self.model_file} not found: train the arm with "
                                    "notebooks/finetuned_arm_colab.ipynb and unzip its model folder there")
        labels = json.loads((self.folder / "labels.json").read_text(encoding="utf-8"))
        if labels["parts"] != {part: list(values) for part, values in PART_LABELS.items()}:
            raise ValueError(f"{self.folder / 'labels.json'}: the heads' labels differ from the codebook's")
        self._tokenizer = Tokenizer.from_file(str(self.folder / "tokenizer.json"))
        self._tokenizer.no_padding()
        self._tokenizer.enable_truncation(max_length=labels["max_length"])
        self._session = onnxruntime.InferenceSession(str(self.folder / self.model_file),
                                                     providers=["CPUExecutionProvider"])

    def __call__(self, previous_line: str, reply: str) -> Scores:
        if self._session is None:
            self._load()
        import numpy as np
        encoding = self._tokenizer.encode(previous_line or "", reply or "")
        heads = self._session.run(list(PART_LABELS), {
            "input_ids": np.array([encoding.ids], dtype=np.int64),
            "attention_mask": np.array([encoding.attention_mask], dtype=np.int64)})
        return {part: dict(zip(labels, softmax([float(x) for x in head[0]])))
                for (part, labels), head in zip(PART_LABELS.items(), heads)}


class FineTunedAssessor:
    """The fine-tuned arm. `predict` ((educator line, reply) -> scores per part) is injected; tests pass a fake,
    and the default loads the ONNX model on first use."""

    def __init__(self, predict: Callable[[str, str], Scores] | None = None):
        self.predict = predict or FineTunedOnnx()

    def _label(self, previous_line: str, reply: str) -> ReplyAssessment:
        labels, evidence = {}, {}
        for part, scores in self.predict(previous_line, reply).items():
            ranked = sorted(scores.items(), key=lambda kv: -kv[1])
            labels[part] = ranked[0][0]
            evidence[part] = [f"fine-tuned {label} {p:.2f}" for label, p in ranked[:EVIDENCE_LABELS]]
        return ReplyAssessment(reply, labels, evidence)

    def assess(self, turns: Sequence[Turn]) -> SessionAssessment:
        replies = [self._label(t.system_text, t.child_response) for t in turns if t.child_response is not None]
        return SessionAssessment(replies=replies, emotional_state=derive_emotional_state(replies),
                                 plan=assess_plan(turns, replies))
