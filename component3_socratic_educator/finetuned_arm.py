"""
finetuned_arm.py

The fine-tuned assessor arm (ticket pp2-validation/14; spec stories 27, 28, 44): DistilRoBERTa-base with three
heads, one per codebook part, trained on GoEmotions and the owner's train/dev reply labels, exported to ONNX for
src/finetuned_assessor.py. Owner, 26 Dec 2026: one encoder with three heads; DistilRoBERTa-base; the input is the
educator line the child answered paired with the reply.

    build-data  the training and validation rows. GoEmotions (Demszky et al., ACL 2020; Apache 2.0) teaches the
                expressed emotion only: a row is kept when all its labels fall in one Ekman group (the off-the-shelf
                arm's grouping). The owner's labels teach all three parts; a reply goes to train or validation by its
                scenario's role in the PP2 draw. Refused: any sheet but the owner's copy (rater and calibration labels
                never train the arm), a sheet that differs from its blank copy, and any owner session that shares a
                session, child or scenario with the classifier test pool.
    train       (Colab, GPU) fine-tune, choose the epoch on the owner's validation replies, export ONNX (fp32 and
                int8) with the tokenizer and the label orders, and write training.json (data, seeds, settings,
                runtime, validation results).

Run from component3_socratic_educator/:

    python finetuned_arm.py build-data --goemotions <dir with train.tsv, dev.tsv> --key <owner key.json> \\
        --sheet <owner's labelled csv> --out <dir>
    python finetuned_arm.py train --data <dir> --out <dir>      (notebooks/finetuned_arm_colab.ipynb)

The built rows hold the owner's labels, which stay out of git: keep --out outside the repository or under models/.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from inquire_finetune import (LABEL_PARTS, SKIP, _blank_sheets, _check_labelled, _label_value, _load_json, _read_sheet,
                              _refuse, _sha256, dump_jsonl, write_atomic)
from src.codebook import DISTRESS_SEVERITY, EXPRESSED_EMOTION, STANCE
from src.finetuned_assessor import PART_LABELS
from src.off_the_shelf_assessor import EKMAN_GROUP, GOEMOTIONS_LABELS

HERE = Path(__file__).resolve().parent
SIMULATED = HERE / "evidence" / "evaluate" / "simulated_children_2026-11-24"
REPO = HERE.parent
GOEMOTIONS_SPLITS = {"train": "train.tsv", "validation": "dev.tsv"}   # test.tsv is never used; the keys are the
                                                                       # PP2 draw's scenario roles too
DATA_FILES = ("train.jsonl", "validation.jsonl", "data_manifest.json")
MAX_LENGTH = 128          # tokens per (educator line, reply) pair; the replies are short
ONNX_OPSET = 17
EXPORT_PAIR = ("What was going on just before?", "i was scared")   # the example input traced at export
# Training settings (ticket 14, 26 Dec 2026), recorded in training.json. The owner's 145 training replies are
# repeated each epoch so their two heads get enough updates beside about 40k GoEmotions rows; the severity and
# stance losses are weighted by inverse class frequency in those replies, so the rare current_acute still counts.
BASE_MODEL = "distilbert/distilroberta-base"   # Apache 2.0 (owner, 26 Dec 2026)
TRAIN_SEED = 20261226
SETTINGS = {"epochs": 4, "learning_rate": 3e-5, "batch_size": 32, "weight_decay": 0.01, "warmup_share": 0.06,
            "head_dropout": 0.1, "owner_repeat": 20, "max_length": MAX_LENGTH}
SELECTION = ("the epoch with the highest mean macro-F1 over the three parts on the owner's validation replies "
             "(each part's macro over the labels its reference uses)")
MODEL_FILES = ("model.onnx", "model_quantized.onnx", "tokenizer.json", "labels.json", "training.json")


# ---------------------------------------------------------------- build-data
def goemotions_rows(path, split):
    """(rows, dropped): GoEmotions' text<TAB>label ids<TAB>comment id lines, each kept as its one Ekman group."""
    rows, dropped = [], 0
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        text, ids, comment_id = line.split("\t")[:3]
        groups = {EKMAN_GROUP[GOEMOTIONS_LABELS[int(i)]] for i in ids.split(",")}
        if len(groups) != 1:
            dropped += 1
            continue
        rows.append({"id": f"goemotions:{comment_id}", "source": "goemotions", "split": split, "educator_line": "",
                     "reply": text, EXPRESSED_EMOTION: groups.pop(), DISTRESS_SEVERITY: None, STANCE: None})
    return rows, dropped


def _owner_labels(key_path, sheet_path):
    """{item: {part: label or None}} from the owner's sheet, checked as ticket 09's label-score checks it."""
    key = _load_json(key_path)
    if key.get("sheet_kind") != "reply_labels" or key.get("evidence") or set(key.get("copies", {})) != {"owner"}:
        _refuse("only the owner's train/dev reply-label sheet trains the arm",
                [f"{Path(key_path).name}: copies {sorted(key.get('copies', {}))}, evidence {key.get('evidence')}",
                 "rater and calibration labels never train it (spec story 44)"], "build-data")
    blank = _blank_sheets(key, Path(key_path).parent, "build-data")["owner"]
    rows = _read_sheet(sheet_path, "build-data")
    problems = _check_labelled("owner", blank, rows)
    if problems:
        _refuse("the owner's sheet does not match its blank copy", problems, "build-data")
    labels = {r["item"].strip(): {p: _label_value(r.get(p)) for p in LABEL_PARTS} for r in rows}
    return key, {item: {p: None if v == SKIP else v for p, v in parts.items()} for item, parts in labels.items()}


def _load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _test_pool_overlap(sessions, test_sessions):
    """Owner sessions that share a session, child or scenario with the classifier test pool."""
    held = {field: {s.get(field) for s in test_sessions} for field in ("session_id", "child_id", "scenario_id")}
    return [f"{s['session_id']}: {field} {s.get(field)} is in the classifier test pool"
            for s in sessions for field, values in held.items() if s.get(field) in values]


def owner_rows(key, labels, sessions):
    """The owner's labelled replies, each with the educator line it answered and its split by scenario role."""
    by_id = {s["session_id"]: s for s in sessions}
    rows = []
    for item, hidden in sorted(key["items"].items()):
        s = by_id[hidden["session_id"]]
        turn = s["turns"][hidden["turn_index"]]
        rows.append({"id": f"owner:{item}", "source": "owner", "split": s["scenario_role"],
                     "session_id": s["session_id"], "age_band": s["age_band"], "generator": s["generator"],
                     "educator_line": turn["system_text"], "reply": turn["child_response"], **labels[item]})
    return rows


def _inside_git(out):
    """Whether out is in the repository but not under a gitignored models/ folder."""
    resolved = Path(out).resolve()
    return resolved.is_relative_to(REPO) and "models" not in resolved.relative_to(REPO).parts


def cmd_build_data(args):
    out = Path(args.out)
    if _inside_git(out):
        _refuse(f"{out} is inside the repository, where git would pick up the owner's labels",
                ["write the rows outside it (Drive in the notebook) or under a models/ folder"], "build-data")
    if any((out / name).exists() for name in DATA_FILES):
        _refuse(f"{out} already holds built data", ["pass a new --out; built data is never overwritten"],
                "build-data")
    key, labels = _owner_labels(args.key, args.sheet)
    wanted = {hidden["session_id"] for hidden in key["items"].values()}
    sessions = [s for s in _load_jsonl(args.sessions) if s["session_id"] in wanted]
    missing = sorted(wanted - {s["session_id"] for s in sessions})
    problems = [f"{sid}: not in {Path(args.sessions).name}" for sid in missing]
    problems += [f"{s['session_id']}: pool {s.get('pool')!r}, role {s.get('scenario_role')!r}" for s in sessions
                 if s.get("pool") != "train_dev" or s.get("scenario_role") not in GOEMOTIONS_SPLITS]
    if not Path(args.test_sessions).exists():
        problems.append(f"{args.test_sessions}: the classifier test pool is needed to prove no test session leaks in")
    else:
        problems += _test_pool_overlap(sessions, _load_jsonl(args.test_sessions))
    if problems:
        _refuse("the owner's sessions must be train/dev only and never touch the classifier test pool", problems,
                "build-data")

    order = Path(args.goemotions) / "emotions.txt"   # GoEmotions' own label list, when downloaded beside the data
    if order.exists() and tuple(order.read_text(encoding="utf-8").split()) != GOEMOTIONS_LABELS:
        _refuse(f"{order}: GoEmotions' label order differs from the one the label ids are read with",
                [", ".join(GOEMOTIONS_LABELS)], "build-data")
    rows = owner_rows(key, labels, sessions)
    dropped = {}
    for split, name in GOEMOTIONS_SPLITS.items():
        go, dropped[split] = goemotions_rows(Path(args.goemotions) / name, split)
        if not go:
            _refuse(f"{Path(args.goemotions) / name} gives no GoEmotions rows", ["download it again"], "build-data")
        rows += go
    by_split = {split: [r for r in rows if r["split"] == split] for split in GOEMOTIONS_SPLITS}
    manifest = {
        "dataset": "finetuned-arm-data",
        "rule": ("GoEmotions train.tsv -> train and dev.tsv -> validation, expressed emotion only, a row kept when "
                 "all its labels map to one Ekman group; the owner's train/dev replies -> train or validation by "
                 "their scenario's role in the PP2 draw, all three parts, a skipped label missing"),
        "inputs": {
            "goemotions": {split: {"file": name, "sha256": _sha256(Path(args.goemotions) / name)}
                           for split, name in GOEMOTIONS_SPLITS.items()},
            "key": {"file": Path(args.key).name, "sha256": _sha256(args.key)},
            "sheet": {"file": Path(args.sheet).name, "sha256": _sha256(args.sheet)},
            "sessions": {"file": Path(args.sessions).name, "sha256": _sha256(args.sessions)},
            "test_sessions": {"file": Path(args.test_sessions).name, "sha256": _sha256(args.test_sessions)},
        },
        "counts": {split: dict(sorted(Counter(r["source"] for r in split_rows).items()))
                   for split, split_rows in by_split.items()},
        "goemotions": {"dropped_multiple_groups": dropped},
        "owner_labels": {split: {p: dict(sorted(Counter(r[p] for r in split_rows
                                                        if r["source"] == "owner" and r[p] is not None).items()))
                                 for p in LABEL_PARTS}
                         for split, split_rows in by_split.items()},
    }
    out.mkdir(parents=True, exist_ok=True)
    for split, split_rows in by_split.items():
        write_atomic(out / f"{split}.jsonl", dump_jsonl(split_rows))
    write_atomic(out / "data_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"wrote {out}: " + "; ".join(f"{split} " + ", ".join(f"{src} {n}" for src, n in c.items())
                                       for split, c in manifest["counts"].items()))


# ---------------------------------------------------------------- the model and its export
def three_head_model(encoder, dropout=0.1):
    """The encoder's first-token state, then one linear head per codebook part (PART_LABELS' order and sizes).
    forward(input_ids, attention_mask) returns the three heads' logits."""
    import torch

    class ThreeHeadModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder, self.dropout = encoder, torch.nn.Dropout(dropout)
            self.heads = torch.nn.ModuleList(torch.nn.Linear(encoder.config.hidden_size, len(labels))
                                             for labels in PART_LABELS.values())

        def forward(self, input_ids, attention_mask):
            state = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
            state = self.dropout(state)
            return tuple(head(state) for head in self.heads)

    return ThreeHeadModel()


def export_onnx(model, tokenizer, folder, max_length=MAX_LENGTH):
    """Write model.onnx (fp32), model_quantized.onnx (dynamic int8), tokenizer.json and labels.json into folder,
    the files src/finetuned_assessor.py loads. `tokenizer` is a `tokenizers.Tokenizer` (a Hugging Face fast
    tokenizer's backend_tokenizer). Returns the largest difference between the model's and the fp32 file's
    probabilities on the example pair, for the run record."""
    import numpy as np
    import onnxruntime
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    model = model.eval()
    encoding = tokenizer.encode(*EXPORT_PAIR)
    ids, mask = torch.tensor([encoding.ids]), torch.tensor([encoding.attention_mask])
    axes = {0: "batch", 1: "tokens"}
    torch.onnx.export(model, (ids, mask), str(folder / "model.onnx"), input_names=["input_ids", "attention_mask"],
                      output_names=list(PART_LABELS), opset_version=ONNX_OPSET, dynamo=False,
                      dynamic_axes={"input_ids": axes, "attention_mask": axes,
                                    **{part: {0: "batch"} for part in PART_LABELS}})
    quantize_dynamic(str(folder / "model.onnx"), str(folder / "model_quantized.onnx"), weight_type=QuantType.QInt8)
    tokenizer.save(str(folder / "tokenizer.json"))
    (folder / "labels.json").write_text(json.dumps({
        "parts": {part: list(labels) for part, labels in PART_LABELS.items()}, "max_length": max_length,
        "input": "the educator line the child answered, then the reply, as a text pair"}, indent=2) + "\n",
        encoding="utf-8")
    with torch.no_grad():
        expected = [torch.softmax(head, -1).numpy() for head in model(ids, mask)]
    session = onnxruntime.InferenceSession(str(folder / "model.onnx"), providers=["CPUExecutionProvider"])
    got = session.run(None, {"input_ids": ids.numpy(), "attention_mask": mask.numpy()})
    soft = [np.exp(g - g.max(-1, keepdims=True)) / np.exp(g - g.max(-1, keepdims=True)).sum(-1, keepdims=True)
            for g in got]
    return float(max(np.abs(e - s).max() for e, s in zip(expected, soft)))


# ---------------------------------------------------------------- train (Colab)
def validation_results(rows, predicted):
    """The owner's validation replies against the predicted labels (row id -> {part: label}): per part, the
    accuracy and macro-F1 over the labels the reference uses; current-distress recall per reply; and per session,
    the shared derivation's distressed recall and macro-F1 over the four session labels."""
    from sklearn.metrics import f1_score

    from src.assessor import ReplyAssessment, derive_emotional_state
    from src.codebook import CURRENT_DISTRESS, LABEL_DEFAULTS
    from src.schemas import EmotionalState

    results = {"replies": len(rows), "parts": {}}
    for part in PART_LABELS:
        pairs = [(r[part], predicted[r["id"]][part]) for r in rows if r[part] is not None]
        truth, guess = zip(*pairs) if pairs else ((), ())
        used = sorted(set(truth))
        results["parts"][part] = {
            "compared": len(pairs), "accuracy": round(sum(t == g for t, g in pairs) / max(1, len(pairs)), 4),
            "macro_f1": round(float(f1_score(truth, guess, labels=used, average="macro", zero_division=0)), 4)
            if pairs else None}
    distressed = [r for r in rows if r[DISTRESS_SEVERITY] in CURRENT_DISTRESS]
    results["current_distress_recall_per_reply"] = round(
        sum(predicted[r["id"]][DISTRESS_SEVERITY] in CURRENT_DISTRESS for r in distressed) / max(1, len(distressed)), 4)
    sessions = {}
    for r in rows:
        sessions.setdefault(r["session_id"], []).append(r)
    reference, guessed = [], []
    for replies in sessions.values():
        ref = [ReplyAssessment(r["reply"], {p: r[p] or LABEL_DEFAULTS[p] for p in PART_LABELS}, {}) for r in replies]
        got = [ReplyAssessment(r["reply"], predicted[r["id"]], {}) for r in replies]
        reference.append(derive_emotional_state(ref).value)
        guessed.append(derive_emotional_state(got).value)
    hit = [g for t, g in zip(reference, guessed) if t == EmotionalState.DISTRESSED.value]
    results["sessions"] = {
        "count": len(reference), "reference": dict(sorted(Counter(reference).items())),
        "distressed_recall": round(sum(g == EmotionalState.DISTRESSED.value for g in hit) / max(1, len(hit)), 4),
        "macro_f1": round(float(f1_score(reference, guessed, labels=sorted(set(reference)), average="macro",
                                         zero_division=0)), 4)}
    results["selection_score"] = round(sum(p["macro_f1"] or 0 for p in results["parts"].values()) / len(PART_LABELS), 4)
    return results


def _runtime():
    import platform
    from importlib import metadata
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for package in ("torch", "transformers", "tokenizers", "onnxruntime", "onnx", "scikit-learn"):
        try:
            out[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            out[package] = "not installed"
    try:
        import torch
        out["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        out["device"] = "not recorded"
    return out


def _code_commit():
    """The git commit of the code that trained the model (the notebook's clone), or "not recorded"."""
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True,
                              timeout=30).stdout.strip() or "not recorded"
    except (OSError, subprocess.SubprocessError):
        return "not recorded"


def cmd_train(args):
    import random
    from datetime import datetime, timezone

    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

    from sklearn.metrics import f1_score

    from src.finetuned_assessor import FineTunedOnnx

    # Everything is written into <out>.partial and renamed to <out> only once training.json is written, so a folder
    # named like a model is always a finished run.
    data, out = Path(args.data), Path(args.out)
    partial = out.with_name(out.name + ".partial")
    if out.exists() or partial.exists():
        _refuse(f"{out} (or {partial.name}) already exists",
                ["pass a new --out; a trained model is never overwritten, and a .partial folder is a failed run"],
                "train")
    settings = {**SETTINGS, "epochs": args.epochs}
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    rows = {split: _load_jsonl(data / f"{split}.jsonl") for split in GOEMOTIONS_SPLITS}
    owner_train = [r for r in rows["train"] if r["source"] == "owner"]
    owner_val = [r for r in rows["validation"] if r["source"] == "owner"]
    go_val = [r for r in rows["validation"] if r["source"] == "goemotions"]
    training_rows = [r for r in rows["train"] if r["source"] == "goemotions"] + owner_train * settings["owner_repeat"]
    index = {part: {label: n for n, label in enumerate(labels)} for part, labels in PART_LABELS.items()}
    weights = {}
    for part in (DISTRESS_SEVERITY, STANCE):
        counts = Counter(r[part] for r in owner_train if r[part] is not None)
        weights[part] = [sum(counts.values()) / (len(counts) * counts[label]) if counts[label] else 0.0
                         for label in PART_LABELS[part]]
    losses = {EXPRESSED_EMOTION: torch.nn.CrossEntropyLoss(ignore_index=-100),
              **{part: torch.nn.CrossEntropyLoss(weight=torch.tensor(w, device=device), ignore_index=-100)
                 for part, w in weights.items()}}

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    encoder = AutoModel.from_pretrained(args.base)
    model = three_head_model(encoder, settings["head_dropout"]).to(device)

    def batches(batch_rows):
        enc = tokenizer([r["educator_line"] for r in batch_rows], [r["reply"] for r in batch_rows],
                        truncation=True, max_length=settings["max_length"], padding=True, return_tensors="pt")
        targets = {part: torch.tensor([index[part][r[part]] if r[part] is not None else -100 for r in batch_rows],
                                      device=device) for part in PART_LABELS}
        return enc["input_ids"].to(device), enc["attention_mask"].to(device), targets

    def predict(eval_rows):
        model.eval()
        predicted = {}
        with torch.no_grad():
            for start in range(0, len(eval_rows), 64):
                chunk = eval_rows[start:start + 64]
                ids, mask, _ = batches(chunk)
                heads = model(ids, mask)
                for n, r in enumerate(chunk):
                    predicted[r["id"]] = {part: PART_LABELS[part][int(h[n].argmax())]
                                          for part, h in zip(PART_LABELS, heads)}
        return predicted

    per_epoch = -(-len(training_rows) // settings["batch_size"])
    steps = per_epoch * settings["epochs"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    schedule = get_linear_schedule_with_warmup(optimizer, int(steps * settings["warmup_share"]), steps)
    shuffler = random.Random(args.seed)
    epochs, best = [], None
    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        order = list(training_rows)
        shuffler.shuffle(order)
        total = 0.0
        for start in range(0, len(order), settings["batch_size"]):
            ids, mask, targets = batches(order[start:start + settings["batch_size"]])
            heads = model(ids, mask)
            loss = sum(losses[part](h, targets[part]) for part, h in zip(PART_LABELS, heads)
                       if (targets[part] != -100).any())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item()
        results = validation_results(owner_val, predict(owner_val))
        go_pred = predict(go_val)
        results["goemotions_dev_emotion_macro_f1"] = round(float(f1_score(
            [r[EXPRESSED_EMOTION] for r in go_val], [go_pred[r["id"]][EXPRESSED_EMOTION] for r in go_val],
            average="macro", zero_division=0)), 4) if go_val else None
        epochs.append({"epoch": epoch, "mean_training_loss": round(total / per_epoch, 4), "validation": results})
        print(f"epoch {epoch}: selection score {results['selection_score']}, session distressed recall "
              f"{results['sessions']['distressed_recall']}")
        if best is None or results["selection_score"] > best[0]:
            best = (results["selection_score"], epoch,
                    {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

    model.load_state_dict(best[2])
    model = model.cpu()
    difference = export_onnx(model, tokenizer.backend_tokenizer, partial, settings["max_length"])
    int8 = FineTunedOnnx(partial)
    int8_predicted = {r["id"]: {part: max(scores, key=scores.get) for part, scores in
                                int8(r["educator_line"], r["reply"]).items()} for r in owner_val}
    record = {
        "arm": "fine_tuned", "ticket": "pp2-validation/14",
        "base_model": {"id": args.base, "revision": getattr(encoder.config, "_commit_hash", None) or "not recorded"},
        "data": {"manifest_sha256": _sha256(data / "data_manifest.json"),
                 "manifest": json.loads((data / "data_manifest.json").read_text(encoding="utf-8")),
                 "training_rows": len(training_rows)},
        "code_commit": _code_commit(),
        "seed": args.seed, "determinism": "seeded, but GPU kernels are not forced deterministic: a rerun with the "
                                          "same seed gives close, not identical, results",
        "settings": settings, "class_weights": weights, "selection": SELECTION,
        "epochs": epochs, "chosen_epoch": best[1],
        "validation_int8": validation_results(owner_val, int8_predicted),
        "export": {"opset": ONNX_OPSET, "quantization": "onnxruntime dynamic int8 (QInt8 weights)",
                   "max_probability_difference_fp32_vs_torch": difference},
        "runtime": _runtime(), "started": started, "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": {name: _sha256(partial / name) for name in MODEL_FILES[:-1]},
        "note": "validation replies are the owner's train/dev labels: development results, never evidence",
    }
    write_atomic(partial / "training.json", json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    partial.rename(out)
    print(f"wrote {out}: chosen epoch {best[1]}; int8 selection score {record['validation_int8']['selection_score']}, "
          f"session distressed recall {record['validation_int8']['sessions']['distressed_recall']}")


# ---------------------------------------------------------------- CLI
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1].strip())
    sub = ap.add_subparsers(dest="command", required=True)
    data = sub.add_parser("build-data", help="training and validation rows from GoEmotions and the owner's labels")
    data.add_argument("--goemotions", required=True, help="folder with GoEmotions' train.tsv and dev.tsv")
    data.add_argument("--key", required=True, help="the owner sheet's key.json (ticket 09, label-sheets --owner)")
    data.add_argument("--sheet", required=True, help="the owner's labelled copy of the sheet")
    data.add_argument("--sessions", default=str(SIMULATED / "train_dev_sessions.jsonl"))
    data.add_argument("--test-sessions", default=str(SIMULATED / "classifier_test_sessions.jsonl"),
                      help="the classifier test pool, to prove none of it is used")
    data.add_argument("--out", required=True, help="where the rows go (they hold the owner's labels: keep out of git)")
    data.set_defaults(func=cmd_build_data)
    train = sub.add_parser("train", help="(Colab, GPU) fine-tune, choose the epoch, export ONNX and training.json")
    train.add_argument("--data", required=True, help="the build-data folder")
    train.add_argument("--out", required=True, help="the model folder to write (unzip it into models/finetuned_arm)")
    train.add_argument("--base", default=BASE_MODEL, help=f"default {BASE_MODEL}")
    train.add_argument("--seed", type=int, default=TRAIN_SEED)
    train.add_argument("--epochs", type=int, default=SETTINGS["epochs"])
    train.set_defaults(func=cmd_train)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
