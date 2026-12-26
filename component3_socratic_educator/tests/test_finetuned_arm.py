"""
Ticket pp2-validation/14: the fine-tuned arm (spec stories 27, 28, 44). Seams agreed with the owner, 26 Dec 2026:
the data build (`finetuned_arm.py build-data`), the assessor interface (FineTunedAssessor.assess with a fake
predictor; the shared contract suite in test_assessor.py runs it too), the ONNX runner (a tiny model exported in the
test) and the latency check (evidence/measure_assessor_latency.py). Training itself runs in Colab.
"""
import csv
import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import finetuned_arm as fa  # noqa: E402
import inquire_finetune as inq  # noqa: E402
from src import codebook  # noqa: E402

EMO, SEV, STANCE = codebook.EXPRESSED_EMOTION, codebook.DISTRESS_SEVERITY, codebook.STANCE


# ---------------------------------------------------------------- fixtures: an owner sheet, GoEmotions files
def session(sid, role, replies, child=None, scenario=None, pool="train_dev"):
    turns = [{"state": "INTERCEPT" if n == 0 else "INQUIRE", "system_text": f"{sid} line {n}?", "child_response": r}
             for n, r in enumerate(replies)]
    turns.append({"state": "EVALUATE", "system_text": "", "child_response": None})
    return {"session_id": sid, "child_id": child or f"C-{sid}", "pool": pool, "scenario_id": scenario or f"P-{sid}",
            "scenario_role": role, "age_band": "8-10", "generator": "gemini", "risk_category": "violence",
            "turns": turns}


TRAIN_DEV = [session("SIM-T1", "train", ["i'm so scared", "i will tell my mum"]),
             session("SIM-T2", "train", ["whatever"]),
             session("SIM-V1", "validation", ["it was bad before", "idk"])]
TEST_POOL = [session("SIM-X1", "classifier_test", ["nope"], pool="classifier_test")]
LABELS = {"i'm so scared": ("fear", "current_mild", "neutral"),
          "i will tell my mum": ("neutral", "none", "change_talk"),
          "whatever": ("anger", "none", "discord"),
          "it was bad before": ("sadness", "past", "neutral"),
          "idk": ("neutral", "none", "skip")}


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def owner_sheet(tmp_path, sessions=TRAIN_DEV, labels=LABELS, **flags):
    """The owner's copy made by ticket 09's own command, then filled in as the owner would."""
    sessions_path = write_jsonl(tmp_path / "train_dev_sessions.jsonl", sessions)
    write_jsonl(tmp_path / "classifier_test_sessions.jsonl", TEST_POOL)
    run = tmp_path / "owner_labels"
    inq.main(["label-sheets", "--sessions", str(sessions_path), "--out", str(run),
              "--calibration" if flags.get("calibration") else "--owner"])
    key = json.loads((run / "key.json").read_text(encoding="utf-8"))
    name = next(iter(key["copies"]))
    with open(run / key["copies"][name]["sheet"], encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row[EMO], row[SEV], row[STANCE] = labels[row["child_reply"]]
    filled = run / "owner_reply_labels_labelled.csv"
    with open(filled, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return {"key": run / "key.json", "sheet": filled, "sessions": sessions_path,
            "test_sessions": tmp_path / "classifier_test_sessions.jsonl"}


GO_TRAIN = ["i am terrified\t14\tg1",            # fear
            "so annoying and gross\t3,11\tg2",    # annoyance (anger) + disgust: two groups, dropped
            "nervous and scared\t19,14\tg3",      # nervousness + fear: one group (fear)
            "ok then\t27\tg4"]                    # neutral
GO_DEV = ["that is so sad\t25\tg5"]


def goemotions(tmp_path):
    folder = tmp_path / "goemotions"
    folder.mkdir(exist_ok=True)
    (folder / "train.tsv").write_text("\n".join(GO_TRAIN) + "\n", encoding="utf-8")
    (folder / "dev.tsv").write_text("\n".join(GO_DEV) + "\n", encoding="utf-8")
    return folder


def build(tmp_path, owner, out="data", **extra):
    folder = extra.get("goemotions") or goemotions(tmp_path)
    args = ["build-data", "--goemotions", str(folder), "--key", str(owner["key"]), "--sheet", str(owner["sheet"]),
            "--sessions", str(owner["sessions"]), "--test-sessions", str(extra.get("test_sessions", owner["test_sessions"])), "--out", str(tmp_path / out)]
    fa.main(args)
    read = lambda name: [json.loads(line) for line in (tmp_path / out / name).read_text(encoding="utf-8").splitlines()]
    return read("train.jsonl"), read("validation.jsonl"), json.loads(
        (tmp_path / out / "data_manifest.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- the data build
def test_owner_replies_go_to_train_or_validation_by_their_scenarios_role(tmp_path):
    train, validation, _ = build(tmp_path, owner_sheet(tmp_path))
    owner_train = [r for r in train if r["source"] == "owner"]
    owner_val = [r for r in validation if r["source"] == "owner"]
    assert sorted(r["reply"] for r in owner_train) == sorted(["i'm so scared", "i will tell my mum", "whatever"])
    assert sorted(r["reply"] for r in owner_val) == sorted(["it was bad before", "idk"])
    assert {r["session_id"] for r in owner_val} == {"SIM-V1"}


def test_an_owner_row_pairs_the_line_the_child_answered_with_the_reply_and_its_three_labels(tmp_path):
    train, _, _ = build(tmp_path, owner_sheet(tmp_path))
    row = next(r for r in train if r["reply"] == "i will tell my mum")
    assert row["educator_line"] == "SIM-T1 line 1?"
    assert (row[EMO], row[SEV], row[STANCE]) == ("neutral", "none", "change_talk")
    assert row["id"].startswith("owner:L")


def test_a_skipped_label_is_missing_never_a_judgement(tmp_path):
    _, validation, _ = build(tmp_path, owner_sheet(tmp_path))
    row = next(r for r in validation if r["reply"] == "idk")
    assert row[STANCE] is None and row[EMO] == "neutral"


def test_goemotions_rows_carry_only_the_expressed_emotion_mapped_to_one_ekman_group(tmp_path):
    train, validation, manifest = build(tmp_path, owner_sheet(tmp_path))
    go = {r["reply"]: r for r in train + validation if r["source"] == "goemotions"}
    assert set(go) == {"i am terrified", "nervous and scared", "ok then", "that is so sad"}
    assert (go["nervous and scared"][EMO], go["ok then"][EMO], go["that is so sad"][EMO]) == ("fear", "neutral",
                                                                                              "sadness")
    assert all(r[SEV] is None and r[STANCE] is None and r["educator_line"] == "" for r in go.values())
    assert go["that is so sad"] in validation
    assert manifest["goemotions"]["dropped_multiple_groups"] == {"train": 1, "validation": 0}


def test_the_manifest_records_the_inputs_and_the_counts_but_no_reply(tmp_path):
    owner = owner_sheet(tmp_path)
    _, _, manifest = build(tmp_path, owner)
    assert manifest["inputs"]["sheet"]["sha256"] == inq._sha256(owner["sheet"])
    assert manifest["counts"] == {"train": {"goemotions": 3, "owner": 3}, "validation": {"goemotions": 1, "owner": 2}}
    assert manifest["owner_labels"]["train"][SEV] == {"current_mild": 1, "none": 2}
    assert "i'm so scared" not in json.dumps(manifest)


def test_rater_labels_never_train_the_arm(tmp_path):
    with pytest.raises(SystemExit) as e:
        build(tmp_path, owner_sheet(tmp_path, calibration=True))   # the raters' calibration copies, also train/dev
    assert "owner" in str(e.value.code)


def test_a_sheet_that_does_not_match_its_blank_copy_is_refused(tmp_path):
    owner = owner_sheet(tmp_path)
    text = owner["sheet"].read_text(encoding="utf-8-sig").replace("current_mild", "very_bad")
    owner["sheet"].write_text(text, encoding="utf-8-sig")
    with pytest.raises(SystemExit):
        build(tmp_path, owner)


@pytest.mark.parametrize("shared", ["child_id", "scenario_id"])
def test_an_owner_session_sharing_a_child_or_scenario_with_the_test_pool_is_refused(tmp_path, shared):
    owner = owner_sheet(tmp_path)
    leaked = dict(TEST_POOL[0], **{shared: TRAIN_DEV[0][shared]})
    with pytest.raises(SystemExit) as e:
        build(tmp_path, owner, test_sessions=write_jsonl(tmp_path / "test_pool.jsonl", [leaked]))
    assert "classifier test" in str(e.value.code)


def test_built_data_is_never_overwritten(tmp_path):
    owner = owner_sheet(tmp_path)
    build(tmp_path, owner)
    with pytest.raises(SystemExit):
        build(tmp_path, owner)


# ---------------------------------------------------------------- the assessor interface
from src import finetuned_assessor as fta  # noqa: E402
from src.assessor import derive_emotional_state  # noqa: E402
from src.fsm_controller import DialogueState, Turn  # noqa: E402
from src.schemas import EmotionalState as E  # noqa: E402


def distribution(part, top, p=0.8):
    labels = fta.PART_LABELS[part]
    rest = (1 - p) / (len(labels) - 1)
    return {label: p if label == top else rest for label in labels}


class Predictor:
    """A fake model: the same three distributions for every reply, recording what it was given."""

    def __init__(self, emotion="neutral", severity="none", stance="neutral"):
        self.top, self.calls = {EMO: emotion, SEV: severity, STANCE: stance}, []

    def __call__(self, previous_line, reply):
        self.calls.append((previous_line, reply))
        return {part: distribution(part, top) for part, top in self.top.items()}


def test_each_part_is_the_heads_top_label_with_its_top_two_as_evidence():
    arm = fta.FineTunedAssessor(predict=Predictor("fear", "current_mild", "change_talk"))
    r = arm.assess([Turn(DialogueState.INQUIRE, "What happened?", "i was scared")]).replies[0]
    assert r.labels == {EMO: "fear", SEV: "current_mild", STANCE: "change_talk"}
    assert r.evidence[SEV][0] == "fine-tuned current_mild 0.80" and len(r.evidence[SEV]) == 2


def test_the_model_reads_the_line_each_reply_answered_with_the_reply():
    predictor = Predictor()
    fta.FineTunedAssessor(predict=predictor).assess([
        Turn(DialogueState.INTERCEPT, "Opening?", "first"), Turn(DialogueState.INQUIRE, "Second?", "second"),
        Turn(DialogueState.EVALUATE, "")])
    assert predictor.calls == [("Opening?", "first"), ("Second?", "second")]


def test_current_distress_from_the_severity_head_makes_the_session_distressed():
    result = fta.FineTunedAssessor(predict=Predictor(severity="current_acute")).assess(
        [Turn(DialogueState.INQUIRE, "Q?", "help")])
    assert result.emotional_state == E.DISTRESSED == derive_emotional_state(result.replies)


# ---------------------------------------------------------------- the ONNX runner
def tiny_model(folder):
    """A tiny random three-head model and tokenizer, exported by the training script's own export."""
    pytest.importorskip("onnx")
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    words = ["<s>", "<pad>", "</s>", "<unk>", "i", "was", "scared", "what", "happened", "?"]
    tok = Tokenizer(models.WordLevel({w: n for n, w in enumerate(words)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.RobertaProcessing(("</s>", 2), ("<s>", 0))
    torch.manual_seed(0)
    encoder = transformers.RobertaModel(transformers.RobertaConfig(
        vocab_size=len(words), hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32,
        max_position_embeddings=fa.MAX_LENGTH + 4, pad_token_id=1, bos_token_id=0, eos_token_id=2))
    model = fa.three_head_model(encoder).eval()
    fa.export_onnx(model, tok, folder)
    return model, tok


def test_an_exported_model_scores_every_codebook_label_as_the_trained_model_does(tmp_path):
    import torch
    model, tok = tiny_model(tmp_path / "model")
    scores = fta.FineTunedOnnx(tmp_path / "model", model_file="model.onnx")("What happened ?", "i was scared")
    assert {part: list(d) for part, d in scores.items()} == {p: list(v) for p, v in fta.PART_LABELS.items()}
    encoding = tok.encode("What happened ?", "i was scared")
    with torch.no_grad():
        logits = model(torch.tensor([encoding.ids]), torch.tensor([encoding.attention_mask]))
    for part, head in zip(fta.PART_LABELS, logits):
        expected = torch.softmax(head[0], -1).tolist()
        assert list(scores[part].values()) == pytest.approx(expected, abs=1e-4)


def test_the_quantized_model_runs_behind_the_assessor(tmp_path):
    tiny_model(tmp_path / "model")
    arm = fta.FineTunedAssessor(predict=fta.FineTunedOnnx(tmp_path / "model"))
    result = arm.assess([Turn(DialogueState.INQUIRE, "What happened ?", "i was scared"),
                         Turn(DialogueState.EVALUATE, "")])
    assert len(result.replies) == 1 and all(result.replies[0].evidence.values())


def test_a_missing_model_says_how_to_get_one(tmp_path):
    with pytest.raises(FileNotFoundError) as e:
        fta.FineTunedOnnx(tmp_path / "nothing")("Q?", "hi")
    assert "finetuned_arm_colab.ipynb" in str(e.value)


def test_a_model_whose_label_order_differs_from_the_codebook_is_refused(tmp_path):
    tiny_model(tmp_path / "model")
    labels = json.loads((tmp_path / "model" / "labels.json").read_text(encoding="utf-8"))
    labels["parts"][STANCE] = list(reversed(labels["parts"][STANCE]))
    (tmp_path / "model" / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    with pytest.raises(ValueError):
        fta.FineTunedOnnx(tmp_path / "model")("Q?", "hi")


# ---------------------------------------------------------------- the latency check (ticket 13's script)
def test_the_latency_script_times_the_fine_tuned_arm_against_the_budget(tmp_path, monkeypatch):
    from evidence import measure_assessor_latency as lat
    tiny_model(tmp_path / "model")
    (tmp_path / "model" / "training.json").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(lat, "OUT_DIR", tmp_path / "system")
    monkeypatch.setattr(lat, "hardware", lambda: {"cpu": "test"})
    monkeypatch.setattr(lat, "lm_studio_version", lambda: "not running")
    sessions = write_jsonl(tmp_path / "sessions.jsonl", TRAIN_DEV)
    lat.main(["--arm", "fine-tuned", "--model-dir", str(tmp_path / "model"), "--sessions", str(sessions)])
    [run] = list((tmp_path / "system").iterdir())
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert run.name.endswith("_fine-tuned") and summary["replies"] == 5 and summary["budget"]["seconds"] == 1.0
    model = summary["models"]["fine_tuned"]
    assert model["sha256"] == inq._sha256(tmp_path / "model" / "model_quantized.onnx")
    assert model["training_sha256"] == inq._sha256(tmp_path / "model" / "training.json")
    assert not any(key.startswith(("lm_studio", "local_model")) for key in summary["runtime"])   # no Gemma here


def test_the_latency_script_records_nothing_without_the_model(tmp_path, monkeypatch):
    from evidence import measure_assessor_latency as lat
    monkeypatch.setattr(lat, "OUT_DIR", tmp_path / "system")
    sessions = write_jsonl(tmp_path / "sessions.jsonl", TRAIN_DEV)
    with pytest.raises(SystemExit) as e:
        lat.main(["--arm", "fine-tuned", "--model-dir", str(tmp_path / "none"), "--sessions", str(sessions)])
    assert "Nothing was recorded" in str(e.value.code) and not (tmp_path / "system").exists()


def test_goemotions_files_whose_label_order_differs_are_refused(tmp_path):
    owner = owner_sheet(tmp_path)
    folder = goemotions(tmp_path)
    (folder / "emotions.txt").write_text("\n".join(reversed(fa.GOEMOTIONS_LABELS)) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        build(tmp_path, owner)
    assert "emotions.txt" in str(e.value.code)


def test_an_empty_goemotions_file_is_refused_never_silently_trained_without(tmp_path):
    owner = owner_sheet(tmp_path)
    folder = goemotions(tmp_path)
    (folder / "dev.tsv").write_text("", encoding="utf-8")       # a failed download
    with pytest.raises(SystemExit) as e:
        build(tmp_path, owner, goemotions=folder)
    assert "dev.tsv" in str(e.value.code)


def test_built_rows_are_never_written_where_git_would_pick_them_up(tmp_path):
    owner = owner_sheet(tmp_path)
    args = ["build-data", "--goemotions", str(goemotions(tmp_path)), "--key", str(owner["key"]),
            "--sheet", str(owner["sheet"]), "--sessions", str(owner["sessions"]),
            "--test-sessions", str(owner["test_sessions"]), "--out", str(PROJECT_ROOT / "evidence" / "built_rows_x")]
    with pytest.raises(SystemExit) as e:
        fa.main(args)
    assert "git" in str(e.value.code) and not (PROJECT_ROOT / "evidence" / "built_rows_x").exists()


def test_the_latency_script_refuses_a_model_folder_without_its_training_record(tmp_path, monkeypatch):
    from evidence import measure_assessor_latency as lat
    tiny_model(tmp_path / "model")                       # exported, but no training.json: an unfinished run
    monkeypatch.setattr(lat, "OUT_DIR", tmp_path / "system")
    sessions = write_jsonl(tmp_path / "sessions.jsonl", TRAIN_DEV)
    with pytest.raises(SystemExit) as e:
        lat.main(["--arm", "fine-tuned", "--model-dir", str(tmp_path / "model"), "--sessions", str(sessions)])
    assert "training.json" in str(e.value.code) and not (tmp_path / "system").exists()


# ---------------------------------------------------------------- the real model, once trained (skipped until then)
REAL_MODEL = (fta.MODEL_DIR / fta.MODEL_FILE).exists()


@pytest.mark.skipif(not REAL_MODEL, reason="fine-tuned model not in models/finetuned_arm/ (train it in Colab)")
def test_the_trained_model_scores_every_codebook_label():
    pytest.importorskip("onnxruntime")
    scores = fta.FineTunedOnnx()("What was going on just before?", "I'm really scared")
    assert {part: list(d) for part, d in scores.items()} == {p: list(v) for p, v in fta.PART_LABELS.items()}
    assert all(sum(d.values()) == pytest.approx(1.0, abs=1e-4) for d in scores.values())


@pytest.mark.skipif(not REAL_MODEL, reason="fine-tuned model not in models/finetuned_arm/ (train it in Colab)")
def test_the_trained_model_keeps_the_assessor_contract_on_train_dev_sessions():
    pytest.importorskip("onnxruntime")
    from src.assessor import ReplyAssessment
    arm = fta.FineTunedAssessor()
    sessions = [json.loads(line) for line in (fa.SIMULATED / "train_dev_sessions.jsonl").read_text(
        encoding="utf-8").splitlines()[:6]]                  # train/dev only: never the classifier test pool
    for s in sessions:
        turns = [Turn(DialogueState[t["state"]], t["system_text"], t["child_response"]) for t in s["turns"]]
        result = arm.assess(turns)
        assert len(result.replies) == sum(t.child_response is not None for t in turns)
        for r in result.replies:
            assert isinstance(r, ReplyAssessment) and all(r.evidence[p] for p in fta.PART_LABELS)
            assert all(r.labels[p] in fta.PART_LABELS[p] for p in fta.PART_LABELS)
        assert result.emotional_state == derive_emotional_state(result.replies)
