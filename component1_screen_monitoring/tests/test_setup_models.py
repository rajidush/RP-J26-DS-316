"""Tests for setup_models.py — a fake huggingface_hub, no network, no token."""
import dataclasses
import hashlib
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import setup_models as sm  # noqa: E402
from component1_screen_monitoring.src import config  # noqa: E402
from component1_screen_monitoring.src.adult_detector import (  # noqa: E402  (real class, bound
    AdultContentDetector as RealAdultContentDetector,             #  before conftest swaps it)
)

GOOD = {"w.bin": b"weights", "config.json": b"{}"}


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


class FakeHub:
    """Stands in for huggingface_hub: serves *content*, records every call."""

    def __init__(self, cache: Path, content: dict[str, bytes] | None = None):
        self.cache, self.content, self.calls = cache, dict(content or GOOD), []

    def hf_hub_download(self, repo, filename, revision=None, token=None, local_dir=None, force_download=False):
        self.calls.append(dict(repo=repo, filename=filename, revision=revision, token=token,
                               local_dir=local_dir, force=force_download))
        folder = Path(local_dir) if local_dir else self.cache / repo.replace("/", "--") / revision
        folder.mkdir(parents=True, exist_ok=True)
        (folder / filename).write_bytes(self.content[filename])
        return str(folder / filename)

    def try_to_load_from_cache(self, repo, filename, revision=None):
        p = self.cache / repo.replace("/", "--") / revision / filename
        return str(p) if p.is_file() else None


def _spec(dest, files=None):
    files = files or {f: _sha(b) for f, b in GOOD.items()}
    return sm.ModelSpec("test model", "org/repo", "a" * 40, files, dest, "MIT")


def test_fresh_download_to_folder_is_pinned_tokenless_and_verified(tmp_path):
    hub, dest = FakeHub(tmp_path / "cache"), tmp_path / "models" / "m"
    lines = []
    total = sm.setup([_spec(dest)], hub=hub, out=lines.append)
    assert {p.name: p.read_bytes() for p in dest.iterdir()} == GOOD
    assert total == sum(len(b) for b in GOOD.values())
    assert all(c["token"] is False and c["revision"] == "a" * 40 for c in hub.calls)
    assert not [p for p in dest.parent.iterdir() if p.name.startswith(".download-")]   # temp dir cleaned
    text = "\n".join(lines)
    assert "downloaded" in text and str(dest) in text and "MIT" in text
    assert "Downloaded 9 B; all 2 files present and verified" in text


def test_rerun_skips_files_already_correct(tmp_path):
    hub, dest = FakeHub(tmp_path / "cache"), tmp_path / "m"
    sm.setup([_spec(dest)], hub=hub, out=lambda *_: None)
    hub.calls.clear()
    lines = []
    assert sm.setup([_spec(dest)], hub=hub, out=lines.append) == 0
    assert hub.calls == [] and "already present" in "\n".join(lines)


def test_wrong_existing_file_is_replaced(tmp_path):
    hub, dest = FakeHub(tmp_path / "cache"), tmp_path / "m"
    dest.mkdir()
    (dest / "w.bin").write_bytes(b"old/corrupt")
    sm.setup([_spec(dest)], hub=hub, out=lambda *_: None)
    assert (dest / "w.bin").read_bytes() == b"weights"
    assert [c["filename"] for c in hub.calls] == ["w.bin", "config.json"]


def test_mismatch_stops_and_never_puts_file_in_place(tmp_path):
    hub = FakeHub(tmp_path / "cache", {**GOOD, "w.bin": b"tampered"})
    dest = tmp_path / "m"
    with pytest.raises(sm.ChecksumError, match="SHA-256 mismatch for org/repo/w.bin"):
        sm.setup([_spec(dest)], hub=hub, out=lambda *_: None)
    assert not (dest / "w.bin").exists()
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".download-")]


def test_main_exits_with_clear_message_on_mismatch(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise sm.ChecksumError("SHA-256 mismatch for org/repo/w.bin")
    monkeypatch.setattr(sm, "setup", boom)
    monkeypatch.setattr(sys, "argv", ["setup_models.py"])
    with pytest.raises(SystemExit) as e:
        sm.main()
    assert "ERROR: SHA-256 mismatch" in str(e.value)


def test_hf_cache_mode_downloads_once_then_skips(tmp_path):
    hub = FakeHub(tmp_path / "cache")
    spec = _spec(None)
    sm.setup([spec], hub=hub, out=lambda *_: None)
    assert [c["local_dir"] for c in hub.calls] == [None, None] and not any(c["force"] for c in hub.calls)
    hub.calls.clear()
    assert sm.setup([spec], hub=hub, out=lambda *_: None) == 0 and hub.calls == []


def test_hf_cache_corrupt_entry_is_force_redownloaded(tmp_path):
    hub = FakeHub(tmp_path / "cache")
    spec = _spec(None, {"w.bin": _sha(b"weights")})
    bad = tmp_path / "cache" / "org--repo" / ("a" * 40) / "w.bin"
    bad.parent.mkdir(parents=True)
    bad.write_bytes(b"corrupt")
    path, n = sm.fetch(spec, "w.bin", hub)
    assert hub.calls[0]["force"] is True and path.read_bytes() == b"weights" and n == 7


def test_live_specs_match_config():
    by_name = {s.name: s for s in sm.MODELS}
    v2, adult, weapon = by_name["violence V2"], by_name["adult content"], by_name["weapon (RF-DETR Nano)"]
    assert (v2.repo, v2.revision, v2.dest) == (config.VIOLENCE_MODEL_REPO, config.VIOLENCE_MODEL_REVISION, config.MODEL_DIR)
    assert (adult.repo, adult.revision, adult.dest) == (config.ADULT_MODEL_ID, config.ADULT_MODEL_REVISION, None)
    assert weapon.dest == config.WEAPON_MODEL_DIR
    assert weapon.files == {config.WEAPON_MODEL_FILE: config.WEAPON_MODEL_SHA256}
    assert {"config.json", "preprocessor_config.json", "model.safetensors"} <= set(v2.files) & set(adult.files)
    for s in sm.MODELS:
        assert re.fullmatch(r"[0-9a-f]{40}", s.revision)
        assert all(re.fullmatch(r"[0-9a-f]{64}", h) for h in s.files.values())
    assert [s.licence for s in sm.MODELS] == ["Apache-2.0", "Apache-2.0", "MIT"]


def test_adult_detector_loads_the_pinned_revision(monkeypatch):
    transformers = pytest.importorskip("transformers")
    seen = []

    class FakeModel:
        config = SimpleNamespace(id2label={0: "normal", 1: "nsfw"})
        def to(self, device): return self
        def eval(self): return self

    monkeypatch.setattr(transformers.AutoImageProcessor, "from_pretrained",
                        lambda name, **k: seen.append(("proc", name, k.get("revision"))) or object())
    monkeypatch.setattr(transformers.AutoModelForImageClassification, "from_pretrained",
                        lambda name, **k: seen.append(("model", name, k.get("revision"))) or FakeModel())
    RealAdultContentDetector(device="cpu")
    RealAdultContentDetector(model_id="/some/local/folder", device="cpu")
    assert seen[:2] == [("proc", config.ADULT_MODEL_ID, config.ADULT_MODEL_REVISION),
                        ("model", config.ADULT_MODEL_ID, config.ADULT_MODEL_REVISION)]
    assert [r for *_, r in seen[2:]] == [None, None]                 # a local folder is not pinned


def test_spec_is_frozen():
    s = _spec(None)
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.repo = "x"
