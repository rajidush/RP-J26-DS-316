"""
setup_models.py — Download the three live Component 1 models to where config.py expects them.

    python component1_screen_monitoring/setup_models.py          # after: pip install -r requirements.txt

| model                     | Hugging Face repo                     | goes to                                   | licence    |
|---------------------------|---------------------------------------|-------------------------------------------|------------|
| violence V2 (screen ft)   | j26-ds-316/violence-vit-screen-ft-v2  | models/violence-vit-screen-ft-v2/         | Apache-2.0 |
| adult content             | Falconsai/nsfw_image_detection        | the Hugging Face cache (~/.cache/huggingface/hub) | Apache-2.0 |
| weapon (gun), RF-DETR Nano| Subh775/Threat-Detection-RFDETR       | models/weapon-threat-rfdetr/              | MIT        |

* Every repo is public: downloads run WITHOUT a token (``token=False``), even if you are logged in.
* Each repo is pinned to one commit (config.*_REVISION) and every file to a SHA-256 (below).
  A file whose hash does not match is never moved into place / is reported, and the script
  stops with exit code 1.
* Safe to re-run: files already present with the right hash are skipped.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from component1_screen_monitoring.src.config import (ADULT_MODEL_ID, ADULT_MODEL_REVISION, MODEL_DIR,  # noqa: E402
                                                    VIOLENCE_MODEL_REPO, VIOLENCE_MODEL_REVISION,
                                                    WEAPON_MODEL_DIR, WEAPON_MODEL_FILE, WEAPON_MODEL_REVISION,
                                                    WEAPON_MODEL_SHA256, WEAPON_MODEL_SOURCE)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    repo: str
    revision: str
    #: filename → expected SHA-256 (every file is checked).
    files: dict[str, str]
    #: Local folder, or None = the Hugging Face cache (loaded there by repo id + revision).
    dest: Path | None
    licence: str
    url: str = field(default="")


MODELS: tuple[ModelSpec, ...] = (
    ModelSpec("violence V2", VIOLENCE_MODEL_REPO, VIOLENCE_MODEL_REVISION, {
        "config.json": "8ef7b6740c4141607d1da243cd2332cd970892fd06c02d2338e3e859735dc9cc",
        "preprocessor_config.json": "445c77049d082004aa07593344d5e1f521f1198228bf586196f70ce7ae021414",
        "model.safetensors": "7c81accebfdcd95907122df8b5398857e3dc31a16f760d37807b89b145807e5f",
        "training_info.json": "74585a6cfecd75be911b64560a7701472e37ba9ff3690182f0f840b62a03c9f0",
        "README.md": "3457f1336f137755641247aadb9e8affc9588f274a7a8206dc5d16b45e4ad905",
    }, MODEL_DIR, "Apache-2.0", f"https://huggingface.co/{VIOLENCE_MODEL_REPO}"),
    ModelSpec("adult content", ADULT_MODEL_ID, ADULT_MODEL_REVISION, {
        "config.json": "cd8c0a19566f199b5c64da402f1d6a9daf80d094fe6536befb060a2cc59449c2",
        "preprocessor_config.json": "a34861a24e781942424ad790b82bc99348404a2e64ea882de88c40905851698d",
        "model.safetensors": "97b2ce64ec146884b37f98ee7944ca4891aa72f6827dc0cb10684a1cbecd5830",
    }, None, "Apache-2.0", f"https://huggingface.co/{ADULT_MODEL_ID}"),
    ModelSpec("weapon (RF-DETR Nano)", WEAPON_MODEL_SOURCE, WEAPON_MODEL_REVISION, {
        WEAPON_MODEL_FILE: WEAPON_MODEL_SHA256,
    }, WEAPON_MODEL_DIR, "MIT", f"https://huggingface.co/{WEAPON_MODEL_SOURCE}"),
)


class ChecksumError(RuntimeError):
    pass


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _mb(n: int) -> str:
    if n >= 1e6:
        return f"{n / 1e6:,.1f} MB"
    return f"{n / 1e3:,.1f} kB" if n >= 1e3 else f"{n} B"


def _check(path: Path, expected: str, spec: ModelSpec, filename: str) -> None:
    got = sha256_of(path)
    if got != expected:
        raise ChecksumError(
            f"SHA-256 mismatch for {spec.repo}/{filename} @ {spec.revision[:12]}\n"
            f"  file:     {path}\n  expected: {expected}\n  got:      {got}\n"
            "The download may be corrupt or the repo changed. Nothing was put in place; "
            "delete the file / cache entry and re-run, or check the pinned hash.")


def fetch(spec: ModelSpec, filename: str, hub=None) -> tuple[Path, int]:
    """Make one file present and verified. Returns (path, bytes downloaded — 0 if skipped)."""
    if hub is None:
        import huggingface_hub as hub
    expected = spec.files[filename]

    if spec.dest is None:                                        # Hugging Face cache
        cached = hub.try_to_load_from_cache(spec.repo, filename, revision=spec.revision)
        if isinstance(cached, str) and Path(cached).is_file() and sha256_of(Path(cached)) == expected:
            return Path(cached), 0
        path = Path(hub.hf_hub_download(spec.repo, filename, revision=spec.revision, token=False,
                                        force_download=isinstance(cached, str)))
        _check(path, expected, spec, filename)
        return path, path.stat().st_size

    target = spec.dest / filename                                # local folder
    if target.is_file() and sha256_of(target) == expected:
        return target, 0
    spec.dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=spec.dest.parent, prefix=".download-") as tmp:
        path = Path(hub.hf_hub_download(spec.repo, filename, revision=spec.revision, token=False, local_dir=tmp))
        _check(path, expected, spec, filename)                   # mismatch → temp dir removed, target untouched
        size = path.stat().st_size
        os.replace(path, target)
    return target, size


def setup(models=MODELS, hub=None, out=print) -> int:
    """Download / verify every model. Returns total bytes downloaded."""
    total_dl = total_disk = 0
    for spec in models:
        where = spec.dest if spec.dest is not None else "Hugging Face cache"
        out(f"\n{spec.name}: {spec.repo} @ {spec.revision[:12]} → {where}")
        for filename in spec.files:
            path, n = fetch(spec, filename, hub)
            size = path.stat().st_size
            total_dl += n
            total_disk += size
            state = f"downloaded {_mb(n)}" if n else f"ok, already present ({_mb(size)})"
            out(f"  {filename:28} {state}  → {path}")
    out(f"\nDownloaded {_mb(total_dl)}; all {sum(len(s.files) for s in models)} files present and verified "
        f"({_mb(total_disk)} on disk).")
    out("Licences: " + "; ".join(f"{s.name} {s.licence} ({s.url})" for s in models))
    return total_dl


def main() -> None:
    argparse.ArgumentParser(description="Download the three live Component 1 models (no token needed)").parse_args()
    try:
        setup()
    except ChecksumError as e:
        sys.exit(f"\nERROR: {e}")


if __name__ == "__main__":
    main()
