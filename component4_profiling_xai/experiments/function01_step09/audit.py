"""Read-only audit of historical artifacts and the frozen production checkout."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from component4_profiling_xai.experiments.function01_step08 import integrity

HERE = Path(__file__).resolve().parent
OUT = HERE / "generated"
ROOT = HERE.parents[2]
BASELINE = "084c2fcbdc5032433f178556127839323c695edd"
ADOPTION = "e599b70007a9142c1202f6a6a152eb5f1465f923"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(name, value):
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def main():
    head = git("rev-parse", "HEAD").decode().strip()
    tracked = git("ls-files", "-z").decode().strip("\0").split("\0")
    protected = {name: digest(ROOT / name) for name in tracked if (ROOT / name).is_file()}
    for step in ("02", "03", "04", "05", "06", "07", "07b", "08"):
        for path in (HERE.parent / f"function01_step{step}" / "generated").glob("*"):
            if path.is_file():
                protected[path.relative_to(ROOT).as_posix()] = digest(path)
    manifests = integrity.inspect_manifests()
    for step, manifest in manifests.items():
        for issue in manifest["mismatches"]:
            path = f"component4_profiling_xai/experiments/function01_step{step}/{issue['entry']}"
            commits = git("log", "--all", "--format=%H", "--", path).decode().splitlines()
            issue["committed_revisions"] = {
                commit: sha256(git("show", f"{commit}:{path}")).hexdigest() for commit in commits}
            issue["classification"] = "unresolved reproducibility limitation"
    frozen = ["ui/services.py", "ui/parent_guidance_view.py", "component4_profiling_xai/src/emotional_pattern.py"]
    for name in frozen:
        assert git("show", f"{BASELINE}:{name}") == (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
    for name in ("ui/emotional_evidence.py", "ui/overview_summary.py", "ui/dashboard_pages/emotional_pattern.py"):
        assert git("show", f"{ADOPTION}:{name}") == (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
    save("initial_integrity", {"head": head, "branch": git("branch", "--show-current").decode().strip(),
         "baseline": BASELINE, "adoption": ADOPTION, "protected": protected, "manifests": manifests,
         "history": git("log", "-8", "--format=%H %s").decode().splitlines()})


def verify():
    report = json.loads((OUT / "initial_integrity.json").read_text())
    changed = [name for name, fp in report["protected"].items()
               if not (ROOT / name).is_file() or digest(ROOT / name) != fp]
    assert not changed, changed
    assert git("rev-parse", "HEAD").decode().strip() == report["head"]
    assert git("branch", "--show-current").decode().strip() == report["branch"]
    return report


if __name__ == "__main__":
    main()
