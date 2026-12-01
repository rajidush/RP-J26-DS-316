"""Check prior experiment manifests and compare with the protected checkout snapshot."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
OUT = HERE / "generated"
ROOT = Path(__file__).resolve().parents[3]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def inspect_manifests():
    checked = {}
    for step in ("02", "03", "04", "05", "06", "07", "07b"):
        source = HERE.parent / ("function01_step" + step)
        outputs = source / "generated"
        matches, mismatches = 0, []
        for filename in ("results.json", "selection_lock.json", "pilot_lock.json"):
            path = outputs / filename
            if not path.is_file():
                continue
            record = json.loads(path.read_text())
            for key in ("output_fingerprints", "output_sha256", "outputs_sha256",
                        "pilot_fingerprints", "source_fingerprints", "source_sha256", "source_hashes"):
                target = source if key.startswith("source_") else outputs
                for name, expected in record.get(key, {}).items():
                    item = target / name
                    actual = digest(item) if item.is_file() else None
                    if actual != expected:
                        mismatches.append({"manifest": filename, "entry": name, "expected": expected,
                                           "actual": actual, "kind": key})
                    else:
                        matches += 1
        checked[step] = {"matches": matches, "mismatches": mismatches}
    return checked


def main():
    before = json.loads((OUT / "protected.json").read_text())
    changes = [name for name, expected in before.items()
               if not (ROOT / name).is_file() or digest(ROOT / name) != expected]
    record = {"protected_entries": len(before), "changed": changes,
              "HEAD": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "status": subprocess.check_output(["git", "status", "--short", "--branch", "--untracked-files=all"],
                                                 cwd=ROOT, text=True).splitlines(),
              "previous_manifests": inspect_manifests()}
    (OUT / "final_integrity.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
