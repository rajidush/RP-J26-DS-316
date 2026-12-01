"""Verify completed Step 09 evidence without executing the historical evaluation."""

import json
import subprocess

from component4_profiling_xai.experiments.function01_step09 import audit


ROOT, HERE, OUT = audit.ROOT, audit.HERE, audit.OUT
EVIDENCE_COMMIT = "5a4437fc8a3d61ac9f12fc0004051c565fbe03e4"
FINAL_MANIFEST_SHA256 = "6ebb6e9f9d02c6e7fb2fc4aa3402193259239080227ce6187ca5c286980fc545"
# These two files implement the verification-only correction. Everything else
# in the recorded Step 09 tree must still match the evidence commit.
VERIFICATION_FILES = {"checks/verify_evidence.py", "checks/test_step09.py"}


class IntegrityError(RuntimeError):
    """The completed evidence could not be authenticated."""


def git(*args):
    try:
        return subprocess.check_output(["git", "--no-replace-objects", *args], cwd=ROOT)
    except (OSError, subprocess.CalledProcessError) as error:
        raise IntegrityError(f"Git provenance check failed: {' '.join(args)}") from error


def verify_digest(path, expected):
    if not path.is_file():
        raise IntegrityError(f"Required evidence is missing: {path}")
    if audit.digest(path) != expected:
        raise IntegrityError(f"Fingerprint mismatch: {path}")


def manifest(path):
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise IntegrityError(f"Invalid manifest: {path}")
    return value


def git_paths(*args):
    return set(git(*args).decode().rstrip("\0").split("\0")) - {""}


def verify_committed():
    """Verify the frozen tree and recorded outputs on the evidence commit or a descendant."""
    try:
        return _verify_committed()
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise IntegrityError("Invalid or inaccessible Step 09 evidence") from error


def _verify_committed():
    final_path = OUT / "final_manifest.json"
    verify_digest(final_path, FINAL_MANIFEST_SHA256)
    final = manifest(final_path)
    selection = HERE / "selection_lock.json"
    verify_digest(selection, final["lock_sha256"])
    lock = manifest(selection)
    initial_path = OUT / "initial_integrity.json"
    verify_digest(initial_path, lock["initial_audit_sha256"])
    initial = manifest(initial_path)

    historical = lock["head"]
    if historical != initial["head"] or historical != final["head"]:
        raise IntegrityError("Historical commit disagrees across the manifests")
    for revision in (historical, EVIDENCE_COMMIT):
        if git("rev-parse", "--verify", f"{revision}^{{commit}}").decode().strip() != revision:
            raise IntegrityError(f"Expected an exact Git commit: {revision}")
    head = git("rev-parse", "--verify", "HEAD^{commit}").decode().strip()
    git("merge-base", "--is-ancestor", historical, head)
    git("merge-base", "--is-ancestor", historical, EVIDENCE_COMMIT)
    git("merge-base", "--is-ancestor", EVIDENCE_COMMIT, head)

    scope = HERE.relative_to(ROOT).as_posix()
    allowed = {f"{scope}/{name}" for name in VERIFICATION_FILES}
    protected = initial["protected"]
    committed_changes = git_paths("diff", "--name-only", "--no-renames", "-z", EVIDENCE_COMMIT, head)
    changed = (committed_changes & protected.keys()) | {
        name for name in committed_changes - allowed if name.startswith(f"{scope}/")
    }
    if changed:
        raise IntegrityError(f"Committed protected changes: {', '.join(sorted(changed))}")

    # Read the historical research tree directly, so index flags cannot hide
    # a changed working copy of an auxiliary script outside source_sha256.
    frozen = git_paths("ls-tree", "-r", "--name-only", "-z", EVIDENCE_COMMIT, "--", scope)
    if f"{scope}/selection_lock.json" not in frozen:
        raise IntegrityError("Selection lock absent from the committed research tree")
    local_paths = git_paths("ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", scope)
    if unexpected := local_paths - frozen - allowed:
        raise IntegrityError(f"Unexpected research files: {', '.join(sorted(unexpected))}")
    for name in sorted(frozen - allowed):
        if git("show", f"{EVIDENCE_COMMIT}:{name}") != (ROOT / name).read_bytes().replace(b"\r\n", b"\n"):
            raise IntegrityError(f"Committed research source mismatch: {name}")

    for name, expected in protected.items():
        verify_digest(ROOT / name, expected)
    for name, expected in lock["source_sha256"].items():
        verify_digest(ROOT / name, expected)
    verify_digest(OUT / "historical_objects.json", lock["historical_object_search_sha256"])
    for name, expected in final["generated_sha256"].items():
        verify_digest(OUT / name, expected)
    return lock


if __name__ == "__main__":
    verify_committed()
    print("Committed Step 09 evidence verified.")
