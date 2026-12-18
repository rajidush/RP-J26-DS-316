"""Check that the parent-guidance change left models, XAI, thresholds and gates alone.

The new baseline is the commit the work started from. Earlier audit scripts
(function01_step09/audit.py) keep their own baselines and are not edited: they
compare ``ui/emotional_evidence.py`` with the earlier adoption commit, so that
particular comparison is expected to differ now and is superseded by this one.

Run from the repository root:  python -m component4_profiling_xai.experiments.parent_guidance_step10.verify
"""
import ast
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
BASELINE = "d70f883"  # main when branch c4/parent-guidance-improvements was created

# Everything the ML, XAI and reliability logic lives in, plus the frozen UI services.
UNCHANGED_TREES = ("component4_profiling_xai/src", "component4_profiling_xai/models")
UNCHANGED_FILES = ("ui/services.py", "ui/parent_guidance_view.py", "ui/overview_summary.py",
                   "ui/dashboard_pages/emotional_pattern.py")
# Evidence gates that must stay byte-identical inside the edited modules.
UNCHANGED_FUNCTIONS = {
    "ui/emotional_evidence.py": ("_original_validation", "_refine", "_counts", "parent_report"),
    "ui/legacy_pages/_behavioral_upgrade.py": ("explanation_text", "temporal_text", "recent_behavior"),
}
EXPECTED_CHANGED = ("ui/emotional_evidence.py", "ui/legacy_pages/_behavioral_upgrade.py")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def baseline_text(name):
    return git("show", f"{BASELINE}:{name}").decode("utf-8").replace("\r\n", "\n")


def current_text(name):
    return (ROOT / name).read_bytes().decode("utf-8").replace("\r\n", "\n")


def function_source(text, name):
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(text, node)
    raise LookupError(name)


def tracked(prefix):
    listing = git("ls-tree", "-r", "--name-only", BASELINE, prefix).decode().split()
    return [name for name in listing if not name.endswith(".pyc")]


def verify():
    problems, digests = [], {}
    paths = [name for tree in UNCHANGED_TREES for name in tracked(tree)] + list(UNCHANGED_FILES)
    for name in paths:
        # `git diff` ignores checkout line-ending conversion, unlike a raw byte compare.
        differs = subprocess.run(["git", "diff", "--quiet", BASELINE, "--", name], cwd=ROOT).returncode
        if differs or not (ROOT / name).is_file():
            problems.append(f"changed or missing: {name}")
        digests[name] = sha256(git("show", f"{BASELINE}:{name}")).hexdigest()
    for name, functions in UNCHANGED_FUNCTIONS.items():
        before, after = baseline_text(name), current_text(name)
        for function in functions:
            if function_source(before, function) != function_source(after, function):
                problems.append(f"{name}:{function} changed")
    for name in EXPECTED_CHANGED:
        if baseline_text(name) == current_text(name):
            problems.append(f"expected a reviewed change in {name}")
    return {"baseline": BASELINE, "files_checked": len(digests), "problems": problems}


if __name__ == "__main__":
    result = verify()
    print(json.dumps(result, indent=2))
    sys.exit(1 if result["problems"] else 0)
