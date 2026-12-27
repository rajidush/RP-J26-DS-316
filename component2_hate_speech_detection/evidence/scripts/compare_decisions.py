"""Does a code change alter any C2 decision? Record the decisions of two versions, then compare them.

    git archive <commit> component2_hate_speech_detection docs/interface-contracts | tar -x -C <folder>
    python compare_decisions.py record --root <folder>  --out before.json
    python compare_decisions.py record --root <repo>    --out after.json
    python compare_decisions.py compare before.json after.json --out result.json

The messages are the 288 child-context texts of step 9, each at ages 9, 12 and 15 (864 decisions).
The files hold case numbers and decisions only, never the message text.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
AGES = (9, 12, 15)


def record(root: Path, models: Path, out: Path) -> None:
    sys.path.insert(0, str(root))
    from component2_hate_speech_detection.src.engine import onnx_backend

    onnx_backend.MODELS_DIR = models  # an older checkout has no models of its own
    from component2_hate_speech_detection.evaluation.step9 import child_items
    from component2_hate_speech_detection.src.engine.analyzer import Analyzer

    analyzer, decisions = Analyzer(), {}
    analyzer.scorer.warm_up()
    for i, item in enumerate(child_items()):
        for age in AGES:
            v = analyzer.analyze_text(item.text, age)
            decisions[f"{item.dataset}/{item.split}/{i}/age{age}"] = [v.rung, v.top_category, v.p, v.urgent]
    lines = ",\n".join(f"  {json.dumps(k)}: {json.dumps(d)}" for k, d in decisions.items())  # one decision per line
    out.write_text(f'{{"engine": {json.dumps(analyzer.model_pack_version)},\n "decisions": {{\n{lines}\n}}}}\n', encoding="utf-8")
    print(f"{len(decisions)} decisions from {root} -> {out}")


def compare(before: Path, after: Path, out: Path) -> None:
    a, b = (json.loads(p.read_text(encoding="utf-8")) for p in (before, after))
    x, y = a["decisions"], b["decisions"]
    changed = [k for k in x if x[k] != y.get(k)]
    result = {"same_cases": list(x) == list(y), "same_engine": a["engine"] == b["engine"], "decisions": len(x),
              "alerts_before": sum(d[0] != "L0" for d in x.values()), "changed": len(changed), "changed_cases": changed}
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("record")
    r.add_argument("--root", type=Path, default=REPO)
    r.add_argument("--models", type=Path, default=REPO / "component2_hate_speech_detection" / "models" / "onnx")
    r.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("compare")
    c.add_argument("before", type=Path)
    c.add_argument("after", type=Path)
    c.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "record":
        record(args.root.resolve(), args.models.resolve(), args.out)
    else:
        compare(args.before, args.after, args.out)


if __name__ == "__main__":
    main()
