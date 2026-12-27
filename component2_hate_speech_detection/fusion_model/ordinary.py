"""The average harmless message, so that the app can say what is special about a message.

    python -m component2_hate_speech_detection.fusion_model.ordinary     # writes ordinary_message.json, a few seconds

A weight times a score says little alone: a model that finds nothing also moves the sum. So the app compares a message
with the average of the typed harmless child-style training messages, the same ones that set the alert levels.
The file holds only averages of scores. It is used to explain an answer, never to make one.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .compare import level_rows, load_rows, models_ran
from .frozen import MAIN, VERSIONS
from .methods import matrix

ORDINARY = Path(__file__).with_name("ordinary_message.json")


def main() -> None:
    names = json.loads(VERSIONS[MAIN].read_text(encoding="utf-8"))["names"]
    train = [r for r in load_rows() if r["split"] == "train" and models_ran(r)]
    rows = [train[i]["signals"] for i in level_rows(train)]
    average = np.hstack(matrix(rows, names)).astype(np.float64).mean(0)
    ORDINARY.write_text(json.dumps({"messages": len(rows), "names": names, "average": [round(float(v), 5) for v in average]},
                                   indent=1) + "\n", encoding="utf-8")
    print(f"average of {len(rows)} harmless messages, {len(average)} numbers -> {ORDINARY.name}")


if __name__ == "__main__":
    main()
