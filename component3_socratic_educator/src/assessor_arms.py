"""
The assessor arms by name (ticket 19): one place that builds each arm, shared by the controller's default
(config.DEFAULT_ASSESSOR), the Component 4 rescore and the classifier comparison. Building an arm loads no model;
the model arms load theirs on the first reply they label.
"""
from __future__ import annotations

from . import config
from .assessor import SessionAssessor

# In the analysis plan's tie-break order, most explainable first (section 6, step 3).
ARMS = ("rules", "off_the_shelf", "fine_tuned")


def make_assessor(name: str | None = None) -> SessionAssessor:
    """The arm called `name`, or config.DEFAULT_ASSESSOR's when no name is given."""
    name = config.DEFAULT_ASSESSOR if name is None else name
    if name == "rules":
        from .assessor import RulesAssessor
        return RulesAssessor()
    if name == "off_the_shelf":
        from .off_the_shelf_assessor import OffTheShelfAssessor
        return OffTheShelfAssessor()
    if name == "fine_tuned":
        from .finetuned_assessor import FineTunedAssessor
        return FineTunedAssessor()
    raise ValueError(f"no assessor arm {name!r}: choose one of {', '.join(ARMS)}")
