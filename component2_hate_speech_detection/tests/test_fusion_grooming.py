"""The grooming rule of the text fusion: which checks must hold before it is adopted."""
import json

import numpy as np
import pytest

from component2_hate_speech_detection.fusion_model import grooming as g
from component2_hate_speech_detection.fusion_model.memes import TEXT_FUSION


def _method(grooming=33, false=3, self_harm=53, mix_ups=26) -> dict:
    return {"grooming_caught": f"{grooming}/60", "typed": {"false_alerts": f"{false}/135", "real_self_harm_as_self_harm": f"{self_harm}/64",
                                                           "swap_other_as_self_harm": f"{mix_ups}/60"}}


@pytest.mark.parametrize("change, ok", [({}, True), ({"grooming": 32}, False), ({"false": 4}, True), ({"false": 5}, False),
                                        ({"self_harm": 52}, False), ({"mix_ups": 13}, True), ({"mix_ups": 14}, False)])
def test_every_check_must_hold(change, ok):
    assert g.adopted(_method(**{"mix_ups": 3, **change}), _method())["all"] is ok


def test_only_typed_harmful_messages_are_counted():
    rows = [{"view": v, "source": s, "harmful": h} for v, s, h in (("typed", "c2_grooming", True), ("typed", "c2_grooming", True), ("screen", "c2_grooming", True),
                                                                   ("typed", "c2_grooming", False), ("typed", "c2_general", True), ("typed", "swap", True))]
    decided = [(True, "grooming"), (False, "grooming"), (True, "grooming"), (True, "grooming"), (True, "bullying_threat"), (True, "self_harm")]
    assert g.grooming_caught(rows, decided) == "1/2" and g.by_kind(rows, decided) == {"general": "1/1", "grooming": "1/2"}


def test_the_new_version_has_the_same_learned_numbers():
    if not g.FUSION.exists():
        pytest.skip("not made yet")
    old, new = (json.loads(p.read_text(encoding="utf-8")) for p in (TEXT_FUSION, g.FUSION))
    assert new["weights"] == old["weights"] and new["bias"] == old["bias"] and new["names"] == old["names"]
    assert new["keep_today"] == ["grooming"] and np.isfinite(new["levels"]).all() and new["levels"] != old["levels"]
