"""The fusion's pass rules: fixed numbers, exact test, and no pass without evidence."""
import pytest

from component2_hate_speech_detection.evaluation.fusion_rules import Outcome, check, mcnemar_exact

NO, HATE, SELF = (False, "none"), (True, "threat"), (True, "self_harm")


def _set(caught=(100, 120), false=(10, 12), film=(12, 4), self_caught=(50, 50), mixed=(31, 10), swap_self=(95, 95)):
    """200 harmful (60 self-harm), 200 harmless (40 film), 100 pairs. (C2 today, fusion) counts per rule."""
    def rows(group, n, counts, hit, miss=NO):
        return [Outcome(group, hit if i < counts[0] else miss, hit if i < counts[1] else miss) for i in range(n)]

    other = (caught[0] - self_caught[0], caught[1] - self_caught[1])
    return (rows("bullying_threat", 140, other, HATE) + rows("self_harm", 60, self_caught, SELF)
            + rows("film_game", 40, film, SELF) + rows("harmless", 160, (false[0], false[1] + film[0] - film[1]), HATE)
            + rows("swap_other", 100, mixed, SELF) + rows("swap_self", 100, swap_self, SELF))


def test_exact_mcnemar_matches_known_values():
    assert mcnemar_exact(0, 0) == 1.0 and mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(0, 5) == pytest.approx(0.0625) and mcnemar_exact(1, 9) == pytest.approx(22 / 1024)


def test_a_fusion_that_meets_every_limit_passes():
    assert check(_set(), 2047, 5.0)["verdict"]["ok"]


@pytest.mark.parametrize("rule, change, memory, ms", [
    ("R1", {"caught": (100, 119)}, 1900, 1), ("R2", {"false": (10, 13)}, 1900, 1),
    ("R3", {"self_caught": (50, 49)}, 1900, 1), ("R4", {"film": (12, 5)}, 1900, 1),
    ("R5", {}, 2048, 1), ("R5", {}, 1900, 5.1),
    ("R6", {"mixed": (31, 16)}, 1900, 1), ("R7", {"swap_self": (95, 94)}, 1900, 1),
])
def test_one_step_past_a_limit_fails_only_that_rule(rule, change, memory, ms):
    result = check(_set(**change), memory, ms)
    assert [r for r, v in result.items() if not v["ok"]] == [rule, "verdict"]


def test_a_gain_that_could_be_chance_does_not_pass():
    few = [Outcome("self_harm", NO, SELF) for _ in range(2)] + [Outcome("self_harm", SELF, SELF) for _ in range(8)]
    assert not check(few, 1900, 1)["R1"]["ok"]


def test_missing_messages_fail_instead_of_passing():
    result = check([], 1900, 1)
    assert not result["verdict"]["ok"] and result["R3"] == {"ok": False, "detail": "no messages"}
