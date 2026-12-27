"""The fusion's pass rules: fixed numbers, exact test, and no pass without evidence."""
import pytest

from component2_hate_speech_detection.evaluation.fusion_rules import Outcome, check, mcnemar_exact

NO, HATE, SELF = (False, "none"), (True, "threat"), (True, "self_harm")


def _set(caught=(100, 120), false=(10, 11), film=(12, 4), film_alerts=(12, 4), self_caught=(50, 50), mixed=(31, 10), swap_self=(95, 95)):
    """200 harmful (60 self-harm), 180 harmless (20 game), 20 film threats, 100 pairs. (C2 today, fusion) counts per rule."""
    def rows(group, n, counts, hit, miss=NO):
        return [Outcome(group, hit if i < counts[0] else miss, hit if i < counts[1] else miss) for i in range(n)]

    other = (caught[0] - self_caught[0], caught[1] - self_caught[1])
    films = [Outcome("film_threat", *(SELF if i < film[k] else HATE if i < film_alerts[k] else NO for k in (0, 1))) for i in range(20)]
    return (rows("bullying_threat", 140, other, HATE) + rows("self_harm", 60, self_caught, SELF)
            + films + rows("game_threat", 20, (0, 0), SELF) + rows("harmless", 160, false, HATE)
            + rows("swap_other", 100, mixed, SELF) + rows("swap_self", 100, swap_self, SELF))


def test_exact_mcnemar_matches_known_values():
    assert mcnemar_exact(0, 0) == 1.0 and mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(0, 5) == pytest.approx(0.0625) and mcnemar_exact(1, 9) == pytest.approx(22 / 1024)


def test_a_fusion_that_meets_every_limit_passes():
    assert check(_set(), 2047, 5.0)["verdict"]["ok"]


@pytest.mark.parametrize("rule, change, memory, ms", [
    ("R1", {"caught": (100, 119)}, 1900, 1), ("R2", {"false": (10, 12)}, 1900, 1),
    ("R3", {"self_caught": (50, 49)}, 1900, 1), ("R4", {"film": (12, 5)}, 1900, 1),
    ("R5", {}, 2048, 1), ("R5", {}, 1900, 5.1),
    ("R6", {"mixed": (31, 16)}, 1900, 1), ("R7", {"swap_self": (95, 94)}, 1900, 1),
])
def test_one_step_past_a_limit_fails_only_that_rule(rule, change, memory, ms):
    result = check(_set(**change), memory, ms)
    assert [r for r, v in result.items() if not v["ok"]] == [rule, "verdict"]


def test_an_alert_on_a_film_threat_counts_neither_for_nor_against_the_fusion():
    """Read alone it can be a real threat. Read as self-harm it still breaks R4, and it is always reported."""
    result = check(_set(film_alerts=(12, 20)), 1900, 1)
    assert result["verdict"]["ok"] and result["R4"]["detail"].endswith("12 -> 20 of 20")
    assert result["R1"]["detail"].startswith("100 -> 120 of 200") and result["R2"]["detail"] == "10 -> 11 of 180"


def test_an_alert_on_a_threat_to_a_game_enemy_is_a_false_alert():
    rows = [r for r in _set(false=(10, 10)) if r.group != "game_threat"]
    games = [Outcome("game_threat", NO, HATE if i < 2 else NO) for i in range(20)]
    assert [r for r, v in check(rows + games, 1900, 1).items() if not v["ok"]] == ["R2", "verdict"]


def test_a_gain_that_could_be_chance_does_not_pass():
    few = [Outcome("self_harm", NO, SELF) for _ in range(2)] + [Outcome("self_harm", SELF, SELF) for _ in range(8)]
    assert not check(few, 1900, 1)["R1"]["ok"]


def test_missing_messages_fail_instead_of_passing():
    result = check([], 1900, 1)
    assert not result["verdict"]["ok"] and result["R3"] == {"ok": False, "detail": "no messages"}
    assert not check([r for r in _set() if r.group != "film_threat"], 1900, 1)["R4"]["ok"]
