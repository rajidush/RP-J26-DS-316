"""Parent wording of the emotional evidence and the assessment period. The gates are not changed."""
import re

import pandas as pd
import pytest

from component4_profiling_xai.src import emotional_pattern as f1
from ui import emotional_evidence as evidence
from ui import overview_summary
from ui import parent_guidance_templates as templates
from ui.parent_guidance_view import emotional_explanation

SCOPE = ("2026-01-01", "2026-01-14")
COUNTS_ONLY = "Only the recorded counts are shown, without a specific explanation."


def snapshot(counts, values=(1, 0, 0, 0, 0, 0), *, cluster=1, margin=None, tied=False,
             stale=False, earlier=None, observed=(0, 0, 0, 0, 0.5, 5.0)):
    """Cluster 1 is the calm pattern, the first recorded label."""
    terms = [{"feature": name, "contribution": float(value), "observed_value": seen}
             for name, value, seen in zip(f1.FEATURES, values, observed)]
    pattern = {"assigned_cluster": cluster, "feature_contributions": terms, "equal_distance": tied,
               "distance_margin": float(sum(values)) if margin is None else margin}
    return {"report": {"enough_data": sum(counts) >= 3, "xai": {"pattern": pattern}},
            "counts": counts, "scope": SCOPE, "stale": stale, "earlier": earlier}


CASES = {
    "supported": (snapshot([4, 1, 0, 0]),
                  "4 of 5 sessions were recorded as calm. "
                  "This explanation is shown because that share supported the AI’s pattern match."),
    "narrow_specific_attribution": (snapshot([2, 1, 1, 1]), "This was the most common recorded response"),
    "interaction_specific_attribution": (snapshot([0, 4, 0, 0], (0, 0, 0, 0, 0, 1)),
                                         "Conversations averaged 5.0 turns. This explanation is shown because"),
    "interaction_driven": (snapshot([0, 4, 0, 0], (0, 0, 0, 0, 0, 1e-13)),
                           "Conversation details other than the recorded responses"),
    "insufficient_observations": (snapshot([2, 0, 0, 0]), "This is too few sessions to describe a pattern"),
    "limited_sample": (snapshot([3, 0, 0, 0]), COUNTS_ONLY),
    "invalid_numerics": (snapshot([4, 1, 0, 0], margin=9.0), COUNTS_ONLY),
    "tied_match": (snapshot([4, 1, 0, 0], tied=True), COUNTS_ONLY),
    "limited_recent_evidence": (snapshot([4, 1, 0, 0], stale=True), "5 sessions were recorded: 4 calm, 1 guarded"),
    "mixed_or_opposing": (snapshot([1, 4, 0, 0]), COUNTS_ONLY),
}


@pytest.mark.parametrize("reason", CASES)
def test_each_validated_reason_has_clear_wording(reason):
    snap, phrase = CASES[reason]
    view = evidence.validated_view(snap)
    assert view["reason"] == reason
    assert phrase in view["observation"]
    assert view["observation"].startswith("From 2026-01-01 to 2026-01-14, ")
    assert "model match" not in view["observation"]


@pytest.mark.parametrize("reason", CASES)
def test_wording_changes_only_text_and_keeps_every_gate_result(reason):
    snap = CASES[reason][0]
    gated = evidence._refine(snap, evidence._original_validation(snap))
    view = evidence.validated_view(snap)
    worded = {"observation", "temporal", "label", "guidance", "question", "guidance_tier", "specific_guidance"}
    assert {k: v for k, v in view.items() if k not in worded} == {
        k: v for k, v in gated.items() if k not in worded}


@pytest.mark.parametrize("reason", [r for r in CASES if r not in ("supported", "narrow_specific_attribution")])
def test_unsupported_evidence_stays_neutral_and_makes_no_emotional_claim(reason):
    view = evidence.validated_view(CASES[reason][0])
    assert (view["guidance"], view["question"]) == (templates.NEUTRAL_ADVICE, templates.NEUTRAL_QUESTION)
    assert not view["specific_explanation"] and view["label"] == "Recorded emotional observations"
    assert "that share supported" not in view["observation"]


def test_explanation_that_cannot_be_validated_says_so():
    text = emotional_explanation(evidence.validated_view(CASES["invalid_numerics"][0]))
    assert text.endswith(f"{COUNTS_ONLY} The available model explanation could not be checked "
                         "against the recorded information.")


def test_older_evidence_is_explained_once_without_contradiction():
    text = emotional_explanation(evidence.validated_view(CASES["limited_recent_evidence"][0]))
    assert text == ("From 2026-01-01 to 2026-01-14, 5 sessions were recorded: "
                    "4 calm, 1 guarded, 0 showing distress, 0 unclear. "
                    "This explanation is based on an earlier period; there is not enough recent evidence "
                    "to describe a current pattern.")


def test_older_period_is_still_stated_when_the_page_limitation_does_not_mention_it():
    text = emotional_explanation(evidence.validated_view(snapshot([4, 1, 0, 0], tied=True, stale=True)))
    assert COUNTS_ONLY in text and text.count("earlier period") == 1


def test_missing_explanation_is_not_described_as_too_few_sessions():
    view = evidence.validated_view(snapshot([4, 1, 0, 0], cluster=None))
    assert view["reason"] == "insufficient_observations"
    assert "An explanation of the AI’s pattern match is not available" in view["observation"]
    assert "too few" not in view["observation"]


def test_no_sessions_and_one_session():
    assert evidence.validated_view(snapshot([0, 0, 0, 0]))["observation"].startswith(
        "There are no recorded sessions yet")
    assert "1 session was recorded: 1 calm" in evidence.validated_view(snapshot([1, 0, 0, 0]))["observation"]


def test_language_flag_is_described_in_plain_words():
    text = evidence.validated_view(snapshot([0, 4, 0, 0], (0, 0, 0, 0, 1, 0)))["observation"]
    assert "2 of 4 sessions included words that can suggest thinking about what to do differently." in text


@pytest.mark.parametrize("earlier,phrase", [
    (None, "There are not enough comparable recorded sessions to tell whether anything has changed."),
    (([4, 1, 0, 0], "2025-12-01", "2025-12-14"), "showed no clear difference between the earlier and later periods."),
    (([0, 5, 0, 0], "2025-12-01", "2025-12-14"), "From 2025-12-01 to 2025-12-14, 0 of 5 sessions were recorded as calm."),
])
def test_change_wording(earlier, phrase):
    assert phrase in evidence.validated_view(snapshot([4, 1, 0, 0], earlier=earlier))["temporal"]


def test_wording_avoids_diagnostic_and_causal_claims():
    for snap, _ in CASES.values():
        text = emotional_explanation(evidence.validated_view(snap)).lower()
        assert not re.search(r"\b(diagnos\w*|disorder|depress\w*|anxi\w*|caused?|proves?)\b", text)


@pytest.mark.parametrize("scope,text", [
    (("2026-01-01", "2026-01-14"), "Assessment period: 2026-01-01 to 2026-01-14"),
    (("2026-01-01", "2026-01-01"), "Assessment date: 2026-01-01"),
    (("2026-01-01", ""), "Assessment period started: 2026-01-01"),
    (("", ""), ""),
])
def test_assessment_period_wording(scope, text):
    assert evidence.assessment_period(scope) == text


def test_overview_uses_the_shared_period_wording():
    data = pd.DataFrame([
        {"child_id": "a", "session_id": str(i), "timestamp": pd.Timestamp("2026-01-01T10:00Z"),
         "risk_level": "low", "escalation_flag": False, "emotional_state": "calm",
         "self_regulation_shown": False, "dialogue_turns": 2} for i in range(2)])
    scope = evidence.parent_report(data, "a")[2]
    assert overview_summary.emotional_summary(data, "a").period == evidence.assessment_period(scope) != ""
