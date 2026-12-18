"""Select Function 1 parent guidance from already-validated evidence.

The reliability gates stay in ``ui/emotional_evidence.py``. This module only reads
their result (``reason`` and ``model_feature``) and the report's trend, then picks
predefined wording. Anything short of a supported match gets the neutral text.
"""

from ui import parent_guidance_templates as templates

SPECIFIC_REASONS = frozenset({"supported", "narrow_specific_attribution"})
SPECIFIC, GENERAL, NEUTRAL = "specific", "general", "neutral"


def _supported_pattern(view, report):
    """The model pattern, only when the validated view and the report agree on it."""
    if view.get("reason") not in SPECIFIC_REASONS or not report.get("enough_data"):
        return None
    target = view.get("model_feature")
    explanation = (report.get("xai") or {}).get("pattern") or {}
    pattern = report.get("current_pattern")
    if (pattern in templates.PATTERN_EMOTION and explanation.get("pattern") == pattern
            and templates.PATTERN_EMOTION[pattern] == target):
        return pattern
    return None


def _reliable_trend(report):
    """The trend name when the trend classifier and its explanation agree, else None."""
    trend = report.get("trend")
    explained = (report.get("xai") or {}).get("trend") or {}
    if (trend in templates.TREND_ACTION and explained.get("status") == trend
            and report.get("severity_change") is not None):
        return trend
    return None


def select(view, report):
    """Return ``(advice, question, tier)`` for a validated Function 1 view."""
    pattern = _supported_pattern(view, report)
    if pattern is None:
        return templates.NEUTRAL_ADVICE, templates.NEUTRAL_QUESTION, NEUTRAL
    advice = templates.PATTERN_ADVICE[pattern]
    trend = _reliable_trend(report)
    # A narrow (plurality-only) match supports the pattern but not trend-specific wording.
    if trend is None or view.get("reason") != "supported":
        return advice, templates.GENERAL_QUESTION, GENERAL
    question = templates.EMOTION_QUESTION[templates.PATTERN_EMOTION[pattern]]
    return f"{advice} {templates.TREND_ACTION[trend]}", question, SPECIFIC
