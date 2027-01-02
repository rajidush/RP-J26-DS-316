import { formatRange } from "@/lib/dates";
import type { BehaviorOverview } from "@/lib/derive";
import { EMOTION_LABEL, plural } from "@/lib/labels";
import { EMOTIONS, type Emotion, type EmotionalAssessment, type EmotionalPattern } from "@/types";

/**
 * Overview sentences. Emotional sessions and behavior days are different units from
 * different assessments, so no sentence here mentions both.
 */

const emotionCounts = (counts: Record<Emotion, number>) =>
  EMOTIONS.map((emotion) => `${counts[emotion]} ${EMOTION_LABEL[emotion].toLowerCase()}`).join(", ");

export function sessionSummary(counts: Record<Emotion, number>): string {
  const total = EMOTIONS.reduce((sum, emotion) => sum + counts[emotion], 0);
  return total
    ? `${plural(total, "session was", "sessions were")} recorded: ${emotionCounts(counts)}.`
    : "No sessions were recorded in these dates, so there are no responses to summarise.";
}

/** A pattern is named only when Component 4's evidence rules support it. */
export function patternHeadline(assessment?: EmotionalAssessment): string {
  if (!assessment?.pattern || assessment.reason === "insufficient_observations") return "Not enough information to describe a pattern";
  return assessment.patternSupported
    ? `Closest match: ${assessment.pattern}`
    : "The records do not support a specific emotional pattern";
}

const PATTERN_EMOTION: Record<EmotionalPattern, Emotion> = {
  "Calm / reflective": "calm", Defensive: "defensive", Distressed: "distressed", "Withdrawn / unclear": "unclear",
};

/**
 * Words the evidence decision made in ui/emotional_evidence.py. Only the reason "supported" supports a pattern there,
 * so no other reason may say that something supported a pattern match.
 */
export function patternReason({ counts, pattern, reason, supportingFeature, supportingValue }: EmotionalAssessment): string {
  const total = EMOTIONS.reduce((sum, emotion) => sum + counts[emotion], 0);
  const emotion = pattern && PATTERN_EMOTION[pattern];
  const share = emotion && `${counts[emotion]} of ${plural(total, "session")} were recorded as ${EMOTION_LABEL[emotion].toLowerCase()}.`;
  const notEnough = "the recorded responses do not provide enough evidence to support a specific emotional pattern.";
  if (reason === "supported" && share) return `${share} That share supported the AI's pattern match.`;
  if (reason === "narrow_specific_attribution" && share) {
    return `${share} This was the most common response, but ${notEnough}`;
  }
  if (reason === "interaction_specific_attribution" && supportingValue !== null) {
    const detail = supportingFeature === "mean_turns"
      ? `Conversation length was considered (an average of ${supportingValue.toFixed(1)} turns per session)`
      : `Words that can suggest thinking about what to do differently were considered (found in ${Math.round(supportingValue * total)} of ${plural(total, "session")})`;
    return `${detail}, but ${notEnough}`;
  }
  if (reason === "interaction_driven") return `Details other than the recorded responses were considered, but ${notEnough}`;
  if (reason === "insufficient_observations") return "There are too few sessions to describe a pattern, so only the counts are shown.";
  return "The evidence does not support a specific explanation, so only the counts are shown.";
}

export const assessmentPeriod = (assessment: EmotionalAssessment) =>
  formatRange({ start: assessment.periodStart, end: assessment.periodEnd });

const unchecked = (days: number) =>
  `${plural(days, "day")} could not be checked because too little was recorded.`;

export function behaviorSummary({ assessed, unusual, insufficient }: BehaviorOverview): string {
  if (!assessed) return "There was not enough information to check for unusual activity in these dates.";
  const result = unusual.length
    ? `Unusual activity was found on ${unusual.length} of ${plural(assessed, "checked day")}.`
    : `No unusual activity was found on ${plural(assessed, "checked day")}.`;
  return insufficient ? `${result} ${unchecked(insufficient)}` : result;
}

/** What to say when no day was marked as unusual. "Not checked" is never worded as "nothing found". */
export function noExplanation({ assessed, insufficient }: BehaviorOverview): { title: string; text: string } {
  if (!assessed) {
    return {
      title: "Explanation unavailable",
      text: "Too little was recorded to check these dates. This does not mean that nothing unusual happened.",
    };
  }
  return insufficient
    ? {
        title: "No unusual activity on the days we could check",
        text: `There is nothing to explain for those days. ${unchecked(insufficient)} We cannot say whether anything unusual happened then.`,
      }
    : {
        title: "No unusual activity found",
        text: "The AI checked every day in these dates and detected no unusual pattern, so there is nothing to explain.",
      };
}
