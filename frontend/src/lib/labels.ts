import type {
  AvatarStyle, BehaviorStatus, Emotion, NotificationKind, RiskLevel,
  SafetyNotification, UrgentReason,
} from "@/types";
import { hasUnknownUrgency } from "@/lib/derive";

/** All parent-facing wording for coded values lives here. */

export const EMOTION_LABEL: Record<Emotion, string> = {
  calm: "Calm", defensive: "Defensive", distressed: "Distressed", unclear: "Unclear",
};
export const EMOTION_COLOR: Record<Emotion, string> = {
  calm: "#16a34a", defensive: "#f5b800", distressed: "#ef4444", unclear: "#a3a6bd",
};
export const EMOTION_HELP: Record<Emotion, string> = {
  calm: "Responses were recorded as settled or open to talking.",
  defensive: "Responses were recorded as guarded or unwilling to share.",
  distressed: "Responses were recorded as showing upset or worry.",
  unclear: "There was not enough in the responses to choose a category.",
};

export const RISK_LABEL: Record<RiskLevel, string> = { low: "Low", moderate: "Moderate", high: "High" };

export type NamedUrgentReason = Exclude<UrgentReason, "none">;

/**
 * Alerts describe what was detected or recorded. They never state what a child intends,
 * feels in general or has been diagnosed with.
 */
export const URGENT_TITLE: Record<NamedUrgentReason, string> = {
  self_harm: "Self-harm related content",
  harm_to_others: "Content about harming others",
  acute_distress: "Strong distress recorded in a session",
};
const URGENT_DESCRIPTION: Record<NamedUrgentReason, string> = {
  self_harm: "Wording related to self-harm was detected in this session. This describes the content, not what your child intends.",
  harm_to_others: "Wording about hurting someone was detected in this session. This describes the content, not what your child intends.",
  acute_distress: "Responses in this session were recorded as showing strong distress. This is about one session and is not a diagnosis.",
};

export const KIND_LABEL: Record<NotificationKind, string> = {
  urgent: "Urgent alert", flagged: "Flagged session", behavior: "Behavior observation",
};

/** False for "none", a missing value and any value outside the contract. */
export const isUrgentReason = (reason?: UrgentReason): reason is NamedUrgentReason =>
  typeof reason === "string" && Object.hasOwn(URGENT_TITLE, reason);

export function notificationTitle(item: SafetyNotification, hideReason = false): string {
  if (item.kind === "behavior") return "Unusual activity";
  if (item.kind === "flagged") return "Session flagged for review";
  return hideReason || !isUrgentReason(item.urgentReason) ? "Urgent safety concern" : URGENT_TITLE[item.urgentReason];
}

export function notificationDescription(item: SafetyNotification, hideReason = false): string {
  if (item.kind === "behavior") return "The AI detected an unusual pattern in this day's activity records. This is not proof of harmful behaviour.";
  if (item.kind === "flagged") {
    if (isUrgentReason(item.urgentReason)) return "This session was flagged for a parent to review. Its record also gives an urgent reason, so please look at it as soon as you can.";
    return hasUnknownUrgency(item)
      ? "This session was flagged for a parent to review. The record does not say whether it was urgent, so please look at it soon."
      : "This session was flagged for a parent to review. It was not marked urgent.";
  }
  return hideReason || !isUrgentReason(item.urgentReason)
    ? "This session was marked urgent. Please check in with your child as soon as you can."
    : URGENT_DESCRIPTION[item.urgentReason];
}

export const BEHAVIOR_LABEL: Record<BehaviorStatus, string> = {
  typical: "No unusual activity",
  unusual: "Unusual activity",
  insufficient: "Not enough information",
};
export const BEHAVIOR_DESCRIPTION: Record<BehaviorStatus, string> = {
  typical: "The AI checked these records and detected no unusual pattern. It cannot tell you whether your child is safe.",
  unusual: "The AI detected an unusual pattern in these records. This is not proof of harmful behaviour.",
  insufficient: "Too little was recorded to check this day. This does not mean that nothing unusual happened.",
};
export const AVATAR_LABEL: Record<AvatarStyle, string> = {
  short: "Short hair", bob: "Bob", curly: "Curly hair", long: "Long hair",
};

export const ageLabel = (age: number | null) => (age === null ? "Age not recorded" : `${age} years`);

export const plural = (count: number, one: string, many = `${one}s`) => `${count} ${count === 1 ? one : many}`;
