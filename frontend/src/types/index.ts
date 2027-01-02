/**
 * Domain types for the parent dashboard.
 *
 * `EducatorSession` mirrors docs/interface-contracts/comp3_to_comp4.schema.json in
 * camelCase. The other types are proposals for data the future API would return.
 */

/** ISO calendar date, e.g. "2026-12-28". */
export type IsoDate = string;
export type ChildId = string;

export const EMOTIONS = ["calm", "defensive", "distressed", "unclear"] as const;
export type Emotion = (typeof EMOTIONS)[number];

export type RiskLevel = "low" | "moderate" | "high";
export type UrgentReason = "none" | "self_harm" | "harm_to_others" | "acute_distress";

export interface EducatorSession {
  sessionId: string;
  childId: ChildId;
  /** Local date-time, e.g. "2026-12-28T22:50". */
  timestamp: string;
  riskLevel: RiskLevel;
  emotionalState: Emotion;
  selfRegulationShown: boolean;
  escalationFlag: boolean;
  dialogueTurns: number;
  /** Redacted, parent-safe summary. Never the child's own words. */
  dialogueSummary?: string;
  /** Absent means the urgency is unknown. It does not mean "none". */
  urgentReason?: UrgentReason;
}

/* ---- Function 1: emotional pattern ---- */

export type EmotionalPattern = "Calm / reflective" | "Withdrawn / unclear" | "Defensive" | "Distressed";
export type EmotionalTrend = "stable" | "improving" | "worsening" | "not enough data";

/** `reason` from ui/emotional_evidence.py: what the evidence rules decided. Unknown values get neutral wording. */
export type EvidenceReason =
  | "supported" | "narrow_specific_attribution" | "interaction_specific_attribution" | "interaction_driven"
  | "insufficient_observations" | "invalid_numerics" | "tied_match" | "limited_recent_evidence" | "limited_sample"
  | "mixed_or_opposing";

/** Component 4, Function 1. Every field is taken from its output; the UI adds no conclusion. */
export interface EmotionalAssessment {
  childId: ChildId;
  /** A 14-day window counted from the child's first session, so it can end after the latest record. */
  periodStart: IsoDate;
  periodEnd: IsoDate;
  counts: Record<Emotion, number>;
  /** The model's match. Only shown to parents when `patternSupported` is true. */
  pattern: EmotionalPattern | null;
  patternSupported: boolean;
  reason: EvidenceReason;
  trend: EmotionalTrend;
  /** The detail that supported the match, when the evidence rules named one. */
  supportingFeature: string | null;
  supportingValue: number | null;
  /** Parent wording chosen by Component 4. */
  change: string;
  guidance: string;
  guidanceTier: "specific" | "general" | "neutral";
}

/* ---- Function 2: behavioral anomaly ---- */

/** "insufficient" is a day that could not be assessed. It is never "typical". */
export type BehaviorStatus = "typical" | "unusual" | "insufficient";
/** The only groups that the SHAP and LIME explanations can name. */
export type ActivityGroup = "Screen activity" | "Language activity" | "Calendar context";

/** `Review` from behavioral_explanation_reliability.py. */
export interface BehaviorExplanationReview {
  status: "supported" | "limited" | "conflicting" | "invalid" | "insufficient_data";
  /** The group that SHAP pointed to; null unless `status` is "supported". */
  group: ActivityGroup | null;
  /** LIME pointed to the same group. It confirms nothing more specific. */
  corroborated: boolean;
}

export interface BehaviorDay {
  childId: ChildId;
  date: IsoDate;
  status: BehaviorStatus;
  /** null when no explanation was produced. */
  explanation: BehaviorExplanationReview | null;
}

/* ---- Activity ---- */

export const DAY_PARTS = ["morning", "afternoon", "evening", "night"] as const;
export type DayPart = (typeof DAY_PARTS)[number];

export interface ActivityDay {
  childId: ChildId;
  date: IsoDate;
  /** null means not monitored. It does not mean zero. */
  screenMinutes: Record<DayPart, number> | null;
  /** null means language monitoring was unavailable that day. */
  languageFlags: number | null;
}

/* ---- Notifications ---- */

/** Urgent alerts, ordinary flagged sessions and behavior observations are never merged. */
export type NotificationKind = "urgent" | "flagged" | "behavior";

export interface SafetyNotification {
  id: string;
  kind: NotificationKind;
  childId: ChildId;
  date: IsoDate;
  /** "HH:mm", or null for an observation about a whole day. */
  time: string | null;
  /** For behavior observations this only sets the display order: Component 4 does not rate unusual days. */
  riskLevel: RiskLevel;
  /** Undefined when the record carries no urgency information. */
  urgentReason?: UrgentReason;
  summary?: string;
}

/* ---- Profiles and settings ---- */

export const AVATARS = ["short", "bob", "curly", "long"] as const;
export type AvatarStyle = (typeof AVATARS)[number];

export interface DeviceLink {
  deviceName: string;
  linkedOn: IsoDate;
}

export interface ChildProfile {
  id: ChildId;
  name: string;
  /** null when the record carries no usable age. */
  age: number | null;
  avatar: AvatarStyle;
  /** Only ever a value that a parent entered. null when none is set; never assume a default. */
  dailyLimitMinutes: number | null;
  /** null when no device is linked. */
  device: DeviceLink | null;
}

export type ChildProfileInput = Pick<ChildProfile, "name" | "avatar" | "dailyLimitMinutes"> & { age: number };

export interface ParentSettings {
  displayName: string;
  showSessionSummaries: boolean;
  hideSensitiveReasons: boolean;
  showUrgentBadge: boolean;
  notifyUrgent: boolean;
  notifyFlagged: boolean;
  weeklySummary: boolean;
}

/* ---- Queries ---- */

export interface DateRange {
  start: IsoDate;
  end: IsoDate;
}

export interface RecordQuery extends DateRange {
  childIds: ChildId[];
}
