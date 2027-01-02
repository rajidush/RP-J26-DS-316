import { ServiceError } from "@/services/dashboardService";
import {
  EMOTIONS, type ActivityDay, type AvatarStyle, type BehaviorDay, type ChildProfile, type DateRange,
  type EducatorSession, type EmotionalAssessment, type NotificationKind, type ParentSettings, type SafetyNotification,
} from "@/types";

/**
 * Checks API responses before they reach the UI. A record that cannot be read makes its request fail, so the UI says
 * that the information is unavailable. Dropping the record instead could hide an alert. Optional or coded values
 * that the UI can word neutrally, such as an unknown urgency, are let through.
 */
type Fields = Record<string, unknown>;

function check(valid: boolean): asserts valid {
  if (!valid) throw new ServiceError("The monitoring service sent information that could not be read.");
}

function fields(value: unknown): Fields {
  check(typeof value === "object" && value !== null && !Array.isArray(value));
  return value as Fields;
}

const isText = (value: unknown): value is string => typeof value === "string";
const isId = (value: unknown): value is string => isText(value) && value !== "";
const isDate = (value: unknown): value is string =>
  isText(value) && /^\d{4}-\d{2}-\d{2}$/.test(value) && !Number.isNaN(Date.parse(value));
const isCount = (value: unknown) => Number.isInteger(value) && (value as number) >= 0;
const oneOf = (values: readonly string[], value: unknown) => isText(value) && values.includes(value);

/** Records for children that were not asked for are ignored, so that every count and list covers the same children. */
export function parseRecords<T extends { childId: string }>(value: unknown, childIds: string[], parse: (item: unknown) => T): T[] {
  check(Array.isArray(value));
  return value.map(parse).filter((item) => childIds.includes(item.childId));
}

export function parseWindow(value: unknown): DateRange {
  const range = fields(value);
  check(isDate(range.start) && isDate(range.end) && range.start <= range.end);
  return { start: range.start, end: range.end };
}

export function parseChild(value: unknown): ChildProfile {
  const child = fields(value);
  check(isId(child.id));
  const device = child.device as ChildProfile["device"] | undefined;
  return {
    id: child.id,
    name: isText(child.name) && child.name.trim() ? child.name : "Unnamed child",
    age: typeof child.age === "number" && Number.isFinite(child.age) ? child.age : null,
    // ChildAvatar draws a default for a style that it does not know.
    avatar: child.avatar as AvatarStyle,
    dailyLimitMinutes: typeof child.dailyLimitMinutes === "number" ? child.dailyLimitMinutes : null,
    device: typeof device === "object" ? device : null,
  };
}

export function parseChildren(value: unknown): ChildProfile[] {
  check(Array.isArray(value));
  return value.map(parseChild);
}

export function parseSession(value: unknown): EducatorSession {
  const session = fields(value);
  check(isId(session.sessionId) && isId(session.childId) && oneOf(EMOTIONS, session.emotionalState)
    && typeof session.escalationFlag === "boolean"
    && isText(session.timestamp) && isDate(session.timestamp.slice(0, 10)));
  return session as unknown as EducatorSession;
}

export function parseBehavior(value: unknown): BehaviorDay {
  const day = fields(value);
  check(isId(day.childId) && isDate(day.date) && oneOf(["typical", "unusual", "insufficient"], day.status));
  return { ...day, explanation: day.explanation ?? null } as BehaviorDay;
}

export function parseActivity(value: unknown): ActivityDay {
  const day = fields(value);
  check(isId(day.childId) && isDate(day.date));
  return day as unknown as ActivityDay;
}

const KINDS: NotificationKind[] = ["urgent", "flagged", "behavior"];

export function parseNotification(value: unknown): SafetyNotification {
  const item = fields(value);
  check(isId(item.id) && isId(item.childId) && isDate(item.date) && oneOf(KINDS, item.kind));
  return {
    ...item, time: isText(item.time) ? item.time : null, summary: isText(item.summary) ? item.summary : undefined,
  } as SafetyNotification;
}

export function parseAssessment(value: unknown): EmotionalAssessment {
  const item = fields(value);
  const counts = fields(item.counts);
  check(isId(item.childId) && isDate(item.periodStart) && isDate(item.periodEnd)
    && EMOTIONS.every((emotion) => isCount(counts[emotion]))
    && (item.pattern == null || isText(item.pattern)) && isText(item.change) && isText(item.guidance));
  return {
    ...item, patternSupported: item.patternSupported === true,
    supportingValue: Number.isFinite(item.supportingValue) ? item.supportingValue : null,
  } as EmotionalAssessment;
}

const SWITCHES = ["showSessionSummaries", "hideSensitiveReasons", "showUrgentBadge", "notifyUrgent", "notifyFlagged", "weeklySummary"];

export function parseSettings(value: unknown): ParentSettings {
  const settings = fields(value);
  check(isText(settings.displayName) && SWITCHES.every((key) => typeof settings[key] === "boolean"));
  return settings as unknown as ParentSettings;
}
