import type {
  BehaviorDay, DateRange, EducatorSession, Emotion, IsoDate, RiskLevel, SafetyNotification,
} from "@/types";
import { eachDay, shortDate } from "@/lib/dates";

/** Display summaries of recorded values. No model decision is made or changed here. */

export function countEmotions(sessions: EducatorSession[]): Record<Emotion, number> {
  const counts: Record<Emotion, number> = { calm: 0, defensive: 0, distressed: 0, unclear: 0 };
  for (const session of sessions) counts[session.emotionalState] += 1;
  return counts;
}

/** Whole percentages that always add up to 100 (largest remainder). */
export function percentages(values: number[]): number[] {
  const total = values.reduce((sum, value) => sum + value, 0);
  if (!total) return values.map(() => 0);
  const exact = values.map((value) => (value / total) * 100);
  const result = exact.map(Math.floor);
  const missing = 100 - result.reduce((sum, value) => sum + value, 0);
  exact
    .map((value, index) => ({ index, rest: value - Math.floor(value) }))
    .sort((a, b) => b.rest - a.rest || a.index - b.index)
    .slice(0, missing)
    .forEach(({ index }) => { result[index] += 1; });
  return result;
}

export interface EmotionBucket extends Record<Emotion, number> { label: string }

/** One bucket per day for short ranges, otherwise one per 7 days counted back from the end. */
export function emotionTrend(sessions: EducatorSession[], range: DateRange): EmotionBucket[] {
  const days = eachDay(range);
  const size = days.length > 10 ? 7 : 1;
  const buckets: EmotionBucket[] = [];
  for (let end = days.length; end > 0; end -= size) {
    const slice = days.slice(Math.max(0, end - size), end);
    const inside = sessions.filter((s) => slice.includes(s.timestamp.slice(0, 10)));
    const first = shortDate(slice[0]);
    buckets.unshift({
      label: slice.length === 1 ? first : `${first} – ${shortDate(slice[slice.length - 1])}`,
      ...countEmotions(inside),
    });
  }
  return buckets;
}

export interface BehaviorOverview {
  assessed: number;
  unusual: BehaviorDay[];
  insufficient: number;
  /** Status of the latest day in the range, unusual first when children differ. */
  latest: BehaviorDay["status"] | null;
  latestDate: IsoDate | null;
}

/** Child-days expected in the range but absent from the records count as insufficient. */
export function behaviorOverview(days: BehaviorDay[], childIds: string[], range: DateRange): BehaviorOverview {
  const assessedDays = days.filter((day) => day.status !== "insufficient");
  const unusual = assessedDays.filter((day) => day.status === "unusual").sort((a, b) => b.date.localeCompare(a.date));
  const expected = childIds.length * eachDay(range).length;
  const statuses = childIds.map(
    (id) => days.find((day) => day.childId === id && day.date === range.end)?.status ?? "insufficient",
  );
  const latest = !days.length ? null
    : statuses.includes("unusual") ? "unusual"
    : statuses.includes("insufficient") ? "insufficient" : "typical";
  return {
    assessed: assessedDays.length, unusual, insufficient: expected - assessedDays.length,
    latest, latestDate: days.length ? range.end : null,
  };
}

/**
 * A flagged session whose record does not say "none" has unknown urgency. Only "none" means not
 * urgent, so a missing, null or unrecognised value is never read as an all-clear.
 */
export const hasUnknownUrgency = (item: SafetyNotification): boolean =>
  item.kind === "flagged" && item.urgentReason !== "none";

const SEVERITY: Record<RiskLevel, number> = { high: 2, moderate: 1, low: 0 };

/**
 * Display order for the Overview: urgent alerts, then the rest by severity, newest first within
 * each level. Urgent alerts form one level whatever their risk level. Nothing is reclassified. An
 * unrecognised risk level is ordered with the highest, so that it is not buried.
 */
export function byPriority(items: SafetyNotification[]): SafetyNotification[] {
  const priority = (item: SafetyNotification) => (item.kind === "urgent" ? 3 : SEVERITY[item.riskLevel] ?? SEVERITY.high);
  const moment = (item: SafetyNotification) => `${item.date}${item.time ?? ""}`;
  return [...items].sort((a, b) => priority(b) - priority(a) || moment(b).localeCompare(moment(a)));
}
