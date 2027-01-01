/**
 * DEMO DATA. Every child, device, session and value is fictional. Nothing comes from real monitoring.
 *
 * - Sessions, alerts and screen time are written by hand.
 * - Emotional assessments, behavior results and language flags come from component4-demo.json:
 *   outputs of the trained Component 4 models on fictional records. Never edit them by hand;
 *   run scripts/generate_demo_outputs.py.
 */
import component4 from "@/data/component4-demo.json";
import sessionRows from "@/data/demo-sessions.json";
import { addDays } from "@/lib/dates";
import type {
  ActivityDay, BehaviorDay, ChildProfile, DateRange, DayPart, EducatorSession, EmotionalAssessment, Emotion, ParentSettings,
  RiskLevel, UrgentReason,
} from "@/types";

export const demoWindow: DateRange = { start: "2026-12-01", end: "2026-12-28" };

export const demoChildren: ChildProfile[] = [
  {
    id: "demo-alex", name: "Alex", age: 11, avatar: "short", dailyLimitMinutes: null,
    device: { deviceName: "Demo laptop", linkedOn: "2026-12-01" },
  },
  {
    id: "demo-emma", name: "Emma", age: 9, avatar: "bob", dailyLimitMinutes: null,
    device: { deviceName: "Demo tablet", linkedOn: "2026-12-01" },
  },
];

export const demoSettings: ParentSettings = {
  displayName: "Demo parent",
  showSessionSummaries: true,
  hideSensitiveReasons: false,
  showUrgentBadge: true,
  notifyUrgent: true,
  notifyFlagged: true,
  weeklySummary: false,
};

/* ---- Sessions ---- */

interface Escalation { reason?: UrgentReason; summary: string }

/** Keyed by child and day. Emma's 18 Dec record has no urgency field on purpose: unknown, not "none". */
const escalations: Record<string, Escalation> = {
  "demo-alex-9": { reason: "none", summary: "Your child discussed a disagreement in a group chat." },
  "demo-alex-26": { reason: "none", summary: "Your child discussed an unkind message and was unsure how to reply." },
  "demo-alex-28": { reason: "self_harm", summary: "The session ended early so that a parent could check in." },
  "demo-emma-18": { summary: "Your child discussed feeling left out of an online game." },
  "demo-emma-25": { reason: "acute_distress", summary: "The session covered feeling overwhelmed. It ended so that a parent could help." },
};

const dayDate = (day: number) => addDays(demoWindow.start, day - 1);

export const demoSessions: EducatorSession[] = Object.entries(sessionRows).flatMap(([childId, rows]) =>
  rows.map(({ day, time, emotion, risk, turns, selfRegulation }) => {
    const escalation = escalations[`${childId}-${day}`];
    return {
      sessionId: `${childId}-session-${day}`, childId, timestamp: `${dayDate(day)}T${time}`, riskLevel: risk as RiskLevel,
      emotionalState: emotion as Emotion, selfRegulationShown: selfRegulation, dialogueTurns: turns, escalationFlag: Boolean(escalation),
      ...(escalation ? { dialogueSummary: escalation.summary, urgentReason: escalation.reason } : { urgentReason: "none" as const }),
    };
  }),
);

/* ---- Activity ---- */

/** Hand-written minutes for 1-28 Dec; no component measures screen time. null: no value that day. */
const minutes: Record<string, (number | null)[]> = {
  "demo-alex": [180, 165, 190, 205, 240, 250, 185, 175, 200, 190, 215, 330, 245, 180, 170, 195, 185, 210, null, 250, 225,
    170, 210, 170, 220, 200, 230, 200],
  "demo-emma": [200, 215, 190, 225, 260, 275, 210, 220, 205, 230, 240, 285, 270, 215, 225, null, 235, 240, 250, 290, 280,
    210, 290, 230, 290, 250, 320, 230],
};
const modelDays = component4.behavior as (BehaviorDay & { languageFlags: number | null })[];

function splitDay(total: number, day: number): Record<DayPart, number> {
  const weekend = [5, 6, 12, 13, 19, 20, 26, 27].includes(day);
  const night = Math.round(total * 0.04);
  const morning = Math.round(total * (weekend ? 0.22 : 0.08));
  const afternoon = Math.round(total * (weekend ? 0.32 : 0.38));
  return { morning, afternoon, evening: total - morning - afternoon - night, night };
}

export const demoActivity: ActivityDay[] = Object.entries(minutes).flatMap(([childId, values]) =>
  values.map((total, index) => {
    const date = dayDate(index + 1);
    return {
      childId, date,
      screenMinutes: total === null ? null : splitDay(total, index + 1),
      languageFlags: modelDays.find((day) => day.childId === childId && day.date === date)?.languageFlags ?? null,
    };
  }),
);

/* ---- Component 4 outputs ---- */

export const demoBehavior: BehaviorDay[] = modelDays.map(({ childId, date, status, explanation }) => ({ childId, date, status, explanation }));
export const demoAssessments = component4.emotional as EmotionalAssessment[];
