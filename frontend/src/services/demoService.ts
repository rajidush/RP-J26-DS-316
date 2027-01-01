import {
  demoActivity, demoAssessments, demoBehavior, demoChildren, demoSessions, demoSettings, demoWindow,
} from "@/data/demo";
import { ServiceError, type DashboardService } from "@/services/dashboardService";
import type { BehaviorDay, ChildProfile, EducatorSession, IsoDate, RecordQuery, SafetyNotification } from "@/types";

/** `?scenario=` shows a state on demand. It only affects demo data. */
export type DemoScenario = "normal" | "empty" | "error" | "slow";

const DELAY: Record<DemoScenario, number> = { normal: 120, empty: 120, error: 120, slow: 2500 };

const fromSession = (session: EducatorSession): SafetyNotification => ({
  id: session.sessionId,
  kind: session.urgentReason && session.urgentReason !== "none" ? "urgent" : "flagged",
  childId: session.childId,
  date: session.timestamp.slice(0, 10),
  time: session.timestamp.slice(11, 16),
  riskLevel: session.riskLevel,
  urgentReason: session.urgentReason,
  summary: session.dialogueSummary,
});

const fromBehavior = (day: BehaviorDay): SafetyNotification => ({
  id: `${day.childId}-behavior-${day.date}`,
  kind: "behavior", childId: day.childId, date: day.date, time: null, riskLevel: "moderate",
});

/** In-memory data. Changes last until the page is reloaded. */
export function createDemoService(scenario: DemoScenario = "normal"): DashboardService {
  let children = structuredClone(demoChildren);
  let settings = { ...demoSettings };
  let nextId = 1;

  async function respond<T>(value: () => T): Promise<T> {
    await new Promise((resolve) => setTimeout(resolve, DELAY[scenario]));
    return structuredClone(value());
  }

  /** Records are only available for children with a linked device. */
  const visible = (childId: string, childIds: string[]) =>
    scenario !== "empty" && childIds.includes(childId) && children.some((child) => child.id === childId && child.device);

  function records<T>(items: T[], query: RecordQuery, key: (item: T) => { childId: string; date: IsoDate }): Promise<T[]> {
    return respond(() => {
      if (scenario === "error") throw new ServiceError("The demo records could not be loaded.");
      return items.filter((item) => {
        const { childId, date } = key(item);
        return visible(childId, query.childIds) && date >= query.start && date <= query.end;
      });
    });
  }

  function change(id: string, update: Partial<ChildProfile>): Promise<ChildProfile> {
    return respond(() => {
      const current = children.find((child) => child.id === id);
      if (!current) throw new ServiceError("This profile no longer exists.", 404);
      const updated = { ...current, ...update };
      children = children.map((child) => (child.id === id ? updated : child));
      return updated;
    });
  }

  return {
    isDemo: true,
    getDataWindow: () => respond(() => demoWindow),

    getChildren: () => respond(() => children),
    createChild: (input) => respond(() => {
      const child: ChildProfile = { ...input, id: `demo-child-${nextId++}`, device: null };
      children = [...children, child];
      return child;
    }),
    updateChild: change,
    removeChild: (id) => respond(() => { children = children.filter((child) => child.id !== id); }),
    linkDevice: (id, deviceName) => change(id, { device: { deviceName, linkedOn: demoWindow.end } }),
    unlinkDevice: (id) => change(id, { device: null }),

    getSessions: (query) =>
      records(demoSessions, query, (item) => ({ childId: item.childId, date: item.timestamp.slice(0, 10) })),
    getBehavior: (query) => records(demoBehavior, query, (item) => item),
    getActivity: (query) => records(demoActivity, query, (item) => item),
    getNotifications: async (query) => {
      const items = [
        ...demoSessions.filter((session) => session.escalationFlag).map(fromSession),
        ...demoBehavior.filter((day) => day.status === "unusual").map(fromBehavior),
      ];
      const found = await records(items, query, (item) => item);
      return found.sort((a, b) => `${b.date}${b.time ?? ""}`.localeCompare(`${a.date}${a.time ?? ""}`));
    },
    getEmotionalAssessments: (childIds) => respond(() => {
      if (scenario === "error") throw new ServiceError("The demo assessment could not be loaded.");
      return demoAssessments.filter((item) => visible(item.childId, childIds));
    }),

    getSettings: () => respond(() => settings),
    saveSettings: (next) => respond(() => (settings = { ...next })),
  };
}
