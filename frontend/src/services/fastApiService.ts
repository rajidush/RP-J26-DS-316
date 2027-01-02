import { ServiceError, type DashboardService } from "@/services/dashboardService";
import {
  parseActivity, parseAssessment, parseBehavior, parseChild, parseChildren, parseNotification, parseRecords, parseSession,
  parseSettings, parseWindow,
} from "@/services/parse";
import type { RecordQuery } from "@/types";

/** Covers the whole request, including reading the response. */
export const REQUEST_TIMEOUT_MS = 15_000;

/**
 * PROPOSED client for a future FastAPI backend. No such backend exists yet: the paths
 * below are suggestions, and every call fails until they are implemented. Responses are
 * expected in the shapes in `src/types`. Map snake_case contract fields here if needed.
 */
export function createFastApiService(baseUrl: string): DashboardService {
  async function request(path: string, init?: RequestInit): Promise<unknown> {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
    const failure = (message: string) =>
      new ServiceError(controller.signal.aborted ? "The monitoring service took too long to respond." : message);
    try {
      const response = await fetch(`${baseUrl.replace(/\/$/, "")}${path}`, {
        ...init,
        signal: controller.signal,
        headers: { Accept: "application/json", ...(init?.body ? { "Content-Type": "application/json" } : {}) },
      }).catch(() => { throw failure("The monitoring service could not be reached."); });
      if (!response.ok) throw new ServiceError("The monitoring service could not complete this request.", response.status);
      if (response.status === 204) return undefined;
      return await response.json().catch(() => { throw failure("The monitoring service sent information that could not be read."); });
    } finally {
      clearTimeout(timer);
    }
  }

  const send = (method: "POST" | "PUT" | "DELETE", path: string, body?: unknown) =>
    request(path, { method, body: body === undefined ? undefined : JSON.stringify(body) });
  const ids = (childIds: string[]) => childIds.map((id): [string, string] => ["child_id", id]);
  const search = ({ childIds, start, end }: RecordQuery) =>
    new URLSearchParams([...ids(childIds), ["start", start], ["end", end]]).toString();
  const child = (id: string) => `/children/${encodeURIComponent(id)}`;

  return {
    isDemo: false,
    getDataWindow: async () => parseWindow(await request("/data-window")),
    getChildren: async () => parseChildren(await request("/children")),
    createChild: async (input) => parseChild(await send("POST", "/children", input)),
    updateChild: async (id, input) => parseChild(await send("PUT", child(id), input)),
    removeChild: async (id) => { await send("DELETE", child(id)); },
    linkDevice: async (id, deviceName) => parseChild(await send("PUT", `${child(id)}/device`, { deviceName })),
    unlinkDevice: async (id) => parseChild(await send("DELETE", `${child(id)}/device`)),
    getSessions: async (query) => parseRecords(await request(`/sessions?${search(query)}`), query.childIds, parseSession),
    getBehavior: async (query) => parseRecords(await request(`/behavior?${search(query)}`), query.childIds, parseBehavior),
    getActivity: async (query) => parseRecords(await request(`/activity?${search(query)}`), query.childIds, parseActivity),
    getNotifications: async (query) => parseRecords(await request(`/notifications?${search(query)}`), query.childIds, parseNotification),
    getEmotionalAssessments: async (childIds) =>
      parseRecords(await request(`/emotional-assessments?${new URLSearchParams(ids(childIds))}`), childIds, parseAssessment),
    getSettings: async () => parseSettings(await request("/settings")),
    saveSettings: async (settings) => parseSettings(await send("PUT", "/settings", settings)),
  };
}
