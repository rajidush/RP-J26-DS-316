import { ServiceError, type DashboardService } from "@/services/dashboardService";
import type { RecordQuery } from "@/types";

/**
 * PROPOSED client for a future FastAPI backend. No such backend exists yet: the paths
 * below are suggestions, and every call fails until they are implemented. Responses are
 * expected in the shapes in `src/types`. Map snake_case contract fields here if needed.
 */
export function createFastApiService(baseUrl: string): DashboardService {
  async function request<T>(path: string, init?: RequestInit): Promise<T> {
    let response: Response;
    try {
      response = await fetch(`${baseUrl.replace(/\/$/, "")}${path}`, {
        ...init,
        headers: { Accept: "application/json", ...(init?.body ? { "Content-Type": "application/json" } : {}) },
      });
    } catch {
      throw new ServiceError("The monitoring service could not be reached.");
    }
    if (!response.ok) throw new ServiceError("The monitoring service could not complete this request.", response.status);
    return response.status === 204 ? (undefined as T) : ((await response.json()) as T);
  }

  const send = <T>(method: "POST" | "PUT" | "DELETE", path: string, body?: unknown) =>
    request<T>(path, { method, body: body === undefined ? undefined : JSON.stringify(body) });
  const ids = (childIds: string[]) => childIds.map((id): [string, string] => ["child_id", id]);
  const search = ({ childIds, start, end }: RecordQuery) =>
    new URLSearchParams([...ids(childIds), ["start", start], ["end", end]]).toString();
  const child = (id: string) => `/children/${encodeURIComponent(id)}`;

  return {
    isDemo: false,
    getDataWindow: () => request("/data-window"),
    getChildren: () => request("/children"),
    createChild: (input) => send("POST", "/children", input),
    updateChild: (id, input) => send("PUT", child(id), input),
    removeChild: (id) => send("DELETE", child(id)),
    linkDevice: (id, deviceName) => send("PUT", `${child(id)}/device`, { deviceName }),
    unlinkDevice: (id) => send("DELETE", `${child(id)}/device`),
    getSessions: (query) => request(`/sessions?${search(query)}`),
    getBehavior: (query) => request(`/behavior?${search(query)}`),
    getActivity: (query) => request(`/activity?${search(query)}`),
    getNotifications: (query) => request(`/notifications?${search(query)}`),
    getEmotionalAssessments: (childIds) => request(`/emotional-assessments?${new URLSearchParams(ids(childIds))}`),
    getSettings: () => request("/settings"),
    saveSettings: (settings) => send("PUT", "/settings", settings),
  };
}
