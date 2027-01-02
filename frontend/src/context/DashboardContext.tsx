import { createContext, useCallback, useContext, useMemo, useRef, useState, type ReactNode } from "react";
import { useQuery, type QueryState } from "@/hooks/useQuery";
import { presetRange } from "@/lib/dates";
import { dashboardService } from "@/services";
import type { ChildProfile, DateRange, ParentSettings, RecordQuery } from "@/types";

export const ALL_CHILDREN = "all";

interface DashboardState {
  children: ChildProfile[];
  /** Children matching the child selector. */
  selected: ChildProfile[];
  selection: string;
  setSelection: (value: string) => void;
  window: DateRange;
  range: DateRange;
  setRange: (range: DateRange) => void;
  /** Selected children with a linked device, and the selected dates. */
  query: RecordQuery;
  /** Protective values until the saved settings are known; see `settingsState`. */
  settings: ParentSettings;
  settingsState: "ready" | "loading" | "error";
  reloadSettings: () => void;
  setSettings: (settings: ParentSettings) => void;
  /**
   * Urgent alerts on any date for every child whose records the pages can show, regardless of filters.
   * null when unknown.
   */
  urgentCount: number | null;
  urgentCountFailed: boolean;
  reloadUrgentCount: () => void;
  /** Replaces the list with the stored one and returns it. */
  refreshChildren: () => Promise<ChildProfile[]>;
  /** Shows a change that the service has already confirmed. */
  applyToChildren: (update: (children: ChildProfile[]) => ChildProfile[]) => void;
}

/** Until the saved choices are known, nothing that a parent may have chosen to hide is shown. */
const PROTECTIVE_SETTINGS: ParentSettings = {
  displayName: "", showSessionSummaries: false, hideSensitiveReasons: true, showUrgentBadge: true,
  notifyUrgent: false, notifyFlagged: false, weeklySummary: false,
};

const Context = createContext<DashboardState | null>(null);

/** Nothing can be shown without these two. Settings load separately, so their failure does not block the records. */
const loadBase = () => Promise.all([dashboardService.getDataWindow(), dashboardService.getChildren()]);

/** Children whose records the pages ask for. */
const monitoredIds = (children: ChildProfile[]) => children.filter((child) => child.device).map((child) => child.id);

interface ProviderProps {
  children: ReactNode;
  fallback: (state: { error: Error | null; reload: () => void }) => ReactNode;
}

export function DashboardProvider({ children, fallback }: ProviderProps) {
  const base = useQuery(loadBase);
  const stored = useQuery(dashboardService.getSettings);
  if (!base.data) return fallback(base);
  const [window, profiles] = base.data;
  return <Loaded window={window} profiles={profiles} stored={stored}>{children}</Loaded>;
}

interface LoadedProps {
  window: DateRange;
  profiles: ChildProfile[];
  stored: QueryState<ParentSettings>;
  children: ReactNode;
}

function Loaded({ window, profiles, stored, children: content }: LoadedProps) {
  const [children, setChildren] = useState(profiles);
  const [changedSettings, setSettings] = useState<ParentSettings | null>(null);
  const [selection, setSelection] = useState(ALL_CHILDREN);
  const [range, setRange] = useState<DateRange>(() => presetRange(window.end, 7));
  const knownSettings = changedSettings ?? stored.data;
  const settings = knownSettings ?? PROTECTIVE_SETTINGS;
  const settingsState = knownSettings ? "ready" : stored.error ? "error" : "loading";
  const reloadSettings = stored.reload;

  // A list requested before a later change must not overwrite that change.
  const version = useRef(0);
  const refreshChildren = useCallback(async () => {
    const requested = ++version.current;
    const fresh = await dashboardService.getChildren();
    if (requested === version.current) setChildren(fresh);
    return fresh;
  }, []);
  const applyToChildren = useCallback((update: (children: ChildProfile[]) => ChildProfile[]) => {
    version.current += 1;
    setChildren(update);
  }, []);

  // A removed child cannot stay selected.
  const active = children.some((child) => child.id === selection) ? selection : ALL_CHILDREN;

  // Compared as text, so that editing a profile does not count the same alerts again.
  const monitored = JSON.stringify(monitoredIds(children));
  const urgent = useQuery(useCallback(async () => {
    const childIds: string[] = JSON.parse(monitored);
    if (!childIds.length) return null;
    const items = await dashboardService.getNotifications({ ...window, childIds });
    return items.filter((item) => item.kind === "urgent").length;
  }, [monitored, window]));
  const urgentCount = urgent.data ?? null;
  const urgentCountFailed = urgent.error !== null;
  const reloadUrgentCount = urgent.reload;

  const selected = useMemo(
    () => (active === ALL_CHILDREN ? children : children.filter((child) => child.id === active)), [active, children],
  );
  // Kept apart from the other values: pages load their records again whenever this object changes.
  const query = useMemo(() => ({ ...range, childIds: monitoredIds(selected) }), [range, selected]);

  const value = useMemo<DashboardState>(() => ({
    children, selected, selection: active, setSelection, window, range, setRange, query,
    settings, settingsState, reloadSettings, setSettings, urgentCount, urgentCountFailed, reloadUrgentCount,
    refreshChildren, applyToChildren,
  }), [
    active, applyToChildren, children, query, range, refreshChildren, reloadSettings, reloadUrgentCount, selected, settings,
    settingsState, urgentCount, urgentCountFailed, window,
  ]);

  return <Context value={value}>{content}</Context>;
}

export function useDashboard(): DashboardState {
  const state = useContext(Context);
  if (!state) throw new Error("useDashboard must be used inside DashboardProvider");
  return state;
}
