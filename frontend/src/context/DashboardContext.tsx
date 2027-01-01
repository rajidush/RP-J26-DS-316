import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { useQuery } from "@/hooks/useQuery";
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
  settings: ParentSettings;
  setSettings: (settings: ParentSettings) => void;
  /** All urgent alerts in the records, regardless of filters; null when unknown. */
  urgentCount: number | null;
  refreshChildren: () => Promise<void>;
}

const Context = createContext<DashboardState | null>(null);

const loadBase = () =>
  Promise.all([dashboardService.getDataWindow(), dashboardService.getChildren(), dashboardService.getSettings()]);

interface ProviderProps {
  children: ReactNode;
  fallback: (state: { error: Error | null; reload: () => void }) => ReactNode;
}

export function DashboardProvider({ children, fallback }: ProviderProps) {
  const base = useQuery(loadBase);
  if (!base.data) return fallback(base);
  const [window, profiles, settings] = base.data;
  return <Loaded window={window} profiles={profiles} savedSettings={settings}>{children}</Loaded>;
}

interface LoadedProps {
  window: DateRange;
  profiles: ChildProfile[];
  savedSettings: ParentSettings;
  children: ReactNode;
}

function Loaded({ window, profiles, savedSettings, children: content }: LoadedProps) {
  const [children, setChildren] = useState(profiles);
  const [settings, setSettings] = useState(savedSettings);
  const [selection, setSelection] = useState(ALL_CHILDREN);
  const [range, setRange] = useState<DateRange>(() => presetRange(window.end, 7));
  const [urgentCount, setUrgentCount] = useState<number | null>(null);

  const refreshChildren = useCallback(async () => setChildren(await dashboardService.getChildren()), []);

  // A removed child cannot stay selected.
  const active = children.some((child) => child.id === selection) ? selection : ALL_CHILDREN;

  useEffect(() => {
    let current = true;
    dashboardService.getNotifications({ ...window, childIds: children.map((child) => child.id) }).then(
      (items) => current && setUrgentCount(items.filter((item) => item.kind === "urgent").length),
      () => current && setUrgentCount(null),
    );
    return () => { current = false; };
  }, [children, window]);

  const value = useMemo<DashboardState>(() => {
    const selected = active === ALL_CHILDREN ? children : children.filter((child) => child.id === active);
    return {
      children, selected, selection: active, setSelection, window, range, setRange,
      query: { ...range, childIds: selected.filter((child) => child.device).map((child) => child.id) },
      settings, setSettings, urgentCount, refreshChildren,
    };
  }, [active, children, range, refreshChildren, settings, urgentCount, window]);

  return <Context value={value}>{content}</Context>;
}

export function useDashboard(): DashboardState {
  const state = useContext(Context);
  if (!state) throw new Error("useDashboard must be used inside DashboardProvider");
  return state;
}
