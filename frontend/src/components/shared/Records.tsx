import { MonitorOff, UserPlus } from "lucide-react";
import { useCallback, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { EmptyState, ErrorState, LoadingState } from "@/components/shared/States";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { useDashboard } from "@/context/DashboardContext";
import { useQuery } from "@/hooks/useQuery";
import type { RecordQuery } from "@/types";

interface RecordsProps<T> {
  /** Must be a stable, module-level function. */
  load: (query: RecordQuery) => Promise<T>;
  children: (data: T) => ReactNode;
}

/** Loads records for the current filters and handles every state in which there is nothing to show. */
export function Records<T>({ load, children }: RecordsProps<T>) {
  const { children: profiles, query } = useDashboard();
  if (query.childIds.length) return <Loaded load={load}>{children}</Loaded>;
  const noProfiles = profiles.length === 0;
  return (
    <Card>
      <EmptyState
        icon={noProfiles ? UserPlus : MonitorOff}
        title={noProfiles ? "No child profiles yet" : "No linked device"}
        action={<Button asChild className="mt-2"><Link to="/profiles">Open Child Profiles</Link></Button>}
      >
        {noProfiles
          ? "Add a child profile to get started."
          : "There are no records to show because no device is linked to this profile."}
      </EmptyState>
    </Card>
  );
}

function Loaded<T>({ load, children }: RecordsProps<T>) {
  const { query } = useDashboard();
  const { data, error, loading, reload } = useQuery(useCallback(() => load(query), [load, query]));
  if (loading) return <LoadingState />;
  if (error) return <ErrorState message={error.message} onRetry={reload} />;
  return children(data as T);
}
