import { useCallback, useEffect, useState } from "react";

export interface QueryState<T> {
  data: T | undefined;
  error: Error | null;
  loading: boolean;
  reload: () => void;
}

/** Runs `load` whenever it changes. Pass a stable function (`useCallback` or module level). */
export function useQuery<T>(load: () => Promise<T>): QueryState<T> {
  const [attempt, setAttempt] = useState(0);
  const [state, setState] = useState<{ load?: () => Promise<T>; attempt?: number; data?: T; error: Error | null }>({ error: null });

  useEffect(() => {
    let active = true;
    load().then(
      (data) => active && setState({ load, attempt, data, error: null }),
      (error: unknown) =>
        active && setState({ load, attempt, error: error instanceof Error ? error : new Error(String(error)) }),
    );
    return () => { active = false; };
  }, [load, attempt]);

  // A result only counts for the request that produced it, so old data never appears under a new filter.
  const current = state.load === load && state.attempt === attempt;
  return {
    data: current ? state.data : undefined,
    error: current ? state.error : null,
    loading: !current,
    reload: useCallback(() => setAttempt((value) => value + 1), []),
  };
}
