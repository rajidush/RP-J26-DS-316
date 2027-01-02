import { Component, type ReactNode } from "react";
import { ErrorState } from "@/components/shared/States";

interface ErrorBoundaryProps {
  children: ReactNode;
  fallback: (reset: () => void) => ReactNode;
}

/** Replaces content that crashed while rendering, so that one bad value cannot blank the whole app. */
export class ErrorBoundary extends Component<ErrorBoundaryProps, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() { return { failed: true }; }
  render() {
    return this.state.failed ? this.props.fallback(() => this.setState({ failed: false })) : this.props.children;
  }
}

/** Used when the navigation itself cannot be shown. */
export function AppCrash() {
  return (
    <main className="mx-auto max-w-5xl p-6">
      <ErrorState message="The dashboard could not be displayed." onRetry={() => window.location.reload()} />
    </main>
  );
}
