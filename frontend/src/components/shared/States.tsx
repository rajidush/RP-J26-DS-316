import { CircleAlert, Inbox, type LucideIcon } from "lucide-react";
import type { ReactNode } from "react";
import { Button } from "@/components/ui/button";

interface StateProps {
  icon?: LucideIcon;
  title: string;
  children?: ReactNode;
  action?: ReactNode;
}

export function EmptyState({ icon: Icon = Inbox, title, children, action }: StateProps) {
  return (
    <div className="flex flex-1 flex-col items-center justify-center gap-2 px-4 py-8 text-center">
      <Icon aria-hidden className="size-9 text-muted-foreground" />
      <p className="font-semibold">{title}</p>
      {children && <p className="max-w-md text-sm text-muted-foreground">{children}</p>}
      {action}
    </div>
  );
}

/** One section whose records failed to load while the rest of the page did. `what` names it for screen readers. */
export function SectionUnavailable({ what, onRetry }: { what: string; onRetry: () => void }) {
  return (
    <EmptyState icon={CircleAlert} title="This information could not be loaded"
      action={<Button variant="outline" size="sm" className="mt-2" aria-label={`Try again: ${what}`} onClick={onRetry}>Try again</Button>}
    >
      This does not mean that nothing happened.
    </EmptyState>
  );
}

interface ErrorStateProps {
  message: string;
  /** What the failure must not be read as. */
  note?: string;
  onRetry: () => void;
}

export function ErrorState({ message, note = "This does not mean that there are no alerts.", onRetry }: ErrorStateProps) {
  return (
    <div role="alert" className="flex flex-col items-center gap-2 rounded-xl border bg-card px-4 py-12 text-center shadow-card">
      <CircleAlert aria-hidden className="size-9 text-destructive" />
      <p className="font-semibold">This information is unavailable right now</p>
      <p className="max-w-md text-sm text-muted-foreground">
        {message} {note} Please try again.
      </p>
      <Button className="mt-2" onClick={onRetry}>Try again</Button>
    </div>
  );
}

export function LoadingState() {
  return (
    <div role="status" className="grid gap-4 lg:grid-cols-2">
      <span className="sr-only">Loading</span>
      {[0, 1, 2, 3].map((item) => (
        <div key={item} className="h-52 animate-pulse rounded-xl border bg-card p-5 shadow-card">
          <div className="h-5 w-40 rounded bg-muted" />
          <div className="mt-5 h-28 rounded bg-muted" />
        </div>
      ))}
    </div>
  );
}
