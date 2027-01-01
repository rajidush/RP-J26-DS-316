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

export function ErrorState({ message, onRetry }: { message: string; onRetry: () => void }) {
  return (
    <div role="alert" className="flex flex-col items-center gap-2 rounded-xl border bg-card px-4 py-12 text-center shadow-card">
      <CircleAlert aria-hidden className="size-9 text-destructive" />
      <p className="font-semibold">This information is unavailable right now</p>
      <p className="max-w-md text-sm text-muted-foreground">
        {message} This does not mean that there are no alerts. Please try again.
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
