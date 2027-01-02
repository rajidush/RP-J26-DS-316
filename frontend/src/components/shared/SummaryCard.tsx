import { ChevronRight } from "lucide-react";
import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { cn } from "@/lib/utils";

interface SummaryCardProps {
  /** Page with the full details. Without it the tile is plain text, not a link. */
  to?: string;
  icon: ReactNode;
  className?: string;
  /** Replaces the arrow on the right. */
  end?: ReactNode;
  children: ReactNode;
}

/** A tinted Overview tile. */
export function SummaryCard({ to, icon, className, end, children }: SummaryCardProps) {
  const style = cn("flex min-h-[98px] items-center gap-4 rounded-xl border px-5 py-3 shadow-card", className);
  const content = (
    <>
      <span aria-hidden className="grid shrink-0 place-items-center">{icon}</span>
      <div className="min-w-0 flex-1">{children}</div>
    </>
  );
  if (!to) return <div className={style}>{content}</div>;
  return (
    <Link to={to} className={cn(style, "transition-shadow hover:shadow-md")}>
      {content}
      {end ?? <ChevronRight aria-hidden className="size-6 shrink-0 text-secondary-foreground" />}
    </Link>
  );
}
