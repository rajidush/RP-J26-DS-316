import { ChevronRight } from "lucide-react";
import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { cn } from "@/lib/utils";

interface SummaryCardProps {
  to: string;
  icon: ReactNode;
  className?: string;
  /** Replaces the arrow on the right. */
  end?: ReactNode;
  children: ReactNode;
}

/** A tinted Overview tile that opens the page with the full details. */
export function SummaryCard({ to, icon, className, end, children }: SummaryCardProps) {
  return (
    <Link to={to} className={cn("flex min-h-[98px] items-center gap-4 rounded-xl border px-5 py-3 shadow-card transition-shadow hover:shadow-md", className)}>
      <span aria-hidden className="grid shrink-0 place-items-center">{icon}</span>
      <div className="min-w-0 flex-1">{children}</div>
      {end ?? <ChevronRight aria-hidden className="size-6 shrink-0 text-secondary-foreground" />}
    </Link>
  );
}

/** Share of a daily limit as a ring. The value is also written in the middle. */
export function LimitRing({ percent }: { percent: number }) {
  const length = 2 * Math.PI * 32;
  const over = percent > 100;
  return (
    <span className="relative grid size-18 shrink-0 place-items-center">
      <svg aria-hidden viewBox="0 0 72 72" className="absolute inset-0 -rotate-90">
        <circle cx="36" cy="36" r="32" fill="none" stroke="#c9dde6" strokeWidth="8" />
        <circle cx="36" cy="36" r="32" fill="none" stroke={over ? "#e08a00" : "#14ad2e"} strokeWidth="8" strokeDasharray={`${(Math.min(percent, 100) / 100) * length} ${length}`} />
      </svg>
      <span className="relative text-base font-bold">{percent}%<span className="sr-only"> of the daily limit</span></span>
    </span>
  );
}
