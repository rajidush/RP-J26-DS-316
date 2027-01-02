import type { LucideIcon } from "lucide-react";
import { useId, type ReactNode } from "react";
import { Card } from "@/components/ui/card";
import { InfoHint } from "@/components/shared/InfoHint";
import { cn } from "@/lib/utils";

interface SectionCardProps {
  title: string;
  /** Lighter text after the title, e.g. which children the card covers. */
  detail?: string;
  icon?: LucideIcon;
  iconClassName?: string;
  info?: string;
  action?: ReactNode;
  className?: string;
  children: ReactNode;
}

/** The titled card used for every section on every page. */
export function SectionCard({ title, detail, icon: Icon, iconClassName, info, action, className, children }: SectionCardProps) {
  const id = useId();
  return (
    <Card aria-labelledby={id} className={cn("flex min-w-0 flex-col", className)}>
      <div className="mb-3 flex flex-wrap items-center gap-x-3 gap-y-1">
        {Icon && <Icon aria-hidden className={cn("size-7 shrink-0 text-primary", iconClassName)} />}
        <h2 id={id} className="text-xl font-bold tracking-tight">
          {title}
          {detail && <span className="text-lg font-semibold text-secondary-foreground"> ({detail})</span>}
        </h2>
        {info && <InfoHint label={`About ${title}`}>{info}</InfoHint>}
        {action && <div className="ml-auto">{action}</div>}
      </div>
      {children}
    </Card>
  );
}
