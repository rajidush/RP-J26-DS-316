import { Siren } from "lucide-react";
import { GuidanceList } from "@/components/shared/GuidanceList";
import { Badge } from "@/components/ui/badge";
import { useDashboard } from "@/context/DashboardContext";
import { longDate } from "@/lib/dates";
import { selectGuidance, sourceSession, type ReasonState } from "@/lib/guidance";
import { cn } from "@/lib/utils";
import type { EducatorSession, SafetyNotification } from "@/types";

/** An unrecognised value is never printed, because its content is not known to be safe to show. */
const UNAVAILABLE_REASON: Record<Exclude<ReasonState, "recorded">, string> = {
  hidden: "Hidden", missing: "Not recorded", unrecognised: "Not recognised",
};

interface Props {
  item: SafetyNotification;
  /** Used only to confirm the source session. */
  sessions?: EducatorSession[] | null;
  /** Level of the title, one below the heading that it sits under. */
  level: 3 | 4;
  className?: string;
}

/** Guidance for one notification, used on every page that shows it. Renders nothing when none applies. */
export function SafetyGuidance({ item, sessions, level, className }: Props) {
  const { children, settings } = useDashboard();
  const guidance = selectGuidance(item, settings.hideSensitiveReasons);
  if (!guidance) return null;
  const { template, reasonState } = guidance;
  const child = children.find((profile) => profile.id === item.childId)?.name ?? "Unknown child";
  const date = `${longDate(item.date)}${item.time ? `, ${item.time}` : ""}`;
  const source = sourceSession(item, sessions);
  const Title = `h${level}` as const;
  const Part = `h${level + 1}` as "h4" | "h5";

  return (
    <article aria-label={`Guidance for ${child}, ${date}`} className={cn("min-w-0 space-y-3 rounded-lg border bg-card p-4 text-sm leading-relaxed", className)}>
      <div className="flex flex-wrap items-start justify-between gap-x-3 gap-y-1.5">
        <div className="min-w-0">
          <Title className="text-base font-semibold">{template.title}</Title>
          <p className="text-secondary-foreground">{child} · {date}</p>
        </div>
        <Badge tone="info">Reason: {reasonState === "recorded" ? template.category : UNAVAILABLE_REASON[reasonState]}</Badge>
      </div>
      <p>{template.introduction}</p>
      <div><Part className="mb-1.5 font-semibold">What you can do</Part><GuidanceList items={template.actions} /></div>
      <div><Part className="font-semibold">Get professional help</Part><p>{template.professionalSupport}</p></div>
      <div className="flex items-start gap-2.5 rounded-lg bg-danger-soft px-3 py-2">
        <Siren aria-hidden className="mt-0.5 size-5 shrink-0 text-destructive" />
        <div><Part className="font-semibold">Immediate danger</Part><p>{template.immediateDanger}</p></div>
      </div>
      <p className="text-secondary-foreground">This is general safety guidance, not a diagnosis.</p>
      {source && (
        <details className="text-secondary-foreground">
          <summary className="w-fit cursor-pointer">Record details</summary>
          <p className="wrap-anywhere">Source session: {source}</p>
        </details>
      )}
    </article>
  );
}
