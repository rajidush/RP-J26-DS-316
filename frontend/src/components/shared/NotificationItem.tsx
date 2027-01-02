import { TriangleAlert } from "lucide-react";
import { SafetyGuidance } from "@/components/shared/SafetyGuidance";
import { Badge, type BadgeTone } from "@/components/ui/badge";
import { useDashboard } from "@/context/DashboardContext";
import { longDate } from "@/lib/dates";
import { notificationDescription, notificationTitle, RISK_LABEL } from "@/lib/labels";
import { cn } from "@/lib/utils";
import type { EducatorSession, RiskLevel, SafetyNotification } from "@/types";

const RISK_TONE: Record<RiskLevel, BadgeTone> = { low: "neutral", moderate: "warning", high: "danger" };

interface Props {
  item: SafetyNotification;
  detailed?: boolean;
  sessions?: EducatorSession[] | null;
}

/** One notification. `detailed` adds the description, the session summary, the risk wording and any safety guidance. */
export function NotificationItem({ item, detailed = false, sessions }: Props) {
  const { children, settings } = useDashboard();
  const child = children.find((profile) => profile.id === item.childId);
  const danger = item.riskLevel === "high";
  return (
    <li className="flex flex-wrap items-start gap-3 py-3 first:pt-0 last:pb-0 sm:gap-4">
      <span aria-hidden className={cn("grid h-11 w-12 shrink-0 place-items-center rounded-lg sm:w-14", danger ? "bg-danger-soft text-[#e5202e]" : "bg-warning-soft text-[#d99a00]")}>
        <TriangleAlert className="size-7" />
      </span>
      <div className="min-w-0 flex-1">
        <h3 className="leading-snug font-semibold">{notificationTitle(item, settings.hideSensitiveReasons)}</h3>
        <p className="text-sm text-secondary-foreground">
          {child?.name} · {longDate(item.date)}{item.time && `, ${item.time}`}
        </p>
        {detailed && (
          <div className="mt-2 space-y-2 text-sm leading-relaxed">
            <p>{notificationDescription(item, settings.hideSensitiveReasons)}</p>
            {item.summary && settings.showSessionSummaries && !settings.hideSensitiveReasons && (
              <p className="rounded-lg bg-muted px-3 py-2"><span className="font-semibold">Session summary:</span> {item.summary}</p>
            )}
          </div>
        )}
      </div>
      {item.kind === "behavior" ? <Badge>Not rated</Badge> : (
        <Badge tone={RISK_TONE[item.riskLevel] ?? "neutral"}>
          {RISK_LABEL[item.riskLevel] ?? "Unknown"}<span className={detailed ? "-ml-0.5 max-sm:sr-only" : "sr-only"}> risk</span>
        </Badge>
      )}
      {detailed && <SafetyGuidance item={item} sessions={sessions} level={4} className="w-full" />}
    </li>
  );
}
