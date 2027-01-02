import { CircleHelp, Eye, LifeBuoy, MessageSquareWarning, TriangleAlert, type LucideIcon } from "lucide-react";
import { Page } from "@/components/layout/Page";
import { GuidanceList } from "@/components/shared/GuidanceList";
import { NotificationItem } from "@/components/shared/NotificationItem";
import { Notice } from "@/components/shared/Notices";
import { Records } from "@/components/shared/Records";
import { SectionCard } from "@/components/shared/SectionCard";
import { EmptyState, SectionUnavailable } from "@/components/shared/States";
import { Badge } from "@/components/ui/badge";
import { useDashboard } from "@/context/DashboardContext";
import { eachDay } from "@/lib/dates";
import { hasUnknownUrgency } from "@/lib/derive";
import { URGENT_GUIDANCE } from "@/lib/guidance";
import { plural } from "@/lib/labels";
import { dashboardService } from "@/services";
import type { NotificationKind, RecordQuery } from "@/types";

/** The lists need the notifications. Sessions and behavior only say how much was checked, and are null when they failed. */
const load = async (query: RecordQuery) => {
  const [notifications, sessions, behavior] = await Promise.all([
    dashboardService.getNotifications(query),
    dashboardService.getSessions(query).catch(() => null), dashboardService.getBehavior(query).catch(() => null),
  ]);
  return { notifications, sessions, behavior };
};
type Data = Awaited<ReturnType<typeof load>> & { retry: () => void };

const SECTIONS: { kind: NotificationKind; title: string; icon: LucideIcon; iconClassName: string; description: string; empty: string }[] = [
  {
    kind: "urgent", title: "Urgent Alerts", icon: TriangleAlert, iconClassName: "text-[#e5202e]",
    description: "These sessions were marked as needing a parent at once.",
    empty: "No urgent alerts were found in the recorded sessions.",
  },
  {
    kind: "flagged", title: "Flagged Sessions", icon: MessageSquareWarning, iconClassName: "text-primary",
    description: "These sessions were flagged for you to review when you have time. They were not marked urgent.",
    empty: "No other sessions were flagged for review.",
  },
  {
    kind: "behavior", title: "Behavior Observations", icon: Eye, iconClassName: "text-violet",
    description: "On these days, the AI detected an unusual pattern. It does not rate how serious they are. They are separate from the session alerts.",
    empty: "No unusual activity was found on the days that could be checked.",
  },
];

export function SafetyNotificationsPage() {
  return (
    <Page title="Safety Notifications" description="Alerts and sessions that may need your attention.">
      <Records load={load}>{(data, retry) => <Content {...data} retry={retry} />}</Records>
    </Page>
  );
}

function Content({ notifications, sessions, behavior, retry }: Data) {
  const { range, query } = useDashboard();
  const urgent = notifications.some((item) => item.kind === "urgent");
  const unknown = notifications.filter(hasUnknownUrgency).length;
  const expected = eachDay(range).length * query.childIds.length;
  const unchecked = expected - (behavior?.filter((day) => day.status !== "insufficient").length ?? 0);
  // Without records, "no alerts" would be a claim that nothing supports.
  const unavailable = { urgent: !sessions?.length, flagged: !sessions?.length, behavior: unchecked === expected };
  const failed = { urgent: !sessions, flagged: !sessions, behavior: !behavior };

  return (
    <>
      {SECTIONS.map(({ kind, title, icon, iconClassName, description, empty }) => {
        const items = notifications.filter((item) => item.kind === kind);
        // With no confirmed alert, a session of unknown urgency rules out both "0" and "none found".
        const urgencyUnknown = kind === "urgent" && !items.length && unknown > 0;
        return (
          <SectionCard key={kind} title={title} icon={icon} iconClassName={iconClassName} className={kind === "urgent" && items.length ? "border-[#f6bcbc]" : undefined}
            action={!unavailable[kind] && !urgencyUnknown && <Badge tone={kind === "urgent" && items.length ? "danger" : "neutral"}>{items.length}<span className="sr-only"> in this list</span></Badge>}
          >
            {items.length ? (
              <>
                <p className="mb-4 text-secondary-foreground">{kind === "flagged" && unknown ? "These sessions were flagged for you to review." : description}</p>
                {kind === "urgent" && unknown > 0 && <div className="mb-4"><Notice tone="warning">{plural(unknown, "more flagged session")} may also be urgent, because the urgency was not recorded. See Flagged Sessions below.</Notice></div>}
                {kind === "flagged" && unknown > 0 && <div className="mb-4"><Notice tone="warning">{plural(unknown, "session")} {unknown === 1 ? "has" : "have"} no urgency information. Please look at {unknown === 1 ? "it" : "them"} soon.</Notice></div>}
                <ul className="divide-y">{items.map((item) => <NotificationItem key={item.id} item={item} detailed />)}</ul>
              </>
            ) : urgencyUnknown ? (
              <EmptyState icon={CircleHelp} title={`Urgency unknown for ${plural(unknown, "flagged session")}`}>
                No urgent alert is confirmed, but the urgency was not recorded, so we cannot rule one out. Please look at Flagged Sessions below soon.
              </EmptyState>
            ) : failed[kind] ? <SectionUnavailable what={title} onRetry={retry} /> : unavailable[kind] ? (
              <EmptyState title="Information unavailable">
                {kind === "behavior" ? "Too little was recorded to check for unusual activity in these dates." : "No sessions were recorded in these dates, so there is nothing to check."} This does not mean that nothing happened.
              </EmptyState>
            ) : <EmptyState title={empty}>This only covers the selected children and dates.</EmptyState>}
            {kind === "behavior" && !unavailable.behavior && unchecked > 0 && <p className="mt-4 text-sm text-secondary-foreground">{plural(unchecked, "day")} could not be checked because too little was recorded.</p>}
          </SectionCard>
        );
      })}
      {urgent && <SectionCard title="What You Can Do Now" icon={LifeBuoy} iconClassName="text-success"><GuidanceList items={URGENT_GUIDANCE} /></SectionCard>}
    </>
  );
}
