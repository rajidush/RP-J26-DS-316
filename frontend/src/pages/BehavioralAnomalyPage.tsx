import { ChartLine, CircleCheck, CircleHelp, Sparkles, TriangleAlert, type LucideIcon } from "lucide-react";
import { BehaviorTimeline } from "@/components/charts/BehaviorTimeline";
import { Page } from "@/components/layout/Page";
import { BehaviorStatusBadge } from "@/components/shared/BehaviorStatusBadge";
import { BehaviorExplanation } from "@/components/shared/BehaviorExplanation";
import { ChildAvatar } from "@/components/shared/ChildAvatar";
import { AiDisclaimer, Notice } from "@/components/shared/Notices";
import { Records } from "@/components/shared/Records";
import { SectionCard } from "@/components/shared/SectionCard";
import { EmptyState } from "@/components/shared/States";
import { Card } from "@/components/ui/card";
import { useDashboard } from "@/context/DashboardContext";
import { longDate } from "@/lib/dates";
import { behaviorOverview } from "@/lib/derive";
import { BEHAVIOR_DESCRIPTION, plural } from "@/lib/labels";
import { cn } from "@/lib/utils";
import { dashboardService } from "@/services";
import type { BehaviorDay } from "@/types";

const load = dashboardService.getBehavior;

export function BehavioralAnomalyPage() {
  return (
    <Page title="Behavioral Anomaly" description="Days when the AI detected an unusual pattern in the recorded activity.">
      <Records load={load}>{(days) => <Content days={days} />}</Records>
    </Page>
  );
}

function Content({ days }: { days: BehaviorDay[] }) {
  const { selected, range, query } = useDashboard();
  const overview = behaviorOverview(days, query.childIds, range);
  const monitored = selected.filter((child) => child.device);
  return (
    <>
      <div className="grid gap-4 md:grid-cols-3">
        <StatusTile icon={TriangleAlert} className="text-warning" value={overview.assessed ? overview.unusual.length : null} title="Unusual activity">{BEHAVIOR_DESCRIPTION.unusual}</StatusTile>
        <StatusTile icon={CircleCheck} className="text-success" value={overview.assessed ? overview.assessed - overview.unusual.length : null} title="No unusual activity">{BEHAVIOR_DESCRIPTION.typical}</StatusTile>
        <StatusTile icon={CircleHelp} className="text-muted-foreground" value={overview.insufficient} title="Not enough information">{BEHAVIOR_DESCRIPTION.insufficient}</StatusTile>
      </div>
      {monitored.length > 1 && <p className="text-sm text-muted-foreground">Days are counted separately for each child.</p>}

      <div className={cn("grid gap-4", monitored.length > 1 && "xl:grid-cols-2")}>
        {monitored.map((child) => {
          const childDays = days.filter((day) => day.childId === child.id);
          const latest = childDays.find((day) => day.date === range.end)?.status ?? "insufficient";
          return (
            <SectionCard key={child.id} title={`Daily Results: ${child.name}`} icon={ChartLine}
              info="The AI marks each day as unusual or not. It does not rate how serious a day was."
              action={<span className="flex items-center gap-2 text-sm"><span className="text-secondary-foreground">Latest day</span><BehaviorStatusBadge status={latest} /></span>}
            >
              {childDays.length ? <BehaviorTimeline days={childDays} range={range} /> : <EmptyState title="No activity records in these dates">This does not mean that nothing unusual happened.</EmptyState>}
            </SectionCard>
          );
        })}
      </div>

      <h2 className="pt-2 text-xl font-bold tracking-tight">Evidence and Explanations</h2>
      {overview.unusual.length ? (
        <div className={cn("grid gap-4", overview.unusual.length > 1 && "lg:grid-cols-2")}>
          {overview.unusual.map((day) => {
            const child = selected.find((item) => item.id === day.childId)!;
            return (
              <SectionCard key={`${day.childId}${day.date}`} title={`${child.name}, ${longDate(day.date)}`} icon={Sparkles} iconClassName="text-violet" className="border-[#e0dafb] bg-violet-soft">
                <div className="mb-3 flex items-center gap-3"><ChildAvatar style={child.avatar} className="size-10" /><BehaviorStatusBadge status={day.status} /></div>
                <BehaviorExplanation explanation={day.explanation} />
              </SectionCard>
            );
          })}
        </div>
      ) : (
        <Card><EmptyState title={overview.assessed ? "No unusual activity to explain" : "Not enough information to check these dates"}>
          {overview.assessed ? `${plural(overview.assessed, "day")} had enough information, and the AI detected no unusual pattern.` : BEHAVIOR_DESCRIPTION.insufficient}
        </EmptyState></Card>
      )}

      <Notice>Unusual activity is not the same as unsafe activity. Holidays, illness or a new hobby can all change a child's routine.</Notice>
      <AiDisclaimer />
    </>
  );
}

function StatusTile({ icon: Icon, className, value, title, children }: { icon: LucideIcon; className: string; value: number | null; title: string; children: string }) {
  return (
    <Card>
      <div className="flex items-center gap-3"><Icon aria-hidden className={cn("size-8 shrink-0", className)} />
        <div><p className="text-2xl leading-tight font-bold">{value === null ? "Not available" : plural(value, "day")}</p><h2 className="font-semibold">{title}</h2></div>
      </div>
      <p className="mt-2 text-sm leading-relaxed text-secondary-foreground">{children}</p>
    </Card>
  );
}
