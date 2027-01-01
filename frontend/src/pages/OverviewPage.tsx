import { ArrowRight, Bell, ChevronRight, Heart, Leaf, LifeBuoy, MessageCircleMore, Monitor, Sparkles, TrendingUp, TriangleAlert } from "lucide-react";
import { Link, useNavigate } from "react-router-dom";
import { EmotionDonut } from "@/components/charts/EmotionDonut";
import { ScreenTimeChart } from "@/components/charts/ScreenTimeChart";
import { Page } from "@/components/layout/Page";
import { BehaviorExplanation } from "@/components/shared/BehaviorExplanation";
import { ChildAvatar } from "@/components/shared/ChildAvatar";
import { GuidanceList } from "@/components/shared/GuidanceList";
import { NotificationItem } from "@/components/shared/NotificationItem";
import { AiDisclaimer } from "@/components/shared/Notices";
import { Records } from "@/components/shared/Records";
import { SectionCard } from "@/components/shared/SectionCard";
import { EmptyState } from "@/components/shared/States";
import { LimitRing, SummaryCard } from "@/components/shared/SummaryCard";
import { useDashboard } from "@/context/DashboardContext";
import { longDate, shortDate } from "@/lib/dates";
import { averageMinutes, behaviorOverview, byPriority, countEmotions, hasUnknownUrgency, screenTimeSeries, screenTimeTotals, sharedLimit } from "@/lib/derive";
import { OVERVIEW_GUIDANCE, URGENT_GUIDANCE } from "@/lib/guidance";
import { BEHAVIOR_LABEL, formatMinutes, plural } from "@/lib/labels";
import { assessmentPeriod, behaviorSummary, noExplanation, patternHeadline, sessionSummary } from "@/lib/summary";
import { cn } from "@/lib/utils";
import { dashboardService } from "@/services";
import type { RecordQuery } from "@/types";

const load = async (query: RecordQuery) => {
  const [sessions, behavior, activity, notifications, assessments] = await Promise.all([
    dashboardService.getSessions(query), dashboardService.getBehavior(query),
    dashboardService.getActivity(query), dashboardService.getNotifications(query),
    dashboardService.getEmotionalAssessments(query.childIds),
  ]);
  return { sessions, behavior, activity, notifications, assessments };
};
type OverviewData = Awaited<ReturnType<typeof load>>;

export function OverviewPage() {
  return (
    <Page title="Overview" description="A quick summary of your children's digital wellbeing and safety.">
      <Records load={load}>{(data) => <OverviewContent {...data} />}</Records>
    </Page>
  );
}

const arrowLink = "flex items-center gap-1.5 font-semibold text-primary hover:underline";

function OverviewContent({ sessions, behavior, activity, notifications, assessments }: OverviewData) {
  const { selected, selection, range, query } = useDashboard();
  const monitored = selected.filter((child) => child.device);
  const scope = selection === "all" ? "All Children" : selected[0].name;
  const urgent = notifications.filter((item) => item.kind === "urgent").length;
  const unknownUrgency = notifications.filter(hasUnknownUrgency).length;
  const escalated = sessions.filter((session) => session.escalationFlag).length;
  const totals = screenTimeTotals(activity, monitored);
  const overview = behaviorOverview(behavior, query.childIds, range);
  const counts = countEmotions(sessions);
  const explained = overview.unusual[0];
  const nothing = noExplanation(overview);
  const explainedChild = selected.find((child) => child.id === explained?.childId);

  return (
    <>
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-[1.15fr_1.25fr_1fr_1.05fr]">
        <SummaryCard to="/notifications" className={urgent ? "border-[#fbd9d9] bg-danger-soft" : unknownUrgency ? "border-[#f6e3ae] bg-warning-soft" : "bg-card"}
          icon={<TriangleAlert className={cn("size-11", urgent ? "text-[#e8202e]" : unknownUrgency ? "text-warning" : "text-muted-foreground")} />}
        >
          <p className={cn("text-xl font-bold", urgent ? "text-destructive" : unknownUrgency && "text-warning")}>{urgent ? plural(urgent, "Urgent Alert") : unknownUrgency ? "Urgency Unknown" : sessions.length ? "No Urgent Alerts" : "Alerts Unavailable"}</p>
          <p>{urgent ? "Need your attention" : unknownUrgency ? `${plural(unknownUrgency, "flagged session")} to review` : sessions.length ? "In the recorded sessions" : "No sessions were recorded"}</p>
          {urgent > 0 && unknownUrgency > 0 && <p className="text-sm text-secondary-foreground">{unknownUrgency} more with unknown urgency</p>}
        </SummaryCard>
        <SummaryCard to="/activity" className="border-[#d9e8fb] bg-[#eef6ff]" end={totals?.limit ? <LimitRing percent={Math.round((totals.minutes / totals.limit) * 100)} /> : undefined}
          icon={<Monitor className="size-11 text-primary" />}
        >
          <p className="font-semibold">Total Screen Time</p>
          {totals ? (
            <>
              <p className="whitespace-nowrap"><span className="text-xl font-bold">{formatMinutes(totals.minutes)}</span> / day</p>
              <p className="text-sm text-secondary-foreground">Across {plural(totals.children, "child", "children")}</p>
            </>
          ) : <p>Not available</p>}
        </SummaryCard>
        <SummaryCard to="/emotional-wellbeing" className="border-[#e0dafb] bg-violet-soft" icon={<MessageCircleMore className="size-11 text-violet" />}>
          <p className="text-xl font-bold">{plural(sessions.length, "Session")}</p>
          <p>{escalated} escalated</p>
        </SummaryCard>
        <SummaryCard to="/behavioral-anomaly" end={<></>}
          className={overview.latest === "typical" ? "border-[#d5f0d8] bg-success-soft" : overview.latest === "unusual" ? "border-[#f6e3ae] bg-warning-soft" : "bg-card"}
          icon={<TrendingUp className={cn("size-11", overview.latest === "typical" ? "text-[#119a2b]" : overview.latest === "unusual" ? "text-warning" : "text-muted-foreground")} />}
        >
          <p className="text-xl font-bold">Behavioral Status</p>
          <p className={cn("font-semibold", overview.latest === "typical" ? "text-success" : overview.latest === "unusual" ? "text-warning" : "text-muted-foreground")}>
            {BEHAVIOR_LABEL[overview.latest ?? "insufficient"]}{overview.latest === "typical" && <span aria-hidden> ✓</span>}
          </p>
          {overview.latestDate && <p className="text-sm text-secondary-foreground">Latest day: {shortDate(overview.latestDate)}</p>}
        </SummaryCard>
      </div>

      {urgent > 0 && (
        <SectionCard title="Safety Guidance" icon={LifeBuoy} iconClassName="text-destructive" className="border-2 border-[#f09a9a]"
          action={<Link to="/notifications" className={arrowLink}>Review {plural(urgent, "urgent alert")} <ArrowRight aria-hidden className="size-4.5" /></Link>}
        >
          <p className="mb-3">Please start here. {urgent === 1 ? "A session was" : `${urgent} sessions were`} marked as needing a parent at once.</p>
          <GuidanceList items={URGENT_GUIDANCE} />
        </SectionCard>
      )}

      <ChildrenCard activity={activity} />

      <div className="grid gap-4 lg:grid-cols-2">
        <SectionCard title="Emotional Wellbeing" icon={Heart} iconClassName="text-secondary-foreground"
          info="How your child's responses were recorded in each session. These are categories, not a diagnosis."
        >
          {sessions.length ? <EmotionDonut counts={counts} /> : <EmptyState title="No sessions in these dates" />}
        </SectionCard>

        <SectionCard title="Screen Time" detail={scope} icon={Monitor}
          info="Daily average per child, using monitored days only. The darker bar is the latest day."
        >
          {totals ? <ScreenTimeChart compact data={screenTimeSeries(activity, range)} limit={sharedLimit(monitored)} />
            : <EmptyState title="Screen time was not monitored in these dates" />}
        </SectionCard>

        <SectionCard title="Recent Safety Notifications" icon={Bell} action={<Link to="/notifications" className={arrowLink}>View All <ArrowRight aria-hidden className="size-4.5" /></Link>}>
          {notifications.length
            ? <ul className="divide-y">{byPriority(notifications).slice(0, 2).map((item) => <NotificationItem key={item.id} item={item} />)}</ul>
            : <EmptyState title="No notifications in these dates">Only recorded sessions and monitored days can create notifications.</EmptyState>}
        </SectionCard>

        <SectionCard title="XAI Explanation" icon={Sparkles} iconClassName="text-violet" className="border-[#e0dafb] bg-violet-soft"
          info="Which broad type of activity influenced the latest unusual day. XAI means explainable AI. It cannot tell you why your child did something."
        >
          {explained ? (
            <>
              <p className="mb-2 font-semibold">What influenced the result for {explainedChild?.name} on {longDate(explained.date)}</p>
              <BehaviorExplanation explanation={explained.explanation} />
              {overview.unusual.length > 1 && (
                <Link to="/behavioral-anomaly" className={cn(arrowLink, "mt-3 w-fit")}>See all {overview.unusual.length} unusual days <ArrowRight aria-hidden className="size-4.5" /></Link>
              )}
            </>
          ) : (
            <div className="space-y-1 leading-relaxed"><p className="font-semibold">{nothing.title}</p><p>{nothing.text}</p></div>
          )}
        </SectionCard>

        <SectionCard title="XAI Summary" icon={Sparkles} iconClassName="text-violet">
          <div className="mb-3 space-y-3 leading-relaxed">
            <section aria-labelledby="summary-emotional" className="rounded-lg bg-secondary px-4 py-3">
              <h3 id="summary-emotional" className="font-semibold">Emotional Pattern</h3>
              <p>{sessionSummary(counts)}</p>
              <ul className="mt-1.5 space-y-0.5 text-sm">
                {monitored.map((child) => {
                  const assessment = assessments.find((item) => item.childId === child.id);
                  return <li key={child.id}><strong>{child.name}</strong>{assessment && ` (${assessmentPeriod(assessment)})`}: {patternHeadline(assessment)}.</li>;
                })}
              </ul>
            </section>
            <section aria-labelledby="summary-behavioral" className="rounded-lg bg-secondary px-4 py-3">
              <h3 id="summary-behavioral" className="font-semibold">Behavioral Anomaly</h3>
              <p>{behaviorSummary(overview)}</p>
              {monitored.length > 1 && <p className="mt-1.5 text-sm">Days are counted separately for each child.</p>}
            </section>
          </div>
          <AiDisclaimer />
        </SectionCard>

        <SectionCard title="Parent Guidance" icon={Leaf} iconClassName="text-[#119a2b]">
          {urgent > 0 && <p className="mb-3 text-sm text-secondary-foreground">General suggestions for later. Please follow the safety guidance at the top of this page first.</p>}
          <GuidanceList items={urgent ? OVERVIEW_GUIDANCE.slice(1) : OVERVIEW_GUIDANCE} />
        </SectionCard>
      </div>
    </>
  );
}

function ChildrenCard({ activity }: Pick<OverviewData, "activity">) {
  const { selected, setSelection } = useDashboard();
  const navigate = useNavigate();
  return (
    <SectionCard title={`Your Children (${selected.length})`} action={<Link to="/profiles" className={arrowLink}>Manage Children <ArrowRight aria-hidden className="size-4.5" /></Link>}>
      {/* Sized by the card, not the window: the sidebar takes 283px from 1024px upwards. */}
      <div className="@container">
        <div className="grid gap-4 @4xl:grid-cols-2 @4xl:gap-9 @4xl:px-4">
          {selected.map((child) => {
            const average = averageMinutes(activity, child.id);
            return (
              <button key={child.id} type="button" onClick={() => { setSelection(child.id); navigate("/activity"); }}
                className="flex items-center gap-4 rounded-xl border bg-[#f1f5fe] px-4 py-1.5 text-left transition-colors hover:bg-accent @lg:gap-6"
              >
                <ChildAvatar style={child.avatar} />
                <span className="flex min-w-0 flex-1 flex-col gap-1 @2xs:flex-row @2xs:items-center @2xs:gap-4 @lg:gap-6">
                  <span className="min-w-0 @2xs:min-w-16 @2xs:flex-1"><span className="block truncate text-xl font-bold">{child.name}</span><span className="block">{child.age} years</span></span>
                  <span className="border-[#b9c6e6] @2xs:border-l @2xs:pl-4 @lg:min-w-40 @lg:pl-10">
                    <span className="block text-lg font-bold whitespace-nowrap @lg:text-xl">{average === null ? "No data" : formatMinutes(average)}</span>
                    <span className="block">{child.device ? "Screen Time" : "No linked device"}</span>
                  </span>
                </span>
                <ChevronRight aria-hidden className="size-6 shrink-0 text-secondary-foreground @max-lg:hidden" />
                <span className="sr-only">Open activity</span>
              </button>
            );
          })}
        </div>
      </div>
    </SectionCard>
  );
}
