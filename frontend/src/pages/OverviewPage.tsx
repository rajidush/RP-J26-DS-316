import { ArrowRight, Bell, ChevronRight, Heart, Leaf, LifeBuoy, MessageCircleMore, MonitorOff, Sparkles, TrendingUp, TriangleAlert } from "lucide-react";
import { Link, useNavigate } from "react-router-dom";
import { EmotionDonut } from "@/components/charts/EmotionDonut";
import { Page } from "@/components/layout/Page";
import { BehaviorExplanation } from "@/components/shared/BehaviorExplanation";
import { ChildAvatar } from "@/components/shared/ChildAvatar";
import { GuidanceList } from "@/components/shared/GuidanceList";
import { NotificationItem } from "@/components/shared/NotificationItem";
import { AiDisclaimer } from "@/components/shared/Notices";
import { Records } from "@/components/shared/Records";
import { SafetyGuidance } from "@/components/shared/SafetyGuidance";
import { SectionCard } from "@/components/shared/SectionCard";
import { EmptyState, SectionUnavailable } from "@/components/shared/States";
import { SummaryCard } from "@/components/shared/SummaryCard";
import { useDashboard } from "@/context/DashboardContext";
import { longDate, shortDate } from "@/lib/dates";
import { behaviorOverview, byPriority, countEmotions, hasUnknownUrgency } from "@/lib/derive";
import { OVERVIEW_GUIDANCE, selectGuidance } from "@/lib/guidance";
import { ageLabel, BEHAVIOR_LABEL, plural } from "@/lib/labels";
import { settleAll } from "@/lib/settle";
import { assessmentPeriod, behaviorSummary, noExplanation, patternHeadline, sessionSummary } from "@/lib/summary";
import { cn } from "@/lib/utils";
import { dashboardService } from "@/services";
import type { RecordQuery } from "@/types";

/** Each value is null when its request failed. Its section says so, and the others are still shown. */
const load = (query: RecordQuery) => settleAll({
  sessions: dashboardService.getSessions(query), behavior: dashboardService.getBehavior(query),
  notifications: dashboardService.getNotifications(query), assessments: dashboardService.getEmotionalAssessments(query.childIds),
});
type OverviewData = Awaited<ReturnType<typeof load>> & { retry: () => void };

export function OverviewPage() {
  return (
    <Page title="Overview" description="A quick summary of your children's digital wellbeing and safety.">
      <Records load={load}>{(data, retry) => <OverviewContent {...data} retry={retry} />}</Records>
    </Page>
  );
}

const arrowLink = "flex items-center gap-1.5 font-semibold text-primary hover:underline";

function OverviewContent({ sessions, behavior, notifications, assessments, retry }: OverviewData) {
  const { selected, range, query } = useDashboard();
  const monitored = selected.filter((child) => child.device);
  const urgent = notifications?.filter((item) => item.kind === "urgent").length ?? 0;
  const unknownUrgency = notifications?.filter(hasUnknownUrgency).length ?? 0;
  // Each notification keeps its own guidance. Different reasons are never merged into one message.
  const guided = byPriority(notifications ?? []).filter((item) => selectGuidance(item));
  // "No alerts" needs both the notifications and the sessions that they come from.
  const checked = notifications && sessions?.length;
  const alertsMissing = notifications && sessions ? "No sessions were recorded" : "Could not be loaded";
  const escalated = sessions?.filter((session) => session.escalationFlag).length;
  const overview = behavior && behaviorOverview(behavior, query.childIds, range);
  const counts = sessions && countEmotions(sessions);
  const explained = overview?.unusual[0];
  const nothing = overview && noExplanation(overview);
  const explainedChild = selected.find((child) => child.id === explained?.childId);

  return (
    <>
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-[1.15fr_1.25fr_1fr_1.05fr]">
        <SummaryCard to="/notifications" className={urgent ? "border-[#fbd9d9] bg-danger-soft" : unknownUrgency ? "border-[#f6e3ae] bg-warning-soft" : "bg-card"}
          icon={<TriangleAlert className={cn("size-11", urgent ? "text-[#e8202e]" : unknownUrgency ? "text-warning" : "text-muted-foreground")} />}
        >
          <p className={cn("text-xl font-bold", urgent ? "text-destructive" : unknownUrgency && "text-warning")}>{urgent ? plural(urgent, "Urgent Alert") : unknownUrgency ? "Urgency Unknown" : checked ? "No Urgent Alerts" : "Alerts Unavailable"}</p>
          <p>{urgent ? "Need your attention" : unknownUrgency ? `${plural(unknownUrgency, "flagged session")} to review` : checked ? "In the recorded sessions" : alertsMissing}</p>
          {urgent > 0 && unknownUrgency > 0 && <p className="text-sm text-secondary-foreground">{unknownUrgency} more with unknown urgency</p>}
        </SummaryCard>
        <SummaryCard className="border-[#d9e8fb] bg-[#eef6ff]" icon={<MonitorOff className="size-11 text-muted-foreground" />}>
          <p className="font-semibold">Screen time information is not available</p>
          <p className="mt-0.5 text-sm text-secondary-foreground">
            Not available does not mean zero. Your child may have used a device, but this dashboard has no record of when
            or for how long.
          </p>
        </SummaryCard>
        <SummaryCard to="/emotional-wellbeing" className="border-[#e0dafb] bg-violet-soft" icon={<MessageCircleMore className="size-11 text-violet" />}>
          <p className="text-xl font-bold">{sessions ? plural(sessions.length, "Session") : "Sessions Unavailable"}</p>
          <p>{sessions ? `${escalated} escalated` : "Could not be loaded"}</p>
        </SummaryCard>
        <SummaryCard to="/behavioral-anomaly" end={<></>}
          className={overview?.latest === "typical" ? "border-[#d5f0d8] bg-success-soft" : overview?.latest === "unusual" ? "border-[#f6e3ae] bg-warning-soft" : "bg-card"}
          icon={<TrendingUp className={cn("size-11", overview?.latest === "typical" ? "text-[#119a2b]" : overview?.latest === "unusual" ? "text-warning" : "text-muted-foreground")} />}
        >
          <p className="text-xl font-bold">Behavioral Status</p>
          <p className={cn("font-semibold", overview?.latest === "typical" ? "text-success" : overview?.latest === "unusual" ? "text-warning" : "text-muted-foreground")}>
            {overview ? BEHAVIOR_LABEL[overview.latest ?? "insufficient"] : "Could not be loaded"}{overview?.latest === "typical" && <span aria-hidden> ✓</span>}
          </p>
          {overview?.latestDate && <p className="text-sm text-secondary-foreground">Latest day: {shortDate(overview.latestDate)}</p>}
        </SummaryCard>
      </div>

      {guided.length > 0 && (
        <SectionCard title="Safety Guidance" icon={LifeBuoy} iconClassName={urgent ? "text-destructive" : "text-warning"} className={cn("border-2", urgent ? "border-[#f09a9a]" : "border-[#f6e3ae]")}
          action={<Link to="/notifications" className={arrowLink}>Review {urgent ? plural(urgent, "urgent alert") : plural(guided.length, "flagged session")} <ArrowRight aria-hidden className="size-4.5" /></Link>}
        >
          <p className="mb-3">
            Please start here. {urgent > 0 && `${urgent === 1 ? "A session was" : `${urgent} sessions were`} marked as needing a parent at once. `}
            {guided.length > 1 ? "Each session below has its own guidance." : !urgent && "A flagged session may be urgent."}
          </p>
          <div className="@container">
            <div className="grid items-start gap-4 @4xl:grid-cols-2">
              {guided.map((item) => <SafetyGuidance key={item.id} item={item} sessions={sessions} level={3} />)}
            </div>
          </div>
        </SectionCard>
      )}

      <ChildrenCard />

      <div className="grid gap-4 lg:grid-cols-2">
        <SectionCard title="Emotional Wellbeing" icon={Heart} iconClassName="text-secondary-foreground"
          info="How your child's responses were recorded in each session. These are categories, not a diagnosis."
        >
          {!counts ? <SectionUnavailable what="Emotional Wellbeing" onRetry={retry} /> : sessions.length ? <EmotionDonut counts={counts} /> : <EmptyState title="No sessions in these dates" />}
        </SectionCard>

        <SectionCard title="Recent Safety Notifications" icon={Bell} action={<Link to="/notifications" className={arrowLink}>View All <ArrowRight aria-hidden className="size-4.5" /></Link>}>
          {!notifications ? <SectionUnavailable what="Recent Safety Notifications" onRetry={retry} /> : notifications.length
            ? <ul className="divide-y">{byPriority(notifications).slice(0, 2).map((item) => <NotificationItem key={item.id} item={item} />)}</ul>
            : <EmptyState title="No notifications in these dates">Only recorded sessions and monitored days can create notifications.</EmptyState>}
        </SectionCard>

        <SectionCard title="XAI Explanation" icon={Sparkles} iconClassName="text-violet" className="border-[#e0dafb] bg-violet-soft"
          info="Which broad type of activity influenced the latest unusual day. XAI means explainable AI. It cannot tell you why your child did something."
        >
          {!overview ? <SectionUnavailable what="XAI Explanation" onRetry={retry} /> : explained ? (
            <>
              <p className="mb-2 font-semibold">What influenced the result for {explainedChild?.name} on {longDate(explained.date)}</p>
              <BehaviorExplanation explanation={explained.explanation} />
              {overview.unusual.length > 1 && (
                <Link to="/behavioral-anomaly" className={cn(arrowLink, "mt-3 w-fit")}>See all {overview.unusual.length} unusual days <ArrowRight aria-hidden className="size-4.5" /></Link>
              )}
            </>
          ) : (
            <div className="space-y-1 leading-relaxed"><p className="font-semibold">{nothing!.title}</p><p>{nothing!.text}</p></div>
          )}
        </SectionCard>

        <SectionCard title="XAI Summary" icon={Sparkles} iconClassName="text-violet">
          <div className="mb-3 space-y-3 leading-relaxed">
            <section aria-labelledby="summary-emotional" className="rounded-lg bg-secondary px-4 py-3">
              <h3 id="summary-emotional" className="font-semibold">Emotional Pattern</h3>
              <p>{counts ? sessionSummary(counts) : "The session records could not be loaded."}</p>
              {assessments ? <ul className="mt-1.5 space-y-0.5 text-sm">
                {monitored.map((child) => {
                  const assessment = assessments.find((item) => item.childId === child.id);
                  return <li key={child.id}><strong>{child.name}</strong>{assessment && ` (${assessmentPeriod(assessment)})`}: {patternHeadline(assessment)}.</li>;
                })}
              </ul> : <p className="mt-1.5 text-sm">The emotional assessments could not be loaded.</p>}
            </section>
            <section aria-labelledby="summary-behavioral" className="rounded-lg bg-secondary px-4 py-3">
              <h3 id="summary-behavioral" className="font-semibold">Behavioral Anomaly</h3>
              <p>{overview ? behaviorSummary(overview) : "The behavior records could not be loaded."}</p>
              {overview && monitored.length > 1 && <p className="mt-1.5 text-sm">Days are counted separately for each child.</p>}
            </section>
          </div>
          <AiDisclaimer />
        </SectionCard>

        <SectionCard title="Parent Guidance" icon={Leaf} iconClassName="text-[#119a2b]" className="lg:col-span-2">
          {guided.length > 0 && <p className="mb-3 text-sm text-secondary-foreground">General suggestions for later. Please follow the safety guidance at the top of this page first.</p>}
          <GuidanceList items={guided.length ? OVERVIEW_GUIDANCE.slice(1) : OVERVIEW_GUIDANCE} />
        </SectionCard>
      </div>
    </>
  );
}

function ChildrenCard() {
  const { selected, setSelection } = useDashboard();
  const navigate = useNavigate();
  return (
    <SectionCard title={`Your Children (${selected.length})`} action={<Link to="/profiles" className={arrowLink}>Manage Children <ArrowRight aria-hidden className="size-4.5" /></Link>}>
      {/* Sized by the card, not the window: the sidebar takes 283px from 1024px upwards. */}
      <div className="@container">
        <div className="grid gap-4 @4xl:grid-cols-2 @4xl:gap-9 @4xl:px-4">
          {selected.map((child) => (
            <button key={child.id} type="button" onClick={() => { setSelection(child.id); navigate("/emotional-wellbeing"); }}
              className="flex items-center gap-4 rounded-xl border bg-[#f1f5fe] px-4 py-1.5 text-left transition-colors hover:bg-accent @lg:gap-6"
            >
              <ChildAvatar style={child.avatar} />
              <span className="flex min-w-0 flex-1 flex-col gap-1 @2xs:flex-row @2xs:items-center @2xs:gap-4 @lg:gap-6">
                <span className="min-w-0 @2xs:min-w-16 @2xs:flex-1"><span className="block truncate text-xl font-bold">{child.name}</span><span className="block">{ageLabel(child.age)}</span></span>
                <span className="border-[#b9c6e6] @2xs:border-l @2xs:pl-4 @lg:min-w-40 @lg:pl-10">
                  <span className="block font-semibold text-primary">View wellbeing</span>
                </span>
              </span>
              <ChevronRight aria-hidden className="size-6 shrink-0 text-secondary-foreground @max-lg:hidden" />
            </button>
          ))}
        </div>
      </div>
      <p className="mt-3 text-sm text-secondary-foreground">Device monitoring is not currently connected.</p>
    </SectionCard>
  );
}
