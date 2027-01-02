import { ChartColumn, Heart, Leaf, Scale, Sparkles } from "lucide-react";
import { EmotionDonut } from "@/components/charts/EmotionDonut";
import { EmotionTrendChart } from "@/components/charts/EmotionTrendChart";
import { Page } from "@/components/layout/Page";
import { ChildAvatar } from "@/components/shared/ChildAvatar";
import { AiDisclaimer, Notice } from "@/components/shared/Notices";
import { Records } from "@/components/shared/Records";
import { SectionCard } from "@/components/shared/SectionCard";
import { EmptyState, SectionUnavailable } from "@/components/shared/States";
import { Badge } from "@/components/ui/badge";
import { useDashboard } from "@/context/DashboardContext";
import { formatRange } from "@/lib/dates";
import { countEmotions, emotionTrend } from "@/lib/derive";
import { EMOTION_COLOR, EMOTION_HELP, EMOTION_LABEL } from "@/lib/labels";
import { settleAll } from "@/lib/settle";
import { assessmentPeriod, patternHeadline, patternReason, sessionSummary } from "@/lib/summary";
import { dashboardService } from "@/services";
import { EMOTIONS, type ChildProfile, type EmotionalAssessment, type EmotionalTrend, type RecordQuery } from "@/types";

/** Each value is null when its request failed. */
const load = (query: RecordQuery) => settleAll({
  sessions: dashboardService.getSessions(query), assessments: dashboardService.getEmotionalAssessments(query.childIds),
});

const TREND_TEXT: Record<EmotionalTrend, string> = {
  stable: "Longer trend: the pattern stayed similar across the assessed periods.",
  improving: "Longer trend: the recorded pattern moved towards calmer responses.",
  worsening: "Longer trend: the recorded pattern moved towards more difficult responses.",
  "not enough data": "Longer trend: there are not enough two-week periods yet to describe one.",
};

export function EmotionalWellbeingPage() {
  return (
    <Page title="Emotional Wellbeing" description="How your children's responses were recorded during sessions.">
      <Records load={load}>{(data, retry) => <Content {...data} retry={retry} />}</Records>
    </Page>
  );
}

function Content({ sessions, assessments, retry }: Awaited<ReturnType<typeof load>> & { retry: () => void }) {
  const { selected, range, window: lastRecord } = useDashboard();
  return (
    <>
      <div className="grid gap-4 lg:grid-cols-2">
        <SectionCard title="Recorded Responses" icon={Heart} detail={formatRange(range)}>
          {!sessions ? <SectionUnavailable what="Recorded Responses" onRetry={retry} /> : sessions.length ? <EmotionDonut counts={countEmotions(sessions)} /> : <EmptyState title="No sessions in these dates">Try a longer date range.</EmptyState>}
        </SectionCard>
        <SectionCard title="Responses Over Time" icon={ChartColumn} info="Each column shows how many sessions were recorded in each category.">
          {!sessions ? <SectionUnavailable what="Responses Over Time" onRetry={retry} /> : sessions.length ? <EmotionTrendChart data={emotionTrend(sessions, range)} /> : <EmptyState title="No trend to show" />}
        </SectionCard>
      </div>

      <SectionCard title="What the Categories Mean">
        <dl className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
          {EMOTIONS.map((emotion) => (
            <div key={emotion} className="rounded-lg bg-muted p-4">
              <dt className="flex items-center gap-2 font-semibold"><span aria-hidden className="size-3.5 rounded-full" style={{ background: EMOTION_COLOR[emotion] }} />{EMOTION_LABEL[emotion]}</dt>
              <dd className="mt-1 text-sm leading-relaxed">{EMOTION_HELP[emotion]}</dd>
            </div>
          ))}
        </dl>
      </SectionCard>

      <div className="grid items-start gap-4 lg:grid-cols-2">
        {selected.map((child) => !assessments && child.device ? (
          <SectionCard key={child.id} title={`AI Explanation: ${child.name}`} icon={Sparkles} iconClassName="text-violet">
            <SectionUnavailable what={`AI Explanation: ${child.name}`} onRetry={retry} />
          </SectionCard>
        ) : <AssessmentCard key={child.id} child={child} lastRecord={lastRecord.end} assessment={assessments?.find((item) => item.childId === child.id)} />)}
      </div>

      <SectionCard title="Limits of This Information" icon={Scale} iconClassName="text-secondary-foreground">
        <ul className="mb-4 list-disc space-y-1.5 pl-5 leading-relaxed">
          <li>Only recorded sessions are counted. They show part of your child's day, not how your child feels overall.</li>
          <li>Small numbers of sessions can change the percentages a lot.</li>
          <li>When the evidence is mixed or limited, no emotional pattern is named and the advice stays general.</li>
        </ul>
        <AiDisclaimer />
      </SectionCard>
    </>
  );
}

function AssessmentCard({ child, assessment, lastRecord }: { child: ChildProfile; assessment?: EmotionalAssessment; lastRecord: string }) {
  if (!assessment?.pattern || assessment.reason === "insufficient_observations") {
    return (
      <SectionCard title={`AI Explanation: ${child.name}`} icon={Sparkles} iconClassName="text-violet">
        <EmptyState title={child.device ? "Not enough information yet" : "Monitoring data is not available"}>
          {child.device ? "There are too few recorded sessions to describe a pattern. This is not a sign that anything is right or wrong." : "Device monitoring is not currently connected, so there are no recorded sessions to describe."}
        </EmptyState>
      </SectionCard>
    );
  }
  const supported = assessment.patternSupported;
  return (
    <SectionCard title={`AI Explanation: ${child.name}`} icon={Sparkles} iconClassName="text-violet" action={<Badge tone={supported ? "info" : "neutral"}>{supported ? "Supported by records" : "Limited evidence"}</Badge>}>
      <div className="mb-4 flex items-center gap-4">
        <ChildAvatar style={child.avatar} className="size-12" />
        <div>
          <p className="text-sm text-secondary-foreground">Assessment period: {assessmentPeriod(assessment)}{assessment.periodEnd > lastRecord && " (still in progress)"}</p>
          <p className="font-semibold">{patternHeadline(assessment)}</p>
        </div>
      </div>
      <dl className="space-y-3 leading-relaxed">
        <div><dt className="font-semibold">What was recorded</dt><dd>{sessionSummary(assessment.counts)}</dd></div>
        <div><dt className="font-semibold">What the AI used</dt><dd>{patternReason(assessment)}</dd></div>
        <div><dt className="font-semibold">Change over time</dt><dd>{assessment.change} {TREND_TEXT[assessment.trend]}</dd></div>
      </dl>
      <p className="mt-4 flex items-start gap-3 rounded-lg bg-success-soft px-4 py-3"><Leaf aria-hidden className="mt-0.5 size-5 shrink-0 text-success" /><span><span className="sr-only">Guidance: </span>{assessment.guidance}</span></p>
      {assessment.guidanceTier === "neutral" && <div className="mt-3"><Notice>This is general advice, because the evidence does not support anything more specific.</Notice></div>}
    </SectionCard>
  );
}
