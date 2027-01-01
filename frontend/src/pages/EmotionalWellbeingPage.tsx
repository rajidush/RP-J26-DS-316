import { ChartColumn, Heart, Leaf, Scale, Sparkles } from "lucide-react";
import { EmotionDonut } from "@/components/charts/EmotionDonut";
import { EmotionTrendChart } from "@/components/charts/EmotionTrendChart";
import { Page } from "@/components/layout/Page";
import { ChildAvatar } from "@/components/shared/ChildAvatar";
import { AiDisclaimer, Notice } from "@/components/shared/Notices";
import { Records } from "@/components/shared/Records";
import { SectionCard } from "@/components/shared/SectionCard";
import { EmptyState } from "@/components/shared/States";
import { Badge } from "@/components/ui/badge";
import { useDashboard } from "@/context/DashboardContext";
import { formatRange } from "@/lib/dates";
import { countEmotions, emotionTrend } from "@/lib/derive";
import { EMOTION_COLOR, EMOTION_HELP, EMOTION_LABEL } from "@/lib/labels";
import { assessmentPeriod, patternHeadline, patternReason, sessionSummary } from "@/lib/summary";
import { dashboardService } from "@/services";
import { EMOTIONS, type ChildProfile, type EmotionalAssessment, type EmotionalTrend, type RecordQuery } from "@/types";

const load = async (query: RecordQuery) => {
  const [sessions, assessments] = await Promise.all([
    dashboardService.getSessions(query), dashboardService.getEmotionalAssessments(query.childIds),
  ]);
  return { sessions, assessments };
};

const TREND_TEXT: Record<EmotionalTrend, string> = {
  stable: "Longer trend: the pattern stayed similar across the assessed periods.",
  improving: "Longer trend: the recorded pattern moved towards calmer responses.",
  worsening: "Longer trend: the recorded pattern moved towards more difficult responses.",
  "not enough data": "Longer trend: there are not enough two-week periods yet to describe one.",
};

export function EmotionalWellbeingPage() {
  return (
    <Page title="Emotional Wellbeing" description="How your children's responses were recorded during sessions.">
      <Records load={load}>{(data) => <Content {...data} />}</Records>
    </Page>
  );
}

function Content({ sessions, assessments }: Awaited<ReturnType<typeof load>>) {
  const { selected, range, window: lastRecord } = useDashboard();
  const counts = countEmotions(sessions);
  return (
    <>
      <div className="grid gap-4 lg:grid-cols-2">
        <SectionCard title="Recorded Responses" icon={Heart} detail={formatRange(range)}>
          {sessions.length ? <EmotionDonut counts={counts} /> : <EmptyState title="No sessions in these dates">Try a longer date range.</EmptyState>}
        </SectionCard>
        <SectionCard title="Responses Over Time" icon={ChartColumn} info="Each column shows how many sessions were recorded in each category.">
          {sessions.length ? <EmotionTrendChart data={emotionTrend(sessions, range)} /> : <EmptyState title="No trend to show" />}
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
        {selected.map((child) => <AssessmentCard key={child.id} child={child} lastRecord={lastRecord.end} assessment={assessments.find((item) => item.childId === child.id)} />)}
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
        <EmptyState title="Not enough information yet">
          {child.device ? "There are too few recorded sessions to describe a pattern. This is not a sign that anything is right or wrong." : "No device is linked to this profile."}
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
