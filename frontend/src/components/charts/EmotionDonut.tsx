import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from "recharts";
import { TooltipBox } from "@/components/charts/chartTheme";
import { percentages } from "@/lib/derive";
import { EMOTION_COLOR, EMOTION_LABEL, plural } from "@/lib/labels";
import { EMOTIONS, type Emotion } from "@/types";

export function EmotionDonut({ counts }: { counts: Record<Emotion, number> }) {
  const share = percentages(EMOTIONS.map((emotion) => counts[emotion]));
  const rows = EMOTIONS.map((emotion, index) => ({ emotion, count: counts[emotion], share: share[index] }));
  const total = rows.reduce((sum, row) => sum + row.count, 0);
  return (
    // The table moves below the chart when the card, not the window, is too narrow for both.
    <div className="@container flex flex-1 flex-col justify-center">
      <div className="flex flex-col items-center justify-center gap-x-10 gap-y-4 @[26rem]:flex-row">
        <div className="relative size-40 shrink-0" aria-hidden>
          <ResponsiveContainer>
            <PieChart accessibilityLayer={false}>
              <Pie data={rows.filter((row) => row.count)} dataKey="count" nameKey="emotion" innerRadius="72%" outerRadius="100%"
                startAngle={90} endAngle={-270} stroke="#fff" strokeWidth={2} rootTabIndex={-1} isAnimationActive={false}
              >
                {rows.filter((row) => row.count).map((row) => <Cell key={row.emotion} fill={EMOTION_COLOR[row.emotion]} />)}
              </Pie>
              <Tooltip wrapperStyle={{ zIndex: 10 }} content={({ payload }) => {
                const row = payload?.[0]?.payload as (typeof rows)[number] | undefined;
                return row ? <TooltipBox title={EMOTION_LABEL[row.emotion]}>{plural(row.count, "session")} ({row.share}%)</TooltipBox> : null;
              }} />
            </PieChart>
          </ResponsiveContainer>
          <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center">
            <span className="text-3xl leading-none font-bold">{total}</span>
            <span className="mt-1 text-sm">{total === 1 ? "Session" : "Sessions"}</span>
          </div>
        </div>
        <table className="text-base whitespace-nowrap">
          <caption className="sr-only">Recorded responses in {plural(total, "session")}</caption>
          <thead className="sr-only"><tr><th scope="col">Category</th><th scope="col">Share</th><th scope="col">Sessions</th></tr></thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.emotion}>
                <th scope="row" className="py-1 pr-10 text-left font-normal">
                  <span aria-hidden className="mr-3 inline-block size-3.5 rounded-full align-[-1px]" style={{ background: EMOTION_COLOR[row.emotion] }} />
                  {EMOTION_LABEL[row.emotion]}
                </th>
                <td className="py-1 text-right font-bold">{row.share}%</td>
                <td className="py-1 pl-1.5">({row.count})</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
