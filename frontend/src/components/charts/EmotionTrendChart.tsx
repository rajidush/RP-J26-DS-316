import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { ChartTable } from "@/components/charts/ChartTable";
import { axisTick, gridColor, LegendItem, TooltipBox } from "@/components/charts/chartTheme";
import type { EmotionBucket } from "@/lib/derive";
import { EMOTION_COLOR, EMOTION_LABEL } from "@/lib/labels";
import { EMOTIONS } from "@/types";

export function EmotionTrendChart({ data }: { data: EmotionBucket[] }) {
  return (
    <div>
      <ul className="mb-3 flex flex-wrap gap-x-5 gap-y-1 text-sm">
        {EMOTIONS.map((emotion) => <LegendItem key={emotion} color={EMOTION_COLOR[emotion]}>{EMOTION_LABEL[emotion]}</LegendItem>)}
      </ul>
      <div className="h-60" aria-hidden>
        <ResponsiveContainer>
          <BarChart accessibilityLayer={false} data={data} margin={{ top: 4, right: 4, bottom: 0, left: -28 }}>
            <CartesianGrid vertical={false} stroke={gridColor} />
            <XAxis dataKey="label" tick={axisTick} tickLine={false} axisLine={{ stroke: gridColor }} />
            <YAxis allowDecimals={false} tick={axisTick} tickLine={false} axisLine={false} />
            <Tooltip cursor={{ fill: "#eef3ff" }} content={({ payload, label }) => payload?.length ? (
              <TooltipBox title={label}>
                <ul>{EMOTIONS.map((emotion) => (
                  <LegendItem key={emotion} color={EMOTION_COLOR[emotion]}>{EMOTION_LABEL[emotion]}: {(payload[0].payload as EmotionBucket)[emotion]}</LegendItem>
                ))}</ul>
              </TooltipBox>
            ) : null} />
            {EMOTIONS.map((emotion) => (
              <Bar key={emotion} dataKey={emotion} stackId="sessions" fill={EMOTION_COLOR[emotion]} stroke="#fff" strokeWidth={2} maxBarSize={44} isAnimationActive={false} />
            ))}
          </BarChart>
        </ResponsiveContainer>
      </div>
      <ChartTable caption="Sessions by recorded response over time" columns={["Dates", ...EMOTIONS.map((emotion) => EMOTION_LABEL[emotion])]}
        rows={data.map((row) => [row.label, ...EMOTIONS.map((emotion) => row[emotion])])} />
    </div>
  );
}
