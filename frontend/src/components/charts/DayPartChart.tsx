import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { ChartTable } from "@/components/charts/ChartTable";
import { axisTick, gridColor, LegendItem, TooltipBox } from "@/components/charts/chartTheme";
import type { DayPartPoint } from "@/lib/derive";
import { DAY_PART_COLOR, DAY_PART_LABEL, formatMinutes } from "@/lib/labels";
import { DAY_PARTS } from "@/types";

const value = (row: DayPartPoint, part: (typeof DAY_PARTS)[number]) => (row[part] === null ? "Not monitored" : formatMinutes(row[part]));

export function DayPartChart({ data }: { data: DayPartPoint[] }) {
  return (
    <div>
      <ul className="mb-3 flex flex-wrap gap-x-5 gap-y-1 text-sm">
        {DAY_PARTS.map((part) => <LegendItem key={part} color={DAY_PART_COLOR[part]}>{DAY_PART_LABEL[part]}</LegendItem>)}
      </ul>
      <div className="h-60" aria-hidden>
        <ResponsiveContainer>
          <BarChart accessibilityLayer={false} data={data} margin={{ top: 4, right: 4, bottom: 0, left: -20 }}>
            <CartesianGrid vertical={false} stroke={gridColor} />
            <XAxis dataKey="label" tick={axisTick} tickLine={false} axisLine={{ stroke: gridColor }} minTickGap={6} />
            <YAxis tickFormatter={(minutes: number) => `${minutes / 60} h`} ticks={[0, 120, 240, 360]} domain={[0, (max: number) => Math.max(360, max)]} tick={axisTick} tickLine={false} axisLine={false} />
            <Tooltip cursor={{ fill: "#eef3ff" }} content={({ payload, label }) => payload?.length ? (
              <TooltipBox title={label}>
                <ul>{DAY_PARTS.map((part) => <LegendItem key={part} color={DAY_PART_COLOR[part]}>{DAY_PART_LABEL[part]}: {value(payload[0].payload as DayPartPoint, part)}</LegendItem>)}</ul>
              </TooltipBox>
            ) : null} />
            {DAY_PARTS.map((part) => (
              <Bar key={part} dataKey={part} stackId="day" fill={DAY_PART_COLOR[part]} stroke="#fff" strokeWidth={1} maxBarSize={44} isAnimationActive={false} />
            ))}
          </BarChart>
        </ResponsiveContainer>
      </div>
      <ChartTable caption="Average screen time by part of the day" columns={["Date", ...DAY_PARTS.map((part) => DAY_PART_LABEL[part])]}
        rows={data.map((row) => [row.label, ...DAY_PARTS.map((part) => value(row, part))])} />
    </div>
  );
}
