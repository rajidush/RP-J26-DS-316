import { Bar, BarChart, CartesianGrid, Cell, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { ChartTable } from "@/components/charts/ChartTable";
import { axisTick, gridColor, TooltipBox } from "@/components/charts/chartTheme";
import type { ScreenTimePoint } from "@/lib/derive";
import { formatMinutes } from "@/lib/labels";

interface ScreenTimeChartProps {
  data: ScreenTimePoint[];
  /** Limit set by a parent and shared by the selected children; null draws no limit. */
  limit: number | null;
  compact?: boolean;
}

const describe = (minutes: number | null) => (minutes === null ? "Not monitored" : formatMinutes(minutes));

/** Average screen time per child per day. The latest day is highlighted and unmonitored days stay empty. */
export function ScreenTimeChart({ data, limit, compact = false }: ScreenTimeChartProps) {
  const highest = Math.max(limit ?? 0, ...data.map((day) => day.minutes ?? 0));
  const top = Math.max(2, Math.ceil(highest / 120 + 0.1) * 2);
  const ticks = Array.from({ length: top / 2 + 1 }, (_, index) => index * 120);
  return (
    <div className="flex flex-1 flex-col">
      {limit !== null && <p className="text-right text-sm text-violet"><span aria-hidden>- - </span>Daily limit ({formatMinutes(limit)})</p>}
      <div className={compact ? "h-40" : "h-64"} aria-hidden>
        <ResponsiveContainer>
          <BarChart accessibilityLayer={false} data={data} margin={{ top: 6, right: 4, bottom: 0, left: -20 }}>
            <CartesianGrid vertical={false} stroke={gridColor} />
            <XAxis dataKey="label" tick={axisTick} tickLine={false} axisLine={{ stroke: gridColor }} minTickGap={6} />
            <YAxis domain={[0, top * 60]} ticks={ticks} interval={0} tickFormatter={(value: number) => `${value / 60} h`} tick={axisTick} tickLine={false} axisLine={false} />
            <Tooltip cursor={{ fill: "#eef3ff" }} content={({ payload }) => {
              const day = payload?.[0]?.payload as ScreenTimePoint | undefined;
              return day ? <TooltipBox title={day.label}>{describe(day.minutes)}</TooltipBox> : null;
            }} />
            <Bar dataKey="minutes" radius={[4, 4, 0, 0]} maxBarSize={50} isAnimationActive={false}>
              {data.map((day, index) => <Cell key={day.date} fill={index === data.length - 1 ? "#0b5cf5" : "#8abdfb"} />)}
            </Bar>
            {limit !== null && <ReferenceLine y={limit} stroke="#5b2be0" strokeDasharray="7 5" strokeWidth={1.5} />}
          </BarChart>
        </ResponsiveContainer>
      </div>
      <ChartTable hidden={compact} caption="Average screen time per child by day" columns={["Date", "Screen time"]} rows={data.map((day) => [day.label, describe(day.minutes)])} />
    </div>
  );
}
