import { Check, Clock, Gauge, Minus, Monitor, Moon, Radio, TrendingUp, type LucideIcon } from "lucide-react";
import { DayPartChart } from "@/components/charts/DayPartChart";
import { ScreenTimeChart } from "@/components/charts/ScreenTimeChart";
import { Page } from "@/components/layout/Page";
import { Notice } from "@/components/shared/Notices";
import { Records } from "@/components/shared/Records";
import { SectionCard } from "@/components/shared/SectionCard";
import { EmptyState } from "@/components/shared/States";
import { Card } from "@/components/ui/card";
import { useDashboard } from "@/context/DashboardContext";
import { eachDay, longDate, shortDate } from "@/lib/dates";
import { averageMinutes, dayPartSeries, screenTimeSeries, sharedLimit, totalMinutes } from "@/lib/derive";
import { formatMinutes, plural } from "@/lib/labels";
import { cn } from "@/lib/utils";
import { dashboardService } from "@/services";
import type { ActivityDay, ChildProfile, DateRange } from "@/types";

const load = dashboardService.getActivity;

export function ActivityPage() {
  return (
    <Page title="Activity & Screen Time" description="When and how long devices were used each day.">
      <Notice><strong>Example values only.</strong> The monitoring components do not measure total screen time yet, so this page shows how it could look.</Notice>
      <Records load={load}>{(days) => <Content days={days} />}</Records>
    </Page>
  );
}

function Content({ days }: { days: ActivityDay[] }) {
  const { selected, range } = useDashboard();
  const monitored = selected.filter((child) => child.device);
  const series = screenTimeSeries(days, range);
  const recorded = days.filter((day) => day.screenMinutes);
  const longest = [...recorded].sort((a, b) => totalMinutes(b)! - totalMinutes(a)!)[0];
  const average = recorded.length ? recorded.reduce((sum, day) => sum + totalMinutes(day)!, 0) / recorded.length : null;
  const night = recorded.length ? recorded.reduce((sum, day) => sum + day.screenMinutes!.night, 0) / recorded.length : null;
  const limits = new Map(monitored.flatMap((child) => (child.dailyLimitMinutes ? [[child.id, child.dailyLimitMinutes] as const] : [])));
  const limited = recorded.filter((day) => limits.has(day.childId));
  const over = limited.filter((day) => totalMinutes(day)! > limits.get(day.childId)!).length;
  const name = (id: string) => monitored.find((child) => child.id === id)?.name;

  return (
    <>
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Stat icon={Clock} label="Daily average per child" value={average === null ? null : formatMinutes(average)} />
        <Stat icon={TrendingUp} label="Longest day" value={longest ? formatMinutes(totalMinutes(longest)!) : null} detail={longest && `${name(longest.childId)}, ${shortDate(longest.date)}`} />
        <Stat icon={Gauge} label="Days over the limit" value={!limits.size ? "No limit set" : limited.length ? plural(over, "day") : null} detail={limits.size ? `Of ${plural(limited.length, "monitored day")} with a limit` : undefined} />
        <Stat icon={Moon} label="Late-night average" value={night === null ? null : formatMinutes(night)} detail="10 pm – 6 am" />
      </div>
      {recorded.length ? (
        <div className="grid gap-4 xl:grid-cols-2">
          <SectionCard title="Daily Screen Time" icon={Monitor} info="Daily average per child, using monitored days only. The darker bar is the latest day.">
            <ScreenTimeChart data={series} limit={sharedLimit(monitored)} />
          </SectionCard>
          <SectionCard title="Time of Day" icon={Clock} info="Average screen time per child in each part of the day."><DayPartChart data={dayPartSeries(days, range)} /></SectionCard>
        </div>
      ) : <Card><EmptyState title="Screen time was not monitored in these dates">There are no values to show. Nothing is estimated.</EmptyState></Card>}
      <div className={cn("grid items-start gap-4", monitored.length > 1 && "lg:grid-cols-2")}>
        {monitored.map((child) => <ChildActivityCard key={child.id} child={child} days={days.filter((day) => day.childId === child.id)} range={range} />)}
      </div>
    </>
  );
}

function Stat({ icon: Icon, label, value, detail }: { icon: LucideIcon; label: string; value: string | null; detail?: string }) {
  return (
    <Card className="flex items-center gap-4">
      <span aria-hidden className="grid size-12 shrink-0 place-items-center rounded-full bg-accent text-primary"><Icon className="size-6" /></span>
      <div><h2 className="text-sm text-secondary-foreground">{label}</h2><p className="text-xl font-bold">{value ?? "Not available"}</p>{detail && value && <p className="text-sm text-secondary-foreground">{detail}</p>}</div>
    </Card>
  );
}

function ChildActivityCard({ child, days, range }: { child: ChildProfile; days: ActivityDay[]; range: DateRange }) {
  const average = averageMinutes(days, child.id);
  const observed = days.filter((day) => day.languageFlags !== null);
  const flags = observed.reduce((sum, day) => sum + day.languageFlags!, 0);
  return (
    <SectionCard title={child.name} icon={Radio}>
      <p className="mb-4 leading-relaxed">
        {average === null ? "Screen time was not monitored in these dates." : `Average screen time was ${formatMinutes(average)} a day.${child.dailyLimitMinutes ? ` The daily limit you set is ${formatMinutes(child.dailyLimitMinutes)}.` : ""}`}{" "}
        {observed.length ? `${plural(flags, "language flag")} recorded over ${plural(observed.length, "monitored day")}.` : "Language monitoring was not available."}
      </p>
      <h3 className="mb-2 font-semibold">Monitoring availability</h3>
      <div className="space-y-3">
        <Availability label="Screen time records" dates={eachDay(range)} available={(date) => Boolean(days.find((day) => day.date === date)?.screenMinutes)} />
        <Availability label="Language monitoring" dates={eachDay(range)} available={(date) => typeof days.find((day) => day.date === date)?.languageFlags === "number"} />
      </div>
      <p className="mt-3 text-sm text-secondary-foreground">A dash means no information for that day. It does not mean zero activity.</p>
    </SectionCard>
  );
}

function Availability({ label, dates, available }: { label: string; dates: string[]; available: (date: string) => boolean }) {
  const count = dates.filter(available).length;
  return (
    <div>
      <p className="mb-1.5 text-sm">{label}: <strong>{count} of {plural(dates.length, "day")}</strong></p>
      <ul className="flex flex-wrap gap-1.5">
        {dates.map((date) => {
          const on = available(date);
          return (
            <li key={date} title={`${longDate(date)}: ${on ? "available" : "not available"}`} className={cn("grid size-7 place-items-center rounded-md", on ? "bg-success-soft text-success" : "border border-dashed border-[#7c89ab] text-muted-foreground")}>
              {on ? <Check aria-hidden className="size-4" /> : <Minus aria-hidden className="size-4" />}<span className="sr-only">{shortDate(date)}: {on ? "available" : "not available"}</span>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
