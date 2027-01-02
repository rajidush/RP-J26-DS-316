import { Check, Minus, TriangleAlert } from "lucide-react";
import { eachDay, shortDate } from "@/lib/dates";
import { BEHAVIOR_LABEL } from "@/lib/labels";
import { cn } from "@/lib/utils";
import type { BehaviorDay, BehaviorStatus, DateRange } from "@/types";

const LOOK: Record<BehaviorStatus, { icon: typeof Check; className: string }> = {
  typical: { icon: Check, className: "bg-success-soft text-success" },
  unusual: { icon: TriangleAlert, className: "bg-warning-soft text-warning ring-2 ring-[#d99a00]" },
  insufficient: { icon: Minus, className: "border border-dashed border-[#7c89ab] text-muted-foreground" },
};

/** One child's result for every day. The model decides unusual or not; no score is shown. */
export function BehaviorTimeline({ days, range }: { days: BehaviorDay[]; range: DateRange }) {
  return (
    <div>
      <ol className="grid grid-cols-4 gap-2 sm:grid-cols-7">
        {eachDay(range).map((date) => {
          const status = days.find((day) => day.date === date)?.status ?? "insufficient";
          const { icon: Icon, className } = LOOK[status];
          return (
            <li key={date} className={cn("flex flex-col items-center gap-1 rounded-lg px-1 py-2 text-sm", className)}>
              <span className="whitespace-nowrap">{shortDate(date)}</span>
              <Icon aria-hidden className="size-5" /><span className="sr-only">: {BEHAVIOR_LABEL[status]}</span>
            </li>
          );
        })}
      </ol>
      <ul aria-hidden className="mt-4 flex flex-wrap gap-x-5 gap-y-1 text-sm">
        {(["typical", "unusual", "insufficient"] as const).map((status) => {
          const Icon = LOOK[status].icon;
          return <li key={status} className="flex items-center gap-1.5"><Icon className="size-4" />{BEHAVIOR_LABEL[status]}</li>;
        })}
      </ul>
    </div>
  );
}
