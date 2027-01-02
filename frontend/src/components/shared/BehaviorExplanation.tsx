import { CalendarDays, MessagesSquare, Monitor, type LucideIcon } from "lucide-react";
import type { ActivityGroup, BehaviorExplanationReview } from "@/types";

const GROUP: Record<ActivityGroup, { icon: LucideIcon; label: string; meaning: string }> = {
  "Screen activity": {
    icon: Monitor, label: "Screen activity",
    meaning: "This means screen content that monitoring flagged. It does not mean time spent on screens.",
  },
  "Language activity": {
    icon: MessagesSquare, label: "Language activity",
    meaning: "This means language that monitoring flagged. It does not show what was said or why.",
  },
  "Calendar context": {
    icon: CalendarDays, label: "Weekday or weekend",
    meaning: "This means whether the day was a weekday or a weekend. It is not something your child did.",
  },
};

/**
 * Words one explanation review for a day marked as unusual. Component 4 names at most one
 * broad group, so nothing more specific is ever shown.
 */
export function BehaviorExplanation({ explanation }: { explanation: BehaviorExplanationReview | null }) {
  if (!explanation || explanation.status === "invalid" || explanation.status === "insufficient_data") {
    return <p className="leading-relaxed">The AI marked this day as unusual, but no explanation is available. We cannot say what influenced the result.</p>;
  }
  const group = explanation.status === "supported" && explanation.group ? GROUP[explanation.group] : undefined;
  if (!group) {
    return <p className="leading-relaxed">The AI marked this day as unusual, but could not identify one clear type of activity behind the result.</p>;
  }
  const Icon = group.icon;
  return (
    <div className="space-y-3 leading-relaxed">
      <div className="flex items-start gap-4 rounded-lg bg-white/60 px-3 py-2.5">
        <Icon aria-hidden className="mt-0.5 size-6 shrink-0 text-violet" />
        <div>
          <p><strong>{group.label}</strong> contributed to this day looking more unusual to the AI.</p>
          <p className="text-sm text-secondary-foreground">{group.meaning}</p>
        </div>
      </div>
      <p className="text-sm">
        {explanation.corroborated
          ? "Two explanation methods (SHAP and LIME) pointed to this same broad type of activity. They do not confirm a specific event or cause."
          : "The main explanation method (SHAP) pointed to this type of activity, but a second method (LIME) did not confirm it. Please treat it with caution."}
      </p>
    </div>
  );
}
