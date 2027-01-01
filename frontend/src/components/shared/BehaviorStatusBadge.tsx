import { Check, CircleHelp, TriangleAlert } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { BEHAVIOR_LABEL } from "@/lib/labels";
import type { BehaviorStatus } from "@/types";

const LOOK = {
  typical: { tone: "success", icon: Check },
  unusual: { tone: "warning", icon: TriangleAlert },
  insufficient: { tone: "neutral", icon: CircleHelp },
} as const;

export function BehaviorStatusBadge({ status }: { status: BehaviorStatus }) {
  const { tone, icon: Icon } = LOOK[status];
  return <Badge tone={tone}><Icon aria-hidden />{BEHAVIOR_LABEL[status]}</Badge>;
}
