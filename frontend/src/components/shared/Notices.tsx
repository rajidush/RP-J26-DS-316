import { Info, TriangleAlert } from "lucide-react";
import type { ReactNode } from "react";
import { cn } from "@/lib/utils";
import { dashboardService } from "@/services";

export function Notice({ tone = "info", children }: { tone?: "info" | "warning"; children: ReactNode }) {
  const Icon = tone === "warning" ? TriangleAlert : Info;
  return (
    <div className={cn("flex items-start gap-2.5 rounded-lg px-4 py-3 text-sm leading-relaxed",
      tone === "warning" ? "bg-warning-soft text-[#3d2800]" : "bg-secondary text-secondary-foreground")}
    >
      <Icon aria-hidden className="mt-0.5 size-4.5 shrink-0" />
      <div className="min-w-0">{children}</div>
    </div>
  );
}

/** Shown wherever a model result or an AI explanation appears. */
export function AiDisclaimer({ className }: { className?: string }) {
  return (
    <div className={cn("flex items-start gap-2.5 text-sm text-secondary-foreground", className)}>
      <Info aria-hidden className="mt-0.5 size-5 shrink-0" />
      <div className="space-y-1">
        <p>
          AI explanations (XAI) show what influenced a result, not what caused it. This is an AI assessment, not a medical
          or psychological diagnosis.
        </p>
        {dashboardService.isDemo && (
          <p>In this demo, the project's AI models were run on made-up records. The results do not describe a real child.</p>
        )}
      </div>
    </div>
  );
}
