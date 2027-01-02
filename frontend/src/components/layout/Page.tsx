import { FlaskConical } from "lucide-react";
import type { ComponentProps, ReactNode } from "react";
import { PageHeader } from "@/components/layout/PageHeader";
import { Notice } from "@/components/shared/Notices";
import { Button } from "@/components/ui/button";
import { useDashboard } from "@/context/DashboardContext";
import { dashboardService } from "@/services";

/** Header, demo label and content spacing shared by every page. */
export function Page({ children, ...header }: ComponentProps<typeof PageHeader> & { children: ReactNode }) {
  const { settingsState, reloadSettings } = useDashboard();
  return (
    <>
      <PageHeader {...header} />
      <div className="space-y-4 p-4 sm:px-5">
        {dashboardService.isDemo && (
          <p role="note" aria-label="Demo data" className="flex items-start gap-2 rounded-lg border border-[#cbb8ff] bg-violet-soft px-3 py-1.5 text-sm text-[#3a1a9c]">
            <FlaskConical aria-hidden className="mt-0.5 size-4 shrink-0" />
            <span><strong>Demo data.</strong> These children and values are fictional. No real monitoring is connected.</span>
          </p>
        )}
        {settingsState === "error" && (
          <Notice tone="warning">
            Your settings could not be loaded, so sensitive details are hidden for now.{" "}
            <Button variant="link" size="link" className="underline" onClick={reloadSettings}>Reload settings</Button>
          </Notice>
        )}
        {children}
      </div>
    </>
  );
}
