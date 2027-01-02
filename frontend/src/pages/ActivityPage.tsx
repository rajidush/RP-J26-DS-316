import { Monitor, MonitorOff } from "lucide-react";
import { Page } from "@/components/layout/Page";
import { Notice } from "@/components/shared/Notices";
import { SectionCard } from "@/components/shared/SectionCard";
import { EmptyState } from "@/components/shared/States";

/** No component measures screen time, so this page reads no records and shows no values. */
export function ActivityPage() {
  return (
    <Page title="Activity & Screen Time" description="Screen-time monitoring availability and records." filters={false}>
      <SectionCard title="Screen Time Records" icon={Monitor}>
        <EmptyState icon={MonitorOff} title="Screen time information is not available">
          Total screen time is not monitored, and daily usage records are not currently collected. There is nothing to
          show for any child or date.
        </EmptyState>
        <Notice>
          <strong>Not available does not mean zero.</strong> Your child may have used a device, but this dashboard has no
          record of when or for how long.
        </Notice>
      </SectionCard>
    </Page>
  );
}
