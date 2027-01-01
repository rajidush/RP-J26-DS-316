import { Bell, CircleUserRound, Info, Shield } from "lucide-react";
import { useId, useState, type FormEvent } from "react";
import { Page } from "@/components/layout/Page";
import { Notice } from "@/components/shared/Notices";
import { SectionCard } from "@/components/shared/SectionCard";
import { Button } from "@/components/ui/button";
import { Input, Label } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import { useDashboard } from "@/context/DashboardContext";
import { dashboardService } from "@/services";
import type { ParentSettings } from "@/types";
import packageInfo from "../../package.json";

type Toggle = { [Key in keyof ParentSettings]: ParentSettings[Key] extends boolean ? Key : never }[keyof ParentSettings];
interface ToggleRow { key: Toggle; label: string; description: string }

const PRIVACY: ToggleRow[] = [
  { key: "showSessionSummaries", label: "Show session summaries", description: "Show the short, parent-safe summary under each alert." },
  { key: "hideSensitiveReasons", label: "Hide sensitive details", description: "Replace alert reasons and summaries with general wording. Useful when others can see your screen." },
];
const DISPLAY: ToggleRow[] = [
  { key: "showUrgentBadge", label: "Show the alert count in the menu", description: "Show how many urgent alerts there are beside Safety Notifications." },
];
const DELIVERY: ToggleRow[] = [
  { key: "notifyUrgent", label: "Urgent alerts", description: "Tell me when a session is marked urgent." },
  { key: "notifyFlagged", label: "Flagged sessions", description: "Tell me when a session is flagged for review." },
  { key: "weeklySummary", label: "Weekly summary", description: "Send a short summary once a week." },
];

export function SettingsPage() {
  const { settings, setSettings } = useDashboard();
  const id = useId();
  const [draft, setDraft] = useState(settings);
  const [saving, setSaving] = useState(false);
  const [message, setMessage] = useState<{ text: string; error?: boolean } | null>(null);
  const change = (update: Partial<ParentSettings>) => { setDraft({ ...draft, ...update }); setMessage(null); };
  const changed = JSON.stringify(draft) !== JSON.stringify(settings);

  async function save(event: FormEvent) {
    event.preventDefault();
    setSaving(true);
    try {
      const saved = await dashboardService.saveSettings({ ...draft, displayName: draft.displayName.trim() });
      setSettings(saved);
      setDraft(saved);
      setMessage({ text: dashboardService.isDemo ? "Settings saved until you reload the page." : "Settings saved." });
    } catch {
      setMessage({ text: "Your settings could not be saved. Please try again.", error: true });
    } finally {
      setSaving(false);
    }
  }

  const toggles = (rows: ToggleRow[]) => (
    <ul className="divide-y">
      {rows.map(({ key, label, description }) => (
        <li key={key} className="flex items-center justify-between gap-6 py-3.5 first:pt-0 last:pb-0">
          <div><Label htmlFor={`${id}-${key}`} className="text-base">{label}</Label><p id={`${id}-${key}-help`} className="text-sm text-secondary-foreground">{description}</p></div>
          <Switch id={`${id}-${key}`} aria-describedby={`${id}-${key}-help`} checked={draft[key]} onCheckedChange={(checked) => change({ [key]: checked })} />
        </li>
      ))}
    </ul>
  );

  return (
    <Page title="Settings" description="Choose how this dashboard looks and what it shows." filters={false}>
      <form onSubmit={save} className="grid items-start gap-4 xl:grid-cols-2">
        <SectionCard title="Profile" icon={CircleUserRound}>
          <Label htmlFor={`${id}-name`}>Your display name</Label>
          <Input id={`${id}-name`} className="mt-1.5 max-w-sm" required maxLength={60} autoComplete="off" value={draft.displayName} onChange={(event) => change({ displayName: event.target.value })} />
          <p className="mt-2 text-sm text-secondary-foreground">This is a label only. The dashboard has no sign-in or password at this stage.</p>
        </SectionCard>
        <SectionCard title="Privacy Preferences" icon={Shield}>{toggles(PRIVACY)}</SectionCard>
        <SectionCard title="Notification Preferences" icon={Bell}>
          {toggles(DISPLAY)}
          <h3 className="mt-6 mb-3 font-semibold">Messages</h3>
          <div className="mb-4"><Notice tone="warning">Messages are not sent yet. You can set your choices, but you need to open this dashboard to see alerts.</Notice></div>
          {toggles(DELIVERY)}
        </SectionCard>
        <SectionCard title="About This Application" icon={Info}>
          <dl className="grid grid-cols-[auto_1fr] gap-x-6 gap-y-2.5">
            <dt className="text-secondary-foreground">Version</dt><dd>{packageInfo.version} (research prototype)</dd>
            <dt className="text-secondary-foreground">Data source</dt><dd>{dashboardService.isDemo ? "Fictional demo data" : "Monitoring service"}</dd>
            <dt className="text-secondary-foreground">Project</dt><dd>Fully On-Device AI for Detecting Harmful Content and Guiding Children's Digital Safety</dd>
          </dl>
          <p className="mt-4 text-sm leading-relaxed text-secondary-foreground">This prototype has not had a security review and should not be used to protect a real child. AI assessments are not a medical or psychological diagnosis.</p>
        </SectionCard>
        <div className="flex flex-wrap items-center gap-4 xl:col-span-2">
          <Button type="submit" disabled={saving || !changed}>{saving ? "Saving…" : "Save settings"}</Button>
          <p role={message?.error ? "alert" : "status"} className={message?.error ? "text-destructive" : ""}>{message?.text}</p>
        </div>
      </form>
    </Page>
  );
}
