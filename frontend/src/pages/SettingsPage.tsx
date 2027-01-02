import { Bell, CircleUserRound, Info, Shield } from "lucide-react";
import { useEffect, useId, useState, type FormEvent } from "react";
import { useBeforeUnload, useBlocker } from "react-router-dom";
import { Page } from "@/components/layout/Page";
import { Notice } from "@/components/shared/Notices";
import { SectionCard } from "@/components/shared/SectionCard";
import { ErrorState, LoadingState } from "@/components/shared/States";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Dialog } from "@/components/ui/dialog";
import { Input, Label } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import { useDashboard } from "@/context/DashboardContext";
import { dashboardService } from "@/services";
import type { ParentSettings } from "@/types";
import packageInfo from "../../package.json";

type Toggle = { [Key in keyof ParentSettings]: ParentSettings[Key] extends boolean ? Key : never }[keyof ParentSettings];
interface ToggleRow { key: Toggle; label: string; description: string; unavailable?: boolean }

const PRIVACY: ToggleRow[] = [
  { key: "showSessionSummaries", label: "Show session summaries", description: "Show a short, parent-safe summary under an alert when its record includes one." },
  { key: "hideSensitiveReasons", label: "Hide sensitive details", description: "Replace alert reasons and summaries with general wording. Useful when others can see your screen." },
];
const DISPLAY: ToggleRow[] = [
  { key: "showUrgentBadge", label: "Show the alert count in the menu", description: "Show how many urgent alerts there are beside Safety Notifications." },
];
const DELIVERY: ToggleRow[] = [
  { key: "notifyUrgent", label: "Urgent alerts", description: "Tell me when a session is marked urgent." },
  { key: "notifyFlagged", label: "Flagged sessions", description: "Tell me when a session is flagged for review." },
  { key: "weeklySummary", label: "Weekly summary", description: "Weekly summaries are not created or sent yet.", unavailable: true },
];

const HEADER = { title: "Settings", description: "Choose how this dashboard looks and what it shows.", filters: false };

/** The form opens only with the saved settings, so that it can never overwrite them with placeholder values. */
export function SettingsPage() {
  const { settingsState, reloadSettings } = useDashboard();
  if (settingsState === "ready") return <SettingsForm />;
  return (
    <Page {...HEADER}>
      {settingsState === "loading" ? <LoadingState />
        : <ErrorState message="Your settings could not be loaded." note="Your saved choices have not been changed." onRetry={reloadSettings} />}
    </Page>
  );
}

function SettingsForm() {
  const { settings, setSettings } = useDashboard();
  const id = useId();
  const [draft, setDraft] = useState(settings);
  const [saving, setSaving] = useState(false);
  const [nameError, setNameError] = useState("");
  const [message, setMessage] = useState<{ text: string; error?: boolean } | null>(null);
  const change = (update: Partial<ParentSettings>) => { setDraft({ ...draft, ...update }); setMessage(null); setNameError(""); };
  const changed = JSON.stringify(draft) !== JSON.stringify(settings);

  const blocker = useBlocker(({ currentLocation, nextLocation }) => changed && currentLocation.pathname !== nextLocation.pathname);
  useBeforeUnload((event) => { if (changed) event.preventDefault(); });
  // Saving finished while the question was open, so there is nothing left to lose.
  useEffect(() => { if (blocker.state === "blocked" && !changed) blocker.proceed(); }, [blocker, changed]);

  async function save(event: FormEvent) {
    event.preventDefault();
    if (!draft.displayName.trim()) {
      document.getElementById(`${id}-name`)?.focus();
      return setNameError("Enter a display name.");
    }
    setSaving(true);
    try {
      const saved = await dashboardService.saveSettings({ ...draft, displayName: draft.displayName.trim() });
      setSettings(saved);
      // Keeps anything that was changed while saving.
      setDraft((current) => (current === draft ? saved : current));
      setMessage({ text: dashboardService.isDemo ? "Settings saved until you reload the page." : "Settings saved." });
    } catch {
      setMessage({ text: "Your settings could not be saved. Please try again.", error: true });
    } finally {
      setSaving(false);
    }
  }

  const toggles = (rows: ToggleRow[]) => (
    <ul className="divide-y">
      {rows.map(({ key, label, description, unavailable }) => (
        <li key={key} className="flex items-center justify-between gap-6 py-3.5 first:pt-0 last:pb-0">
          <div><div className="flex flex-wrap items-center gap-x-2.5 gap-y-1"><Label htmlFor={`${id}-${key}`} className="text-base">{label}</Label>{unavailable && <Badge>Not available yet</Badge>}</div><p id={`${id}-${key}-help`} className="text-sm text-secondary-foreground">{description}</p></div>
          <Switch id={`${id}-${key}`} aria-describedby={`${id}-${key}-help`} checked={draft[key]} onCheckedChange={(checked) => change({ [key]: checked })} />
        </li>
      ))}
    </ul>
  );

  return (
    <Page {...HEADER}>
      <form onSubmit={save} className="grid items-start gap-4 xl:grid-cols-2">
        <SectionCard title="Profile" icon={CircleUserRound}>
          <Label htmlFor={`${id}-name`}>Your display name</Label>
          <Input id={`${id}-name`} className="mt-1.5 max-w-sm" required maxLength={60} autoComplete="off" aria-invalid={Boolean(nameError)} aria-describedby={nameError ? `${id}-name-error` : undefined} value={draft.displayName} onChange={(event) => change({ displayName: event.target.value })} />
          {nameError && <p id={`${id}-name-error`} role="alert" className="mt-1.5 text-sm text-destructive">{nameError}</p>}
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
          {dashboardService.isDemo && <p className="text-sm text-secondary-foreground">Demo mode: settings are not stored permanently and reset when you reload the page.</p>}
          <p role={message?.error ? "alert" : "status"} className={message?.error ? "text-destructive" : ""}>{message?.text}</p>
        </div>
      </form>
      <Dialog open={blocker.state === "blocked"} onOpenChange={(open) => { if (!open) blocker.reset?.(); }}
        title="Leave without saving?" description="Your changes to the settings have not been saved."
      >
        <div className="mt-6 flex flex-wrap justify-end gap-3">
          <Button variant="outline" onClick={() => blocker.reset?.()}>Stay on this page</Button>
          <Button variant="destructive" onClick={() => blocker.proceed?.()}>Leave without saving</Button>
        </div>
      </Dialog>
    </Page>
  );
}
