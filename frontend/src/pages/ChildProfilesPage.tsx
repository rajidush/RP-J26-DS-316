import { Pencil, Plus, Trash2, UserPlus } from "lucide-react";
import { useRef, useState } from "react";
import { Page } from "@/components/layout/Page";
import { ChildAvatar } from "@/components/shared/ChildAvatar";
import { Notice } from "@/components/shared/Notices";
import { ProfileForm } from "@/components/shared/ProfileForm";
import { EmptyState } from "@/components/shared/States";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Dialog } from "@/components/ui/dialog";
import { useDashboard } from "@/context/DashboardContext";
import { ageLabel, plural } from "@/lib/labels";
import { findByName } from "@/lib/profiles";
import { dashboardService } from "@/services";
import { ServiceError } from "@/services/dashboardService";
import type { ChildProfile, ChildProfileInput } from "@/types";

type OpenDialog = { kind: "add" } | { kind: "edit" | "remove"; child: ChildProfile };

const NOT_SAVED = "The profile could not be saved. Please try again.";
const UNCONFIRMED = "We could not confirm whether the profile was saved. Please wait a moment and try again. The list will be checked first.";

/** The service answered and refused. Any other failure can hide a change that was made. */
const wasRefused = (error: unknown) => error instanceof ServiceError && error.status !== undefined && error.status < 500;

export function ChildProfilesPage() {
  const { children, refreshChildren, applyToChildren } = useDashboard();
  const [dialog, setDialog] = useState<OpenDialog | null>(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<{ text: string; error?: boolean } | null>(null);
  /** The last refresh failed, so the list may be out of date. */
  const [outdated, setOutdated] = useState(false);
  const running = useRef(false);
  /** An earlier "add" may have been saved although no answer arrived. */
  const addUnconfirmed = useRef(false);
  // While a change is running, closing the dialog would allow the same change to be sent again.
  const close = () => { if (!running.current) setDialog(null); };

  /** Runs one change at a time. The ref also stops a second click that arrives before the button is disabled. */
  async function exclusively<T>(change: () => Promise<T>): Promise<T | undefined> {
    if (running.current) return undefined;
    running.current = true;
    setBusy(true);
    try {
      return await change();
    } finally {
      running.current = false;
      setBusy(false);
    }
  }

  /** The stored list, or null when it could not be loaded. Never throws: a failed refresh is not a failed change. */
  async function refresh() {
    try {
      const fresh = await refreshChildren();
      setOutdated(false);
      return fresh;
    } catch {
      setOutdated(true);
      return null;
    }
  }

  function finish(text: string): undefined {
    setMessage({ text });
    setDialog(null);
  }

  const save = (input: ChildProfileInput) => exclusively(async () => {
    const editing = dialog?.kind === "edit" ? dialog.child : null;
    const done = editing ? `${input.name}'s profile was updated.` : `${input.name}'s profile was added.`;
    const isSaved = (list: ChildProfile[]) => editing
      ? list.some((child) => child.id === editing.id && child.name === input.name && child.age === input.age && child.avatar === input.avatar)
      : Boolean(findByName(list, input.name));

    if (!editing && addUnconfirmed.current) {
      const fresh = await refresh();
      if (!fresh) return UNCONFIRMED;
      addUnconfirmed.current = false;
      if (isSaved(fresh)) return finish(done);
    }
    try {
      const saved = await (editing ? dashboardService.updateChild(editing.id, input) : dashboardService.createChild(input));
      applyToChildren((list) => editing ? list.map((child) => (child.id === editing.id ? saved : child)) : [...list, saved]);
    } catch (error) {
      if (wasRefused(error)) return NOT_SAVED;
      const fresh = await refresh();
      if (fresh) return isSaved(fresh) ? finish(done) : NOT_SAVED;
      if (!editing) addUnconfirmed.current = true;
      return UNCONFIRMED;
    }
    finish(done);
    void refresh();
  });

  const remove = (child: ChildProfile) => exclusively(async () => {
    const done = `${child.name}'s profile was removed.`;
    try {
      await dashboardService.removeChild(child.id);
      applyToChildren((list) => list.filter((item) => item.id !== child.id));
    } catch {
      const fresh = await refresh();
      if (fresh && !fresh.some((item) => item.id === child.id)) return finish(done);
      setMessage({
        text: fresh ? "That change could not be saved. Please try again." : `We could not confirm whether ${child.name}'s profile was removed.`,
        error: true,
      });
      return setDialog(null);
    }
    finish(done);
    void refresh();
  });

  return (
    <Page title="Child Profiles" description="Manage your children's profiles." filters={false}>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className="font-semibold">{plural(children.length, "profile")}</p>
        <Button onClick={() => setDialog({ kind: "add" })}><Plus aria-hidden />Add child</Button>
      </div>
      <p role={message?.error ? "alert" : "status"} className={message ? "rounded-lg bg-secondary px-4 py-2.5 text-sm" : "sr-only"}>{message?.text}</p>
      {outdated && (
        <Notice tone="warning">
          The list of profiles could not be refreshed, so it may be out of date.{" "}
          <Button variant="link" size="link" className="underline" onClick={() => void refresh()}>Refresh list</Button>
        </Notice>
      )}

      {children.length ? (
        <ul className="grid gap-4 md:grid-cols-2 2xl:grid-cols-3">
          {children.map((child) => (
            <li key={child.id}>
              <Card aria-label={`${child.name}'s profile`} className="flex h-full flex-col">
                <div className="flex items-center gap-4">
                  <ChildAvatar style={child.avatar} className="size-20" />
                  <div className="min-w-0 flex-1"><h2 className="truncate text-xl font-bold">{child.name}</h2><p>{ageLabel(child.age)}</p></div>
                </div>
                <div className="mt-5 flex flex-wrap items-center justify-between gap-2 border-t pt-4">
                  <Button variant="outline" size="sm" aria-label={`Edit ${child.name}'s profile`} onClick={() => setDialog({ kind: "edit", child })}><Pencil aria-hidden />Edit</Button>
                  <Button variant="ghost" size="sm" className="text-destructive" aria-label={`Remove ${child.name}'s profile`} onClick={() => setDialog({ kind: "remove", child })}><Trash2 aria-hidden />Remove</Button>
                </div>
              </Card>
            </li>
          ))}
        </ul>
      ) : <Card><EmptyState icon={UserPlus} title="No child profiles yet">Add a child profile to get started.</EmptyState></Card>}
      <p className="text-sm text-muted-foreground">{dashboardService.isDemo && "Changes here are for demonstration. They are not saved and reset when you reload the page."}</p>

      <Dialog open={dialog?.kind === "add" || dialog?.kind === "edit"} onOpenChange={(open) => !open && close()}
        title={dialog?.kind === "edit" ? `Edit ${dialog.child.name}'s profile` : "Add a child"} description="Only these details are kept in the profile."
      >
        <ProfileForm profile={dialog?.kind === "edit" ? dialog.child : undefined} existing={children} busy={busy} onSubmit={save} onCancel={close} />
      </Dialog>
      {dialog?.kind === "remove" && (
        <Dialog open onOpenChange={(open) => !open && close()} title={`Remove ${dialog.child.name}'s profile?`} description="The profile will no longer appear in the dashboard.">
          <div className="mt-6 flex justify-end gap-3">
            <Button variant="outline" disabled={busy} onClick={close}>Cancel</Button>
            <Button variant="destructive" disabled={busy} onClick={() => remove(dialog.child)}>Remove profile</Button>
          </div>
        </Dialog>
      )}
    </Page>
  );
}
