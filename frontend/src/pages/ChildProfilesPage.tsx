import { Link2, Link2Off, Pencil, Plus, Trash2, UserPlus } from "lucide-react";
import { useState } from "react";
import { Page } from "@/components/layout/Page";
import { ChildAvatar } from "@/components/shared/ChildAvatar";
import { ProfileForm } from "@/components/shared/ProfileForm";
import { EmptyState } from "@/components/shared/States";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Dialog } from "@/components/ui/dialog";
import { useDashboard } from "@/context/DashboardContext";
import { longDate } from "@/lib/dates";
import { formatMinutes, plural } from "@/lib/labels";
import { dashboardService } from "@/services";
import type { ChildProfile, ChildProfileInput } from "@/types";

type OpenDialog = { kind: "add" } | { kind: "edit" | "remove" | "unlink"; child: ChildProfile };

export function ChildProfilesPage() {
  const { children, refreshChildren } = useDashboard();
  const [dialog, setDialog] = useState<OpenDialog | null>(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<{ text: string; error?: boolean } | null>(null);
  const close = () => setDialog(null);

  async function save(input: ChildProfileInput) {
    const editing = dialog?.kind === "edit" ? dialog.child : null;
    await (editing ? dashboardService.updateChild(editing.id, input) : dashboardService.createChild(input));
    await refreshChildren();
    setMessage({ text: editing ? `${input.name}'s profile was updated.` : `${input.name}'s profile was added. No device is linked yet.` });
    close();
  }

  async function run(action: () => Promise<unknown>, done: string) {
    setBusy(true);
    try {
      await action();
      await refreshChildren();
      setMessage({ text: done });
    } catch {
      setMessage({ text: "That change could not be saved. Please try again.", error: true });
    } finally {
      setBusy(false);
      close();
    }
  }

  return (
    <Page title="Child Profiles" description="Manage your children's profiles and linked devices." filters={false}>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className="font-semibold">{plural(children.length, "profile")}</p>
        <Button onClick={() => setDialog({ kind: "add" })}><Plus aria-hidden />Add child</Button>
      </div>
      <p role={message?.error ? "alert" : "status"} className={message ? "rounded-lg bg-secondary px-4 py-2.5 text-sm" : "sr-only"}>{message?.text}</p>

      {children.length ? (
        <ul className="grid gap-4 md:grid-cols-2 2xl:grid-cols-3">
          {children.map((child) => (
            <li key={child.id}>
              <Card aria-label={`${child.name}'s profile`} className="flex h-full flex-col">
                <div className="flex items-center gap-4">
                  <ChildAvatar style={child.avatar} className="size-20" />
                  <div className="min-w-0 flex-1"><h2 className="truncate text-xl font-bold">{child.name}</h2><p>{child.age} years</p><p className="text-sm text-secondary-foreground">{child.dailyLimitMinutes ? `Daily limit: ${formatMinutes(child.dailyLimitMinutes)}` : "No daily limit set"}</p></div>
                </div>
                <div className="my-5 flex-1 rounded-lg bg-muted p-4">
                  {child.device ? (
                    <><Badge tone="success"><Link2 aria-hidden />Device linked</Badge><p className="mt-2 font-medium">{child.device.deviceName}</p><p className="text-sm text-secondary-foreground">Linked on {longDate(child.device.linkedOn)}</p></>
                  ) : (
                    <><Badge className="bg-white"><Link2Off aria-hidden />No device linked</Badge><p className="mt-2 text-sm leading-relaxed">This profile has no monitoring records until a device is linked.</p></>
                  )}
                </div>
                <div className="flex flex-wrap gap-2">
                  {child.device
                    ? <Button variant="outline" size="sm" disabled={busy} aria-label={`Unlink ${child.name}'s device`} onClick={() => setDialog({ kind: "unlink", child })}><Link2Off aria-hidden />Unlink</Button>
                    : <Button size="sm" disabled={busy} aria-label={`Link a demo device to ${child.name}`} onClick={() => run(() => dashboardService.linkDevice(child.id, "Demo device"), `A demo device was linked to ${child.name}.`)}><Link2 aria-hidden />Link demo device</Button>}
                  <Button variant="outline" size="sm" aria-label={`Edit ${child.name}'s profile`} onClick={() => setDialog({ kind: "edit", child })}><Pencil aria-hidden />Edit</Button>
                  <Button variant="ghost" size="sm" className="ml-auto text-destructive" aria-label={`Remove ${child.name}'s profile`} onClick={() => setDialog({ kind: "remove", child })}><Trash2 aria-hidden />Remove</Button>
                </div>
              </Card>
            </li>
          ))}
        </ul>
      ) : <Card><EmptyState icon={UserPlus} title="No child profiles yet">Add a child profile to get started.</EmptyState></Card>}
      <p className="text-sm text-muted-foreground">{dashboardService.isDemo && "Changes here are for demonstration. They are not saved and reset when you reload the page. Linking does not connect a real device."}</p>

      <Dialog open={dialog?.kind === "add" || dialog?.kind === "edit"} onOpenChange={(open) => !open && close()}
        title={dialog?.kind === "edit" ? `Edit ${dialog.child.name}'s profile` : "Add a child"} description="Only these details are kept in the profile."
      >
        <ProfileForm profile={dialog?.kind === "edit" ? dialog.child : undefined} onSubmit={save} onCancel={close} />
      </Dialog>
      {(dialog?.kind === "remove" || dialog?.kind === "unlink") && (
        <Dialog open onOpenChange={(open) => !open && close()} title={dialog.kind === "remove" ? `Remove ${dialog.child.name}'s profile?` : `Unlink ${dialog.child.name}'s device?`}
          description={dialog.kind === "remove" ? "The profile will no longer appear in the dashboard." : "Records from this device will no longer appear in the dashboard."}
        >
          <div className="mt-6 flex justify-end gap-3">
            <Button variant="outline" onClick={close}>Cancel</Button>
            <Button variant="destructive" disabled={busy} onClick={() => dialog.kind === "remove"
              ? run(() => dashboardService.removeChild(dialog.child.id), `${dialog.child.name}'s profile was removed.`)
              : run(() => dashboardService.unlinkDevice(dialog.child.id), `${dialog.child.name}'s device was unlinked.`)}
            >{dialog.kind === "remove" ? "Remove profile" : "Unlink device"}</Button>
          </div>
        </Dialog>
      )}
    </Page>
  );
}
