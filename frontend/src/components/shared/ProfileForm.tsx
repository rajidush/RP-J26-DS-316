import { useId, useState, type FormEvent } from "react";
import { ChildAvatar } from "@/components/shared/ChildAvatar";
import { Button } from "@/components/ui/button";
import { Input, Label } from "@/components/ui/input";
import { AVATAR_LABEL } from "@/lib/labels";
import { findByName } from "@/lib/profiles";
import { cn } from "@/lib/utils";
import { AVATARS, type ChildProfile, type ChildProfileInput } from "@/types";

interface ProfileFormProps {
  profile?: ChildProfile;
  /** Every profile, to keep names apart. */
  existing: ChildProfile[];
  /** A save is running. */
  busy: boolean;
  /** Gives the message to show when the profile was not saved. */
  onSubmit: (input: ChildProfileInput) => Promise<string | undefined>;
  onCancel: () => void;
}

export function ProfileForm({ profile, existing, busy, onSubmit, onCancel }: ProfileFormProps) {
  const id = useId();
  const [name, setName] = useState(profile?.name ?? "");
  const [age, setAge] = useState(String(profile?.age ?? ""));
  const [avatar, setAvatar] = useState(AVATARS.find((style) => style === profile?.avatar) ?? AVATARS[0]);
  const [error, setError] = useState("");

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!name.trim()) return setError("Enter a name.");
    const other = findByName(existing.filter((child) => child.id !== profile?.id), name);
    // A name that was already shared before this edit does not block changing the other details.
    if (other && name.trim() !== profile?.name) return setError(`There is already a profile named ${other.name}. Please use a different name, such as a nickname.`);
    setError("");
    // Limits are not shown while screen time is not monitored. A stored limit is passed back unchanged.
    setError(await onSubmit({ name: name.trim(), age: Number(age), avatar, dailyLimitMinutes: profile?.dailyLimitMinutes ?? null }) ?? "");
  }

  return (
    <form className="mt-5 space-y-4" onSubmit={submit}>
      <div className="grid grid-cols-[1fr_6rem] gap-4">
        <div className="space-y-1.5"><Label htmlFor={`${id}-name`}>Name</Label><Input id={`${id}-name`} required maxLength={60} autoComplete="off" value={name} onChange={(event) => setName(event.target.value)} /></div>
        <div className="space-y-1.5"><Label htmlFor={`${id}-age`}>Age</Label><Input id={`${id}-age`} type="number" required min={3} max={17} value={age} onChange={(event) => setAge(event.target.value)} /></div>
      </div>
      <fieldset>
        <legend className="mb-1.5 text-sm font-medium">Avatar</legend>
        <div className="flex gap-3">
          {AVATARS.map((style) => (
            <label key={style} className={cn("cursor-pointer rounded-full p-0.5 ring-2 has-focus-visible:outline-2 has-focus-visible:outline-offset-4", avatar === style ? "ring-primary" : "ring-transparent")}>
              <input type="radio" name={`${id}-avatar`} className="sr-only" checked={avatar === style} onChange={() => setAvatar(style)} />
              <ChildAvatar style={style} className="size-14" /><span className="sr-only">{AVATAR_LABEL[style]}</span>
            </label>
          ))}
        </div>
      </fieldset>
      {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
      <div className="flex justify-end gap-3 pt-2"><Button variant="outline" disabled={busy} onClick={onCancel}>Cancel</Button><Button type="submit" disabled={busy}>{busy ? "Saving…" : "Save profile"}</Button></div>
    </form>
  );
}
