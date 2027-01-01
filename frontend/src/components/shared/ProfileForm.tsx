import { useId, useState, type FormEvent } from "react";
import { ChildAvatar } from "@/components/shared/ChildAvatar";
import { Button } from "@/components/ui/button";
import { Input, Label } from "@/components/ui/input";
import { AVATAR_LABEL } from "@/lib/labels";
import { cn } from "@/lib/utils";
import { AVATARS, type ChildProfile, type ChildProfileInput } from "@/types";

interface ProfileFormProps {
  profile?: ChildProfile;
  onSubmit: (input: ChildProfileInput) => Promise<void>;
  onCancel: () => void;
}

export function ProfileForm({ profile, onSubmit, onCancel }: ProfileFormProps) {
  const id = useId();
  const [name, setName] = useState(profile?.name ?? "");
  const [age, setAge] = useState(String(profile?.age ?? ""));
  const [hours, setHours] = useState(profile?.dailyLimitMinutes ? String(profile.dailyLimitMinutes / 60) : "");
  const [avatar, setAvatar] = useState(profile?.avatar ?? AVATARS[0]);
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!name.trim()) return setError("Enter a name.");
    setError("");
    setSaving(true);
    try {
      await onSubmit({ name: name.trim(), age: Number(age), avatar, dailyLimitMinutes: hours ? Math.round(Number(hours) * 60) : null });
    } catch {
      setError("The profile could not be saved. Please try again.");
      setSaving(false);
    }
  }

  return (
    <form className="mt-5 space-y-4" onSubmit={submit}>
      <div className="space-y-1.5"><Label htmlFor={`${id}-name`}>Name</Label><Input id={`${id}-name`} required maxLength={60} autoComplete="off" value={name} onChange={(event) => setName(event.target.value)} /></div>
      <div className="grid grid-cols-2 gap-4">
        <div className="space-y-1.5"><Label htmlFor={`${id}-age`}>Age</Label><Input id={`${id}-age`} type="number" required min={3} max={17} value={age} onChange={(event) => setAge(event.target.value)} /></div>
        <div className="space-y-1.5"><Label htmlFor={`${id}-limit`}>Daily limit in hours</Label><Input id={`${id}-limit`} type="number" placeholder="Optional" min={0.5} max={16} step={0.5} value={hours} onChange={(event) => setHours(event.target.value)} /></div>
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
      <div className="flex justify-end gap-3 pt-2"><Button variant="outline" onClick={onCancel}>Cancel</Button><Button type="submit" disabled={saving}>{saving ? "Saving…" : "Save profile"}</Button></div>
    </form>
  );
}
