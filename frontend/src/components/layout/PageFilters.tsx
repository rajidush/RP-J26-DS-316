import { CalendarDays, ChevronDown, UsersRound } from "lucide-react";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Input, Label } from "@/components/ui/input";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { ALL_CHILDREN, useDashboard } from "@/context/DashboardContext";
import { formatRange, presetRange } from "@/lib/dates";
import type { DateRange } from "@/types";

const PRESETS = [7, 14, 28];

export function PageFilters() {
  return <div className="flex flex-wrap gap-3 sm:flex-nowrap"><ChildSelector /><DateRangeSelector /></div>;
}

function ChildSelector() {
  const { children, selection, setSelection } = useDashboard();
  return (
    <Select value={selection} onValueChange={setSelection}>
      <SelectTrigger aria-label="Select child" className="h-12 min-w-44 flex-1 border-border text-base font-semibold shadow-card sm:min-w-52">
        <span className="flex min-w-0 items-center gap-3">
          <UsersRound aria-hidden className="size-6 shrink-0 text-secondary-foreground" />
          <span className="truncate"><SelectValue /></span>
        </span>
      </SelectTrigger>
      <SelectContent>
        <SelectItem value={ALL_CHILDREN}>All Children</SelectItem>
        {children.map((child) => <SelectItem key={child.id} value={child.id}>{child.name}</SelectItem>)}
      </SelectContent>
    </Select>
  );
}

function DateRangeSelector() {
  const { range, setRange, window } = useDashboard();
  const [open, setOpen] = useState(false);
  const [draft, setDraft] = useState<DateRange>(range);
  const valid = Boolean(draft.start && draft.end) && draft.start <= draft.end && draft.start >= window.start && draft.end <= window.end;
  const apply = (next: DateRange) => { setRange(next); setOpen(false); };

  return (
    <Popover open={open} onOpenChange={(next) => { setDraft(range); setOpen(next); }}>
      <PopoverTrigger asChild>
        <Button variant="outline" aria-label={`Date range: ${formatRange(range)}`} className="h-12 flex-1 justify-between border-border text-base shadow-card">
          <CalendarDays aria-hidden className="size-6! text-secondary-foreground" />{formatRange(range)}<ChevronDown aria-hidden />
        </Button>
      </PopoverTrigger>
      <PopoverContent align="end" aria-label="Choose a date range">
        <div className="grid grid-cols-3 gap-2">
          {PRESETS.map((days) => (
            <Button key={days} variant="outline" size="sm" className="px-1" onClick={() => apply(presetRange(window.end, days))}>Last {days} days</Button>
          ))}
        </div>
        <form className="mt-4 space-y-3" onSubmit={(event) => { event.preventDefault(); if (valid) apply(draft); }}>
          <div className="space-y-1">
            <Label htmlFor="range-start">From</Label>
            <Input id="range-start" type="date" required min={window.start} max={window.end} value={draft.start} onChange={(event) => setDraft({ ...draft, start: event.target.value })} />
          </div>
          <div className="space-y-1">
            <Label htmlFor="range-end">To</Label>
            <Input id="range-end" type="date" required min={window.start} max={window.end} value={draft.end} onChange={(event) => setDraft({ ...draft, end: event.target.value })} />
          </div>
          {!valid && <p role="alert" className="text-destructive">Choose dates between {formatRange(window)}, with the first date before the last.</p>}
          <Button type="submit" className="w-full" disabled={!valid}>Apply dates</Button>
        </form>
      </PopoverContent>
    </Popover>
  );
}
