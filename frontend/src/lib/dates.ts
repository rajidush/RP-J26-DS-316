import type { DateRange, IsoDate } from "@/types";

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

/** Calendar arithmetic is done in UTC so that time zones never shift a date. */
export function addDays(date: IsoDate, days: number): IsoDate {
  const value = new Date(`${date}T00:00:00Z`);
  value.setUTCDate(value.getUTCDate() + days);
  return value.toISOString().slice(0, 10);
}

export function eachDay({ start, end }: DateRange): IsoDate[] {
  const days: IsoDate[] = [];
  for (let day = start; day <= end; day = addDays(day, 1)) days.push(day);
  return days;
}

/** "28 Dec" */
export function shortDate(date: IsoDate): string {
  const [, month, day] = date.split("-").map(Number);
  return `${day} ${MONTHS[month - 1]}`;
}

/** "28 Dec 2026" */
export function longDate(date: IsoDate): string {
  return `${shortDate(date)} ${date.slice(0, 4)}`;
}

/** "22 – 28 Dec 2026", shortening whatever both ends share. */
export function formatRange({ start, end }: DateRange): string {
  if (start === end) return longDate(end);
  if (start.slice(0, 7) === end.slice(0, 7)) return `${Number(start.slice(8))} – ${longDate(end)}`;
  return `${start.slice(0, 4) === end.slice(0, 4) ? shortDate(start) : longDate(start)} – ${longDate(end)}`;
}

/** The last `days` days up to and including `end`. */
export const presetRange = (end: IsoDate, days: number): DateRange => ({ start: addDays(end, 1 - days), end });
