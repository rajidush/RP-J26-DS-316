import type { ReactNode } from "react";

export const axisTick = { fill: "#0b1030", fontSize: 13 };
export const gridColor = "#e6eaf5";

export function TooltipBox({ title, children }: { title: ReactNode; children: ReactNode }) {
  return (
    <div className="rounded-lg border bg-popover px-3 py-2 text-sm shadow-lg">
      <p className="font-semibold">{title}</p>
      {children}
    </div>
  );
}

export function LegendItem({ color, children }: { color: string; children: ReactNode }) {
  return (
    <li className="flex items-center gap-2">
      <span aria-hidden className="size-3 shrink-0 rounded-full" style={{ background: color }} />
      {children}
    </li>
  );
}
