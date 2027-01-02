import { Check } from "lucide-react";

export function GuidanceList({ items }: { items: readonly string[] }) {
  return (
    <ul className="space-y-2">
      {items.map((item) => (
        <li key={item} className="flex items-start gap-3">
          <span aria-hidden className="mt-0.5 grid size-5.5 shrink-0 place-items-center rounded-full bg-[#14a02e] text-white"><Check className="size-3.5" strokeWidth={3.5} /></span>
          {item}
        </li>
      ))}
    </ul>
  );
}
