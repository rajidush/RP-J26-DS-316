import { Info } from "lucide-react";
import type { ReactNode } from "react";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";

/** A popover, not a hover tooltip, so that it also works by touch and keyboard. */
export function InfoHint({ label, children }: { label: string; children: ReactNode }) {
  return (
    <Popover>
      <PopoverTrigger aria-label={label} className="rounded-full p-1 text-secondary-foreground hover:bg-accent">
        <Info className="size-5" />
      </PopoverTrigger>
      <PopoverContent className="leading-relaxed">{children}</PopoverContent>
    </Popover>
  );
}
