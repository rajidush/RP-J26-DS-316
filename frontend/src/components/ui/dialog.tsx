import { X } from "lucide-react";
import { Dialog as DialogPrimitive } from "radix-ui";
import type { ReactNode } from "react";
import { cn } from "@/lib/utils";

interface DialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  title: string;
  description: string;
  /** "side" is the navigation drawer used on small screens. */
  placement?: "center" | "side";
  children: ReactNode;
}

export function Dialog({ open, onOpenChange, title, description, placement = "center", children }: DialogProps) {
  const side = placement === "side";
  return (
    <DialogPrimitive.Root open={open} onOpenChange={onOpenChange}>
      <DialogPrimitive.Portal>
        <DialogPrimitive.Overlay className="fixed inset-0 z-40 bg-[#0b1030]/40" />
        <DialogPrimitive.Content
          className={cn(
            "fixed z-50 overflow-y-auto bg-card shadow-xl",
            side
              ? "inset-y-0 left-0 w-[283px] max-w-[85vw]"
              : "top-1/2 left-1/2 max-h-[90dvh] w-[calc(100%-2rem)] max-w-md -translate-x-1/2 -translate-y-1/2 rounded-xl p-6",
          )}
        >
          <DialogPrimitive.Title className={side ? "sr-only" : "pr-8 text-lg font-bold"}>{title}</DialogPrimitive.Title>
          <DialogPrimitive.Description className={side ? "sr-only" : "mt-1 text-sm text-muted-foreground"}>{description}</DialogPrimitive.Description>
          {children}
          <DialogPrimitive.Close aria-label="Close" className="absolute top-4 right-4 rounded-md p-1 hover:bg-accent">
            <X className="size-5" />
          </DialogPrimitive.Close>
        </DialogPrimitive.Content>
      </DialogPrimitive.Portal>
    </DialogPrimitive.Root>
  );
}
