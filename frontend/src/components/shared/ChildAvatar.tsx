import { cn } from "@/lib/utils";
import { AVATARS, type AvatarStyle } from "@/types";

const STYLE: Record<AvatarStyle, { back: string; hair: string; shirt: string; behind?: string; front: string }> = {
  short: {
    back: "#cfe4ff", hair: "#33211a", shirt: "#3b8de0",
    front: "M14 27c-2-12 6-19 18-19 13 0 20 7 18 19-2-3-3-6-4-8-7 2-19 2-27-1-2 3-4 5-5 9z",
  },
  bob: {
    back: "#e6dbff", hair: "#33211f", shirt: "#9a7bea",
    behind: "M11 31C10 15 19 7 32 7s22 8 21 24l1 17c-8 4-36 4-44 0z",
    front: "M15 29c0-12 7-18 17-18s17 6 17 18c-3-2-5-5-6-9-7 3-16 3-22 0-1 4-3 7-6 9z",
  },
  curly: {
    back: "#d6f5dc", hair: "#4a2b18", shirt: "#2f9e5b",
    front: "M14 28c-5-3-3-10 1-11 0-6 7-9 11-7 4-4 11-3 13 1 6-1 11 4 9 9 4 2 4 7 2 9-2-3-4-5-5-8-8 2-18 2-26 0-1 3-3 5-5 7z",
  },
  long: {
    back: "#ffe9c9", hair: "#8a4b1f", shirt: "#e07a3b",
    behind: "M12 30C11 14 20 7 32 7s21 7 20 23l3 26H9z",
    front: "M15 29c-1-12 7-18 17-18s18 6 17 18c-7-2-12-6-15-12-4 6-10 10-19 12z",
  },
};

/** A preset illustration, or the first one for an unknown style. Decorative: the child's name is always shown beside it. */
export function ChildAvatar({ style, className }: { style: AvatarStyle; className?: string }) {
  const { back, hair, shirt, behind, front } = Object.hasOwn(STYLE, style) ? STYLE[style] : STYLE[AVATARS[0]];
  return (
    <svg aria-hidden viewBox="0 0 64 64" className={cn("size-16 shrink-0 rounded-full", className)}>
      <rect width="64" height="64" fill={back} />
      {behind && <path d={behind} fill={hair} />}
      <path d="M12 64c1-10 9-14 20-14s19 4 20 14z" fill={shirt} />
      <path d="M27 43h10v8c-2 4-8 4-10 0z" fill="#eeb083" />
      <circle cx="15.500" cy="32" r="3.500" fill="#f4bd92" /><circle cx="48.500" cy="32" r="3.500" fill="#f4bd92" />
      <path d="M16 28c0-10 6-15 16-15s16 5 16 15c0 12-7 19-16 19s-16-7-16-19z" fill="#fccda4" />
      <path d={front} fill={hair} />
      <circle cx="25.500" cy="31" r="2" fill="#2a1a18" /><circle cx="38.500" cy="31" r="2" fill="#2a1a18" />
      <path d="M27 38.500c3 3.200 7 3.200 10 0" fill="none" stroke="#a8482f" strokeWidth="1.800" strokeLinecap="round" />
    </svg>
  );
}
