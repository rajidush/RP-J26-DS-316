import { NavLink } from "react-router-dom";
import { mainNavigation, settingsNavigation, type NavItem } from "@/components/layout/navigation";
import { useDashboard } from "@/context/DashboardContext";
import { plural } from "@/lib/labels";
import { cn } from "@/lib/utils";

export function Brand() {
  return (
    <div className="flex items-center gap-3.5">
      <img src="/shield.svg" alt="" className="size-10" />
      <div>
        <p className="text-xl leading-tight font-bold tracking-tight">Parent Control</p>
        <p className="text-sm text-secondary-foreground">Child Digital Safety</p>
      </div>
    </div>
  );
}

export function SidebarContent({ onNavigate }: { onNavigate?: () => void }) {
  const { urgentCount, urgentCountFailed, settings } = useDashboard();
  const link = ({ to, label, icon: Icon }: NavItem) => (
    <li key={to}>
      <NavLink to={to} end={to === "/"} onClick={onNavigate}
        className={({ isActive }) => cn("flex h-13 items-center gap-4 rounded-lg px-4 text-[17px] transition-colors",
          isActive ? "bg-primary font-semibold text-primary-foreground" : "hover:bg-accent")}
      >
        <Icon aria-hidden className="size-6.5 shrink-0" />
        <span className="whitespace-nowrap">{label}</span>
        {to === "/notifications" && settings.showUrgentBadge && Boolean(urgentCount) && (
          <span className="-mr-2 ml-auto grid size-7 shrink-0 place-items-center rounded-full bg-[#dc1f2e] text-sm font-medium text-white">
            {urgentCount}<span className="sr-only"> {plural(urgentCount!, "urgent alert").replace(/^\d+ /, "")}</span>
          </span>
        )}
        {to === "/notifications" && settings.showUrgentBadge && urgentCountFailed && (
          <span className="-mr-2 ml-auto grid size-7 shrink-0 place-items-center rounded-full border border-current text-sm font-medium">
            <span aria-hidden>?</span><span className="sr-only"> alert count unavailable</span>
          </span>
        )}
      </NavLink>
    </li>
  );
  return (
    <div className="flex h-full flex-col">
      <div className="flex h-[88px] shrink-0 items-center border-b px-8"><Brand /></div>
      <nav aria-label="Main" className="flex flex-1 flex-col px-5 py-5">
        <ul className="space-y-3">{mainNavigation.map(link)}</ul>
        <ul className="mt-auto pt-6">{link(settingsNavigation)}</ul>
      </nav>
    </div>
  );
}
