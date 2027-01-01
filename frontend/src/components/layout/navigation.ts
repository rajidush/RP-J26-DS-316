import { Bell, ChartLine, Heart, House, Monitor, Settings, UsersRound, type LucideIcon } from "lucide-react";

export interface NavItem { to: string; label: string; icon: LucideIcon }

export const mainNavigation: NavItem[] = [
  { to: "/", label: "Overview", icon: House },
  { to: "/emotional-wellbeing", label: "Emotional Wellbeing", icon: Heart },
  { to: "/behavioral-anomaly", label: "Behavioral Anomaly", icon: ChartLine },
  { to: "/notifications", label: "Safety Notifications", icon: Bell },
  { to: "/activity", label: "Activity & Screen Time", icon: Monitor },
  { to: "/profiles", label: "Child Profiles", icon: UsersRound },
];
export const settingsNavigation: NavItem = { to: "/settings", label: "Settings", icon: Settings };
