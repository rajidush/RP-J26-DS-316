import { createBrowserRouter, createRoutesFromElements, Route, RouterProvider } from "react-router-dom";
import { AppLayout } from "@/components/layout/AppLayout";
import { AppCrash } from "@/components/shared/ErrorBoundary";
import { ErrorState, LoadingState } from "@/components/shared/States";
import { DashboardProvider } from "@/context/DashboardContext";
import { ActivityPage } from "@/pages/ActivityPage";
import { BehavioralAnomalyPage } from "@/pages/BehavioralAnomalyPage";
import { ChildProfilesPage } from "@/pages/ChildProfilesPage";
import { EmotionalWellbeingPage } from "@/pages/EmotionalWellbeingPage";
import { NotFoundPage } from "@/pages/NotFoundPage";
import { OverviewPage } from "@/pages/OverviewPage";
import { SafetyNotificationsPage } from "@/pages/SafetyNotificationsPage";
import { SettingsPage } from "@/pages/SettingsPage";

/** A data router, because only that kind can ask before leaving a page with unsaved changes. */
const router = createBrowserRouter(createRoutesFromElements(
  <Route element={<AppLayout />} errorElement={<AppCrash />}>
    <Route index element={<OverviewPage />} />
    <Route path="emotional-wellbeing" element={<EmotionalWellbeingPage />} />
    <Route path="behavioral-anomaly" element={<BehavioralAnomalyPage />} />
    <Route path="notifications" element={<SafetyNotificationsPage />} />
    <Route path="activity" element={<ActivityPage />} />
    <Route path="profiles" element={<ChildProfilesPage />} />
    <Route path="settings" element={<SettingsPage />} />
    <Route path="*" element={<NotFoundPage />} />
  </Route>,
));

export function App() {
  return (
    <DashboardProvider fallback={({ error, reload }) => (
      <main className="mx-auto max-w-5xl p-6">{error ? <ErrorState message={error.message} onRetry={reload} /> : <LoadingState />}</main>
    )}>
      <RouterProvider router={router} />
    </DashboardProvider>
  );
}
