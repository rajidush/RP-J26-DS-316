import { BrowserRouter, Route, Routes } from "react-router-dom";
import { AppLayout } from "@/components/layout/AppLayout";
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

export function App() {
  return (
    <DashboardProvider fallback={({ error, reload }) => (
      <main className="mx-auto max-w-5xl p-6">{error ? <ErrorState message={error.message} onRetry={reload} /> : <LoadingState />}</main>
    )}>
      <BrowserRouter>
        <Routes>
          <Route element={<AppLayout />}>
            <Route index element={<OverviewPage />} />
            <Route path="emotional-wellbeing" element={<EmotionalWellbeingPage />} />
            <Route path="behavioral-anomaly" element={<BehavioralAnomalyPage />} />
            <Route path="notifications" element={<SafetyNotificationsPage />} />
            <Route path="activity" element={<ActivityPage />} />
            <Route path="profiles" element={<ChildProfilesPage />} />
            <Route path="settings" element={<SettingsPage />} />
            <Route path="*" element={<NotFoundPage />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </DashboardProvider>
  );
}
