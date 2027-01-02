import type { DashboardService } from "@/services/dashboardService";
import { createDemoService, type DemoScenario } from "@/services/demoService";
import { createFastApiService } from "@/services/fastApiService";

const SCENARIOS: DemoScenario[] = ["normal", "empty", "error", "slow"];

function createService(): DashboardService {
  const provider = import.meta.env.VITE_DATA_PROVIDER ?? "demo";
  if (provider === "fastapi") {
    return createFastApiService(import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000/api/v1");
  }
  // A misspelled provider must not silently show demo values.
  if (provider !== "demo") throw new Error(`Unknown VITE_DATA_PROVIDER: ${provider}`);
  const requested = new URLSearchParams(window.location.search).get("scenario");
  return createDemoService(SCENARIOS.find((name) => name === requested) ?? "normal");
}

export const dashboardService = createService();
