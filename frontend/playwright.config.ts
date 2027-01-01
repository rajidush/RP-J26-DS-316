import { defineConfig, devices } from "@playwright/test";

const DEMO = "http://localhost:4174";
const API = "http://localhost:4175";

function serve(name: string, port: number) {
  const options = `--mode test-${name} --outDir .test-build/${name} --logLevel error`;
  return `npx vite build ${options} && npx vite preview ${options} --port ${port} --strictPort`;
}

export default defineConfig({
  testDir: "tests",
  fullyParallel: true,
  // Leaves a CPU core free for the two servers on small machines.
  workers: "75%",
  reporter: [["list"]],
  use: { baseURL: DEMO, screenshot: "only-on-failure" },
  projects: [
    { name: "desktop", testIgnore: /api/, use: { ...devices["Desktop Chrome"], viewport: { width: 1536, height: 1024 } } },
    { name: "tablet", testMatch: /responsive/, use: { ...devices["Desktop Chrome"], viewport: { width: 820, height: 1180 } } },
    { name: "mobile", testMatch: /responsive/, use: { ...devices["Pixel 7"] } },
    { name: "fastapi", testMatch: /api/, use: { ...devices["Desktop Chrome"], baseURL: API } },
  ],
  // Separate modes and folders, so that tests can run beside `npm run dev` and never touch `dist`.
  webServer: [
    { command: serve("demo", 4174), url: DEMO, env: { VITE_DATA_PROVIDER: "demo" } },
    {
      command: serve("fastapi", 4175), url: API,
      // Nothing listens on this port. Tests either check the app without a backend or mock the responses.
      env: { VITE_DATA_PROVIDER: "fastapi", VITE_API_BASE_URL: "http://localhost:4176/api/v1" },
    },
  ],
});
