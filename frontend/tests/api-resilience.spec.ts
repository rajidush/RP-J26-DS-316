import { expect, test, type Page, type Route } from "@playwright/test";

/** What the dashboard does when the API fails, answers late or sends unusable data. Every response is mocked. */
const range = { start: "2026-12-22", end: "2026-12-28" };
const device = { deviceName: "Test device", linkedOn: "2026-12-01" };
const profile = (id: string, name: string, more: object = {}) => ({ id, name, age: 10, avatar: "curly", dailyLimitMinutes: null, device, ...more });
const robin = profile("robin", "Robin");
const settings = {
  displayName: "Test", showSessionSummaries: true, hideSensitiveReasons: false, showUrgentBadge: true, notifyUrgent: true,
  notifyFlagged: true, weeklySummary: false,
};
const urgent = (childId: string, day = 28, more: object = {}) => ({
  id: `${childId}-${day}`, kind: "urgent", childId, date: `2026-12-${day}`, time: "18:00", riskLevel: "high", urgentReason: "self_harm", ...more,
});
const session = {
  sessionId: "s1", childId: "robin", timestamp: "2026-12-25T12:00", riskLevel: "moderate", emotionalState: "calm",
  selfRegulationShown: true, escalationFlag: true, dialogueTurns: 4,
};
const unusualDay = { childId: "robin", date: "2026-12-28", status: "unusual", explanation: null };
const assessment = {
  childId: "robin", periodStart: "2026-12-15", periodEnd: "2026-12-28", counts: { calm: 8, defensive: 1, distressed: 1, unclear: 0 },
  pattern: "Calm / reflective", patternSupported: true, reason: "supported", trend: "stable", supportingFeature: null,
  supportingValue: null, change: "Change text.", guidance: "Guidance text.", guidanceTier: "general",
};

/** A status code, `"hang"` for no answer, or a function; anything else is the JSON to send. */
const HANG = "hang";
type Handler = (route: Route, url: URL) => unknown;

/** Keys are "GET sessions" or "POST children". The object can be changed during a test. */
async function mock(page: Page, overrides: Record<string, unknown> = {}) {
  const handlers: Record<string, unknown> = {
    "GET data-window": range, "GET children": [robin], "GET settings": settings, "GET sessions": [session], "GET behavior": [unusualDay],
    "GET notifications": [urgent("robin")], "GET emotional-assessments": [assessment], ...overrides,
  };
  const calls: string[] = [];
  const urls: URL[] = [];
  const headers = { "Access-Control-Allow-Origin": "*", "Access-Control-Allow-Methods": "*", "Access-Control-Allow-Headers": "*" };
  await page.route("http://localhost:4176/api/v1/**", async (route) => {
    const method = route.request().method();
    if (method === "OPTIONS") return route.fulfill({ status: 204, headers });
    const url = new URL(route.request().url());
    const key = `${method} ${url.pathname.split("/")[3]}`;
    calls.push(key);
    urls.push(url);
    const handler = handlers[key];
    const answer = typeof handler === "function" ? await (handler as Handler)(route, url) : handler;
    if (answer === HANG) return;
    if (answer === "offline") return route.abort();
    if (typeof answer === "number") return route.fulfill({ status: answer, headers, body: "" });
    return route.fulfill({ json: answer, headers });
  });
  return { handlers, urls, count: (key: string) => calls.filter((call) => call === key).length };
}

const nav = (page: Page) => page.getByRole("navigation", { name: "Main" });
const alertsLink = (page: Page) => nav(page).getByRole("link", { name: /Safety Notifications/ });
const region = (page: Page, name: string) => page.getByRole("region", { name });

async function addChild(page: Page, name: string) {
  await page.getByRole("button", { name: "Add child" }).click();
  await page.getByLabel("Name").fill(name);
  await page.getByLabel("Age").fill("12");
  await page.getByRole("button", { name: "Save profile" }).click();
}

/** Fails a test on any uncaught error, or any console error that is not the browser reporting a mocked failure. */
function watchErrors(page: Page) {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (entry) => { if (entry.type() === "error" && !entry.text().startsWith("Failed to load resource")) errors.push(entry.text()); });
  return errors;
}

/* ---- M1: notification counts ---- */

test("the alert count covers exactly the children whose alerts the page can show", async ({ page }) => {
  const all = [urgent("robin", 28), urgent("robin", 27), urgent("casey", 28), urgent("someone-else", 28)];
  // This API ignores the child filter, so the client has to keep the count and the list the same.
  const api = await mock(page, { "GET children": [robin, profile("casey", "Casey", { device: null })], "GET notifications": all });
  await page.goto("/notifications");
  await expect(region(page, "Urgent Alerts").locator(":scope > ul > li")).toHaveCount(2);
  await expect(alertsLink(page)).toHaveAccessibleName("Safety Notifications 2 urgent alerts");
  for (const url of api.urls.filter((item) => item.pathname.endsWith("/notifications"))) expect(url.searchParams.getAll("child_id")).toEqual(["robin"]);
});

test("without a monitored child no alerts are requested or counted", async ({ page }) => {
  const api = await mock(page, { "GET children": [profile("casey", "Casey", { device: null })] });
  await page.goto("/");
  await expect(page.getByText("Monitoring data is not available")).toBeVisible();
  await expect(alertsLink(page)).toHaveAccessibleName("Safety Notifications");
  expect(api.count("GET notifications")).toBe(0);
});

test("a count that could not be loaded is shown as unknown and recovers", async ({ page }) => {
  const api = await mock(page, { "GET notifications": 500 });
  await page.goto("/notifications");
  await expect(page.getByRole("alert")).toContainText("could not complete this request. This does not mean that there are no alerts.");
  await expect(alertsLink(page)).toHaveAccessibleName(/alert count unavailable/);
  api.handlers["GET notifications"] = [urgent("robin")];
  await page.getByRole("button", { name: "Try again" }).click();
  await expect(region(page, "Urgent Alerts").locator(":scope > ul > li")).toHaveCount(1);
  await expect(alertsLink(page)).toHaveAccessibleName("Safety Notifications 1 urgent alert");
});

/* ---- M2: independent failures ---- */

test("a settings failure keeps the records, hides sensitive details and protects the saved settings", async ({ page }) => {
  const errors = watchErrors(page);
  const api = await mock(page, { "GET settings": 500, "GET notifications": [urgent("robin", 28, { summary: "Private summary." })] });
  await page.goto("/notifications");
  await expect(page.getByText("Your settings could not be loaded")).toBeVisible();
  await expect(page.getByRole("heading", { name: "Urgent safety concern" })).toBeVisible();
  await expect(page.getByRole("main")).not.toContainText(/self-harm|Private summary/i);
  await nav(page).getByRole("link", { name: "Settings" }).click();
  await expect(page.getByRole("alert")).toContainText("Your saved choices have not been changed.");
  await expect(page.getByRole("button", { name: "Save settings" })).toHaveCount(0);
  api.handlers["GET settings"] = settings;
  await page.getByRole("button", { name: "Try again" }).click();
  await expect(page.getByLabel("Your display name")).toHaveValue("Test");
  await alertsLink(page).click();
  await expect(page.getByRole("heading", { name: "Self-harm related content" })).toBeVisible();
  await expect(page.getByText("Your settings could not be loaded")).toHaveCount(0);
  expect(errors).toEqual([]);
});

test("settings that never arrive do not hold back the records", async ({ page }) => {
  await mock(page, { "GET settings": HANG });
  await page.goto("/notifications");
  await expect(region(page, "Urgent Alerts").locator(":scope > ul > li")).toHaveCount(1);
});

test("Overview: a behavior failure leaves alerts and sessions in place", async ({ page }) => {
  const api = await mock(page, { "GET behavior": 500 });
  await page.goto("/");
  const main = page.getByRole("main");
  await expect(main.getByRole("link", { name: /1 Urgent Alert/ })).toBeVisible();
  await expect(main.getByRole("link", { name: /1 Session 1 escalated/ })).toBeVisible();
  await expect(main.getByRole("link", { name: "Behavioral Status Could not be loaded" })).toBeVisible();
  await expect(region(page, "XAI Explanation")).toContainText("could not be loaded");
  await expect(region(page, "XAI Summary")).toContainText("The behavior records could not be loaded.");
  await expect(main).not.toContainText(/No unusual activity/);
  api.handlers["GET behavior"] = [unusualDay];
  await page.getByRole("button", { name: "Try again: XAI Explanation" }).click();
  await expect(region(page, "XAI Explanation")).toContainText("The AI marked this day as unusual");
});

test("Overview: a notification failure is never shown as no alerts", async ({ page }) => {
  await mock(page, { "GET notifications": 500 });
  await page.goto("/");
  const main = page.getByRole("main");
  await expect(main.getByRole("link", { name: "Alerts Unavailable Could not be loaded" })).toBeVisible();
  await expect(region(page, "Recent Safety Notifications")).toContainText("This does not mean that nothing happened.");
  await expect(main).not.toContainText(/no urgent alerts|no notifications/i);
  await expect(main.getByRole("link", { name: /Behavioral Status Unusual activity/ })).toBeVisible();
});

test("Overview: failed sessions or assessments are named, not counted as zero", async ({ page }) => {
  await mock(page, { "GET sessions": 500, "GET emotional-assessments": 500, "GET notifications": [] });
  await page.goto("/");
  const main = page.getByRole("main");
  await expect(main.getByRole("link", { name: "Sessions Unavailable Could not be loaded" })).toBeVisible();
  await expect(main.getByRole("link", { name: "Alerts Unavailable Could not be loaded" })).toBeVisible();
  await expect(region(page, "XAI Summary")).toContainText("The emotional assessments could not be loaded.");
  await expect(main).not.toContainText(/No urgent alerts|0 Sessions|No sessions/i);
});

test("Safety Notifications: alerts stay when sessions and behavior fail", async ({ page }) => {
  await mock(page, { "GET sessions": 500, "GET behavior": 500 });
  await page.goto("/notifications");
  await expect(region(page, "Urgent Alerts").locator(":scope > ul > li")).toHaveCount(1);
  for (const name of ["Flagged Sessions", "Behavior Observations"]) await expect(region(page, name)).toContainText("This information could not be loaded");
  await expect(page.getByRole("main")).not.toContainText(/No other sessions|No unusual activity|in this list.*0/);
});

test("Emotional Wellbeing: sessions and assessments fail separately", async ({ page }) => {
  const api = await mock(page, { "GET emotional-assessments": 500 });
  await page.goto("/emotional-wellbeing");
  await expect(page.getByRole("row", { name: "Calm 100% (1)" })).toBeVisible();
  await expect(region(page, "AI Explanation: Robin")).toContainText("This information could not be loaded");
  api.handlers["GET emotional-assessments"] = [assessment];
  api.handlers["GET sessions"] = 500;
  await page.getByRole("button", { name: "Try again: AI Explanation: Robin" }).click();
  await expect(region(page, "AI Explanation: Robin")).toContainText("Closest match: Calm / reflective");
  await expect(region(page, "Recorded Responses")).toContainText("This information could not be loaded");
});

test("records are requested once, however late the settings and the alert count arrive", async ({ page }) => {
  const later = (answer: unknown) => async () => { await new Promise((resolve) => setTimeout(resolve, 300)); return answer; };
  const api = await mock(page, { "GET settings": later(settings), "GET notifications": later([urgent("robin")]) });
  await page.goto("/behavioral-anomaly");
  await expect(alertsLink(page)).toHaveAccessibleName("Safety Notifications 1 urgent alert");
  await expect(region(page, "Daily Results: Robin")).toBeVisible();
  expect(api.count("GET behavior")).toBe(1);
});

/* ---- M3: profile changes ---- */

const sam = profile("sam", "Sam", { age: 12, avatar: "short", device: null });

test("a profile that was added stays added when the list cannot be refreshed", async ({ page }) => {
  const api = await mock(page, { "POST children": sam });
  await page.goto("/profiles");
  await expect(region(page, "Robin's profile")).toBeVisible();
  api.handlers["GET children"] = 500;
  await addChild(page, "Sam");
  await expect(page.getByText("Sam's profile was added.")).toBeVisible();
  await expect(page.getByRole("dialog")).toHaveCount(0);
  await expect(region(page, "Sam's profile")).toBeVisible();
  await expect(page.getByText("could not be refreshed")).toBeVisible();
  expect(api.count("POST children")).toBe(1);
  api.handlers["GET children"] = [robin, sam];
  await page.getByRole("button", { name: "Refresh list" }).click();
  await expect(page.getByText("could not be refreshed")).toHaveCount(0);
  await expect(page.getByText("2 profiles")).toBeVisible();
});

test("a profile that was removed stays removed when the list cannot be refreshed", async ({ page }) => {
  const api = await mock(page, { "GET children": [robin, sam], "DELETE children": 204 });
  await page.goto("/profiles");
  await page.getByRole("button", { name: "Remove Sam's profile" }).click();
  api.handlers["GET children"] = 500;
  await page.getByRole("button", { name: "Remove profile" }).click();
  await expect(page.getByText("Sam's profile was removed.")).toBeVisible();
  await expect(region(page, "Sam's profile")).toHaveCount(0);
  await expect(page.getByText("could not be saved")).toHaveCount(0);
});

test("a refused change is reported and changes nothing", async ({ page }) => {
  const api = await mock(page, { "GET children": [robin, sam], "POST children": 422, "DELETE children": 409 });
  await page.goto("/profiles");
  await addChild(page, "Alexis");
  await expect(page.getByRole("dialog").getByRole("alert")).toHaveText("The profile could not be saved. Please try again.");
  await page.getByRole("button", { name: "Cancel" }).click();
  await page.getByRole("button", { name: "Remove Sam's profile" }).click();
  await page.getByRole("button", { name: "Remove profile" }).click();
  await expect(page.getByRole("alert")).toHaveText("That change could not be saved. Please try again.");
  await expect(region(page, "Sam's profile")).toBeVisible();
  expect(api.count("DELETE children")).toBe(1);
});

test("quick repeated clicks send one request, and the dialog waits for the answer", async ({ page }) => {
  let answer = () => {};
  const waiting = () => new Promise<void>((resolve) => { answer = resolve; });
  const api = await mock(page, {
    "POST children": async () => { await waiting(); return sam; },
    "DELETE children": async () => { await waiting(); return 204; },
  });
  await page.goto("/profiles");
  await page.getByRole("button", { name: "Add child" }).click();
  await page.getByLabel("Name").fill("Sam");
  await page.getByLabel("Age").fill("12");
  const form = page.getByRole("dialog").locator("form");
  await form.evaluate((element: HTMLFormElement) => { for (let index = 0; index < 3; index += 1) element.requestSubmit(); });
  await expect(page.getByRole("button", { name: "Saving…" })).toBeDisabled();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog")).toBeVisible();
  api.handlers["GET children"] = [robin, sam];
  answer();
  await expect(region(page, "Sam's profile")).toBeVisible();
  expect(api.count("POST children")).toBe(1);
  await page.getByRole("button", { name: "Remove Sam's profile" }).click();
  await page.getByRole("button", { name: "Remove profile" }).evaluate((element: HTMLButtonElement) => { element.click(); element.click(); });
  api.handlers["GET children"] = [robin];
  await expect.poll(() => api.count("DELETE children")).toBe(1);
  answer();
  await expect(region(page, "Sam's profile")).toHaveCount(0);
  expect(api.count("DELETE children")).toBe(1);
});

test("a profile saved without an answer is found in the list instead of being added twice", async ({ page }) => {
  const api = await mock(page, { "POST children": "offline" });
  await page.goto("/profiles");
  await expect(region(page, "Robin's profile")).toBeVisible();
  api.handlers["GET children"] = "offline";
  await addChild(page, "Sam");
  await expect(page.getByRole("dialog").getByRole("alert")).toContainText("could not confirm whether the profile was saved");
  // Still offline: nothing may be sent again until the list has been checked.
  await page.getByRole("button", { name: "Save profile" }).click();
  await expect.poll(() => api.count("GET children")).toBeGreaterThanOrEqual(3);
  await expect(page.getByRole("button", { name: "Save profile" })).toBeEnabled();
  api.handlers["GET children"] = [robin, sam];
  await page.getByRole("button", { name: "Save profile" }).click();
  await expect(page.getByText("Sam's profile was added.")).toBeVisible();
  await expect(region(page, "Sam's profile")).toHaveCount(1);
  expect(api.count("POST children")).toBe(1);
});

/* ---- M4: crashes and malformed data ---- */

for (const avatar of ["added-later", "constructor", null, 7]) {
  test(`an unexpected avatar shows a default picture: ${avatar}`, async ({ page }) => {
    const errors = watchErrors(page);
    await mock(page, { "GET children": [{ ...robin, avatar }] });
    await page.goto("/");
    await expect(page.getByRole("button", { name: /Robin 10 years/ }).locator("svg").first()).toBeVisible();
    await nav(page).getByRole("link", { name: "Child Profiles" }).click();
    await page.getByRole("button", { name: "Edit Robin's profile" }).click();
    await expect(page.getByRole("radio", { name: "Short hair" })).toBeChecked();
    expect(errors).toEqual([]);
  });
}

test("incomplete profiles are worded neutrally", async ({ page }) => {
  await mock(page, { "GET children": [{ id: "robin" }] });
  await page.goto("/profiles");
  await expect(region(page, "Unnamed child's profile")).toContainText("Age not recorded");
});

const MALFORMED: { name: string; key: string; value: unknown; path: string }[] = [
  { name: "notifications that are not a list", key: "GET notifications", value: { items: [] }, path: "/notifications" },
  { name: "a notification without a usable date", key: "GET notifications", value: [urgent("robin", 28, { date: "soon" })], path: "/notifications" },
  { name: "a notification of an unknown kind", key: "GET notifications", value: [urgent("robin", 28, { kind: "added_later" })], path: "/notifications" },
  { name: "a behavior day with an unknown status", key: "GET behavior", value: [{ ...unusualDay, status: "added_later" }], path: "/behavioral-anomaly" },
  { name: "a null record", key: "GET behavior", value: [null], path: "/behavioral-anomaly" },
  { name: "dates that are not dates", key: "GET data-window", value: { start: "x", end: null }, path: "/" },
  { name: "children that are not a list", key: "GET children", value: "none", path: "/" },
];
for (const { name, key, value, path } of MALFORMED) {
  test(`malformed data is reported as unavailable: ${name}`, async ({ page }) => {
    const errors = watchErrors(page);
    await mock(page, { [key]: value });
    await page.goto(path);
    await expect(page.getByRole("alert")).toContainText("sent information that could not be read");
    expect(errors).toEqual([]);
  });
}

test("malformed sessions and assessments only affect their own sections", async ({ page }) => {
  await mock(page, { "GET sessions": [{ ...session, emotionalState: "added_later" }], "GET emotional-assessments": [{ ...assessment, counts: null }] });
  await page.goto("/");
  await expect(page.getByRole("main").getByRole("link", { name: /Sessions Unavailable/ })).toBeVisible();
  await expect(page.getByRole("main").getByRole("link", { name: /1 Urgent Alert/ })).toBeVisible();
});

test("malformed settings are treated as not loaded", async ({ page }) => {
  await mock(page, { "GET settings": {} });
  await page.goto("/notifications");
  await expect(page.getByText("Your settings could not be loaded")).toBeVisible();
});

test("an urgent alert with unknown details keeps its place and gets general wording", async ({ page }) => {
  await mock(page, { "GET notifications": [urgent("robin", 28, { urgentReason: null, riskLevel: "added_later", summary: { text: "x" } })] });
  await page.goto("/notifications");
  const alert = region(page, "Urgent Alerts").locator(":scope > ul > li");
  await expect(alert).toContainText("Urgent safety concern");
  await expect(alert).toContainText("Unknown risk");
});

test("a page that crashes shows an error, keeps the navigation and can recover", async ({ page }) => {
  // Two alerts make the Overview sort them while rendering, which this breaks on demand.
  await page.addInitScript(() => {
    const original = String.prototype.localeCompare;
    String.prototype.localeCompare = function (this: string, ...rest: [string]) {
      if ((window as unknown as { broken?: boolean }).broken) throw new Error("Broken on purpose");
      return original.apply(this, rest);
    } as typeof original;
  });
  const setBroken = (value: boolean) => page.evaluate((next) => { (window as unknown as { broken: boolean }).broken = next; }, value);
  await mock(page, { "GET notifications": [urgent("robin", 28), urgent("robin", 27)] });
  await page.goto("/profiles");
  await setBroken(true);
  await nav(page).getByRole("link", { name: "Overview" }).click();
  await expect(page.getByRole("alert")).toContainText("This page could not be displayed.");
  await nav(page).getByRole("link", { name: "Child Profiles" }).click();
  await expect(region(page, "Robin's profile")).toBeVisible();
  await nav(page).getByRole("link", { name: "Overview" }).click();
  await expect(page.getByRole("alert")).toBeVisible();
  await setBroken(false);
  await page.getByRole("button", { name: "Try again" }).click();
  await expect(page.getByRole("main").getByRole("link", { name: /2 Urgent Alerts/ })).toBeVisible();
});

test("a crash in the navigation itself still shows an error instead of a blank page", async ({ page }) => {
  await page.addInitScript(() => {
    const original = String.prototype.replace;
    String.prototype.replace = function (this: string, ...rest: [RegExp, string]) {
      // The pattern that the alert count in the menu uses.
      if (rest[0] instanceof RegExp && rest[0].source === "^\\d+ ") throw new Error("Broken on purpose");
      return original.apply(this, rest as never);
    } as typeof original;
  });
  await mock(page);
  await page.goto("/");
  await expect(page.getByRole("alert")).toContainText("The dashboard could not be displayed.");
});

/* ---- M6: timeouts ---- */

test("a request without an answer ends after 15 seconds and can be tried again", async ({ page }) => {
  await page.clock.install();
  const api = await mock(page, { "GET children": HANG });
  await page.goto("/");
  await expect.poll(() => api.count("GET children")).toBe(1);
  await page.clock.fastForward(14_000);
  await expect(page.getByRole("alert")).toHaveCount(0);
  await page.clock.fastForward(1_500);
  await expect(page.getByRole("alert")).toContainText("took too long to respond");
  api.handlers["GET children"] = [robin];
  await page.getByRole("button", { name: "Try again" }).click();
  await expect(page.getByRole("main").getByRole("link", { name: /1 Urgent Alert/ })).toBeVisible();
});

test("one slow request does not fail the rest of the page", async ({ page }) => {
  await page.clock.install();
  const api = await mock(page, { "GET behavior": HANG });
  await page.goto("/");
  await expect.poll(() => api.count("GET behavior")).toBe(1);
  await page.clock.fastForward(15_500);
  await expect(region(page, "XAI Explanation")).toContainText("could not be loaded");
  await expect(page.getByRole("main").getByRole("link", { name: /1 Urgent Alert/ })).toBeVisible();
});

test("an add that times out is checked against the list", async ({ page }) => {
  await page.clock.install();
  const api = await mock(page, { "POST children": HANG });
  await page.goto("/profiles");
  await addChild(page, "Sam");
  await expect.poll(() => api.count("POST children")).toBe(1);
  api.handlers["GET children"] = [robin, sam];
  await page.clock.fastForward(15_500);
  await expect(page.getByText("Sam's profile was added.")).toBeVisible();
  await expect(region(page, "Sam's profile")).toHaveCount(1);
});

test("an answer that is not JSON is reported", async ({ page }) => {
  await mock(page, { "GET children": (route: Route) => route.fulfill({ body: "<html>", headers: { "Access-Control-Allow-Origin": "*" } }).then(() => HANG) });
  await page.goto("/");
  await expect(page.getByRole("alert")).toContainText("sent information that could not be read");
});

/* ---- Settings ---- */

test("a settings save that fails keeps the changes and still warns before leaving", async ({ page }) => {
  await mock(page, { "PUT settings": 500 });
  await page.goto("/settings");
  await page.getByLabel("Your display name").fill("New name");
  await page.getByRole("button", { name: "Save settings" }).click();
  await expect(page.getByRole("alert")).toHaveText("Your settings could not be saved. Please try again.");
  await expect(page.getByLabel("Your display name")).toHaveValue("New name");
  await nav(page).getByRole("link", { name: "Overview" }).click();
  await expect(page.getByRole("dialog", { name: "Leave without saving?" })).toBeVisible();
});

/* ---- Layout of the new states ---- */

test("failure states fit desktop, tablet and mobile widths", async ({ page }) => {
  await mock(page, { "GET settings": 500, "GET behavior": 500, "GET sessions": 500, "GET emotional-assessments": 500 });
  for (const width of [320, 412, 820, 1536]) {
    await page.setViewportSize({ width, height: 900 });
    for (const path of ["/", "/notifications", "/settings"]) {
      await page.goto(path);
      await expect(page.getByText("could not be loaded").first()).toBeVisible();
      expect(await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth), `${path} at ${width}px`).toBeLessThanOrEqual(0);
    }
  }
});
