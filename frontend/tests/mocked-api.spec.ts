import { expect, test, type Page } from "@playwright/test";

/** States that the demo data does not contain. These records exist only inside this test file. */
const range = { start: "2026-12-22", end: "2026-12-28" };
const child = { id: "test-child", name: "Test child", age: 10, avatar: "curly", dailyLimitMinutes: null, device: { deviceName: "Test device", linkedOn: "2026-12-01" } };
const unusual = (explanation: object | null) => ({ childId: child.id, date: "2026-12-28", status: "unusual", explanation });
const urgent = (urgentReason: string) => ({
  id: urgentReason, kind: "urgent", childId: child.id, date: "2026-12-28", time: "18:00", riskLevel: "high", urgentReason,
});

async function mockApi(page: Page, overrides: Record<string, unknown>) {
  const responses: Record<string, unknown> = {
    "data-window": range, children: [child], sessions: [], behavior: [], activity: [], notifications: [], "emotional-assessments": [],
    settings: {
      displayName: "Test", showSessionSummaries: true, hideSensitiveReasons: false, showUrgentBadge: true, notifyUrgent: true,
      notifyFlagged: true, weeklySummary: false,
    },
    ...overrides,
  };
  await page.route("http://localhost:4176/api/v1/**", (route) => {
    const name = new URL(route.request().url()).pathname.split("/").pop()!;
    return route.fulfill({ json: responses[name], headers: { "Access-Control-Allow-Origin": "*" } });
  });
}

test("editing a profile keeps its stored limit and does not touch its device", async ({ page }) => {
  const stored = { ...child, dailyLimitMinutes: 90 };
  await mockApi(page, { children: [stored], [child.id]: stored });
  const writes: { path: string; body: unknown }[] = [];
  page.on("request", (request) => {
    if (!["GET", "OPTIONS"].includes(request.method())) writes.push({ path: new URL(request.url()).pathname, body: request.postDataJSON() });
  });
  await page.goto("/profiles");
  await expect(page.getByRole("region", { name: "Test child's profile" })).not.toContainText(/device|limit/i);
  await page.getByRole("button", { name: "Edit Test child's profile" }).click();
  await page.getByLabel("Age").fill("11");
  await page.getByRole("button", { name: "Save profile" }).click();
  await expect(page.getByText("Test child's profile was updated.")).toBeVisible();
  expect(writes).toEqual([{ path: `/api/v1/children/${child.id}`, body: { name: "Test child", age: 11, avatar: "curly", dailyLimitMinutes: 90 } }]);
});

const UNAVAILABLE = "but no explanation is available";
const UNCLEAR = "could not identify one clear type of activity";
const EXPLANATION_CASES = [
  { name: "none was produced", explanation: null, text: UNAVAILABLE },
  { name: "it failed verification", explanation: { status: "invalid", group: null, corroborated: false }, text: UNAVAILABLE },
  { name: "there was too little data", explanation: { status: "insufficient_data", group: null, corroborated: false }, text: UNAVAILABLE },
  { name: "it was not stable", explanation: { status: "limited", group: null, corroborated: false }, text: UNCLEAR },
  { name: "the methods conflicted", explanation: { status: "conflicting", group: null, corroborated: false }, text: UNCLEAR },
];

for (const { name, explanation, text } of EXPLANATION_CASES) {
  test(`explanation fallback: ${name}`, async ({ page }) => {
    await mockApi(page, { behavior: [unusual(explanation)] });
    await page.goto("/");
    const overview = page.getByRole("region", { name: "XAI Explanation" });
    await expect(overview).toContainText(text);
    await expect(overview).not.toContainText(/No unusual activity|SHAP|contributed/);
    await page.getByRole("link", { name: "Behavioral Anomaly" }).click();
    await expect(page.getByRole("main")).toContainText(text);
    await expect(page.getByRole("main")).not.toContainText(/SHAP|contributed/);
  });
}

test("a group that only SHAP supports asks for caution", async ({ page }) => {
  await mockApi(page, { behavior: [unusual({ status: "supported", group: "Language activity", corroborated: false })] });
  await page.goto("/");
  const explanation = page.getByRole("region", { name: "XAI Explanation" });
  await expect(explanation).toContainText("Language activity contributed");
  await expect(explanation).toContainText("a second method (LIME) did not confirm it");
  await expect(explanation).not.toContainText("Two explanation methods");
});

test("calendar context is not described as the child's activity", async ({ page }) => {
  await mockApi(page, { behavior: [unusual({ status: "supported", group: "Calendar context", corroborated: true })] });
  await page.goto("/");
  await expect(page.getByRole("region", { name: "XAI Explanation" })).toContainText("It is not something your child did.");
});

test("days that could not be checked are never shown as normal", async ({ page }) => {
  const typical = ["22", "23", "25", "26", "27"].map((day) => ({ childId: child.id, date: `2026-12-${day}`, status: "typical", explanation: null }));
  await mockApi(page, { behavior: [...typical, { childId: child.id, date: "2026-12-24", status: "insufficient", explanation: null }] });
  await page.goto("/");
  const explanation = page.getByRole("region", { name: "XAI Explanation" });
  await expect(explanation).toContainText("No unusual activity on the days we could check");
  await expect(explanation).toContainText("2 days could not be checked");
  await expect(explanation).not.toContainText("every day");
  await page.getByRole("link", { name: "Behavioral Anomaly" }).click();
  const results = page.getByRole("region", { name: "Daily Results: Test child" }).getByRole("listitem");
  await expect(results.filter({ hasText: "24 Dec" })).toHaveText("24 Dec: Not enough information");
  // 28 Dec has no record at all.
  await expect(results.filter({ hasText: "28 Dec" })).toHaveText("28 Dec: Not enough information");
  await expect(results.filter({ hasText: "22 Dec" })).toHaveText("22 Dec: No unusual activity");
});

const assessment = (overrides: object) => ({
  childId: child.id, periodStart: "2026-12-15", periodEnd: "2026-12-28", counts: { calm: 8, defensive: 1, distressed: 1, unclear: 0 },
  pattern: "Calm / reflective", patternSupported: false, reason: "mixed_or_opposing", trend: "not enough data", supportingFeature: null,
  supportingValue: null, change: "Change text from Component 4.", guidance: "Guidance text from Component 4.", guidanceTier: "neutral", ...overrides,
});

test("a pattern is named only when Component 4 supports it", async ({ page }) => {
  await mockApi(page, { "emotional-assessments": [assessment({ patternSupported: true, reason: "supported", guidanceTier: "general" })] });
  await page.goto("/emotional-wellbeing");
  const card = page.getByRole("region", { name: "AI Explanation: Test child" });
  await expect(card).toContainText("Closest match: Calm / reflective");
  await expect(card).toContainText("8 of 10 sessions were recorded as calm. That share supported the AI's pattern match.");
  await expect(card).toContainText("Change text from Component 4.");
  await expect(card).toContainText("Guidance text from Component 4.");
  await expect(card).not.toContainText(/still in progress|general advice/);
});

for (const reason of ["mixed_or_opposing", "interaction_driven", "invalid_numerics", "a_reason_added_later"]) {
  test(`an unsupported pattern is withheld: ${reason}`, async ({ page }) => {
    await mockApi(page, { "emotional-assessments": [assessment({ reason })] });
    for (const path of ["/", "/emotional-wellbeing"]) {
      await page.goto(path);
      await expect(page.getByText("The records do not support a specific emotional pattern")).toBeVisible();
      await expect(page.getByRole("main")).not.toContainText(/Closest match|Calm \/ reflective/);
    }
  });
}

const NOT_ENOUGH = "but the recorded responses do not provide enough evidence to support a specific emotional pattern.";
const UNSUPPORTED_CASES = [
  { overrides: { reason: "interaction_specific_attribution", supportingFeature: "mean_turns", supportingValue: 4.75 }, text: "Conversation length was considered (an average of 4.8 turns per session), " },
  { overrides: { reason: "interaction_specific_attribution", supportingFeature: "self_regulation", supportingValue: 0.5 }, text: "were considered (found in 5 of 10 sessions), " },
  { overrides: { reason: "interaction_driven" }, text: "Details other than the recorded responses were considered, " },
  { overrides: { reason: "narrow_specific_attribution" }, text: "8 of 10 sessions were recorded as calm. This was the most common response, " },
];

for (const { overrides, text } of UNSUPPORTED_CASES) {
  test(`an unsupported pattern is never said to be supported: ${text}`, async ({ page }) => {
    await mockApi(page, { "emotional-assessments": [assessment(overrides)] });
    await page.goto("/emotional-wellbeing");
    const card = page.getByRole("region", { name: "AI Explanation: Test child" });
    await expect(card).toContainText(text + NOT_ENOUGH);
    await expect(card).not.toContainText(/pattern match|supported the AI/);
  });
}

test("a summary in the record is shown unless the parent hides it", async ({ page }) => {
  const settings = { displayName: "Test", showSessionSummaries: true, hideSensitiveReasons: false, showUrgentBadge: true, notifyUrgent: true, notifyFlagged: true, weeklySummary: false };
  const notifications = [{ ...urgent("self_harm"), summary: "Summary text from the record." }];
  for (const { change, count } of [{ change: {}, count: 1 }, { change: { showSessionSummaries: false }, count: 0 }, { change: { hideSensitiveReasons: true }, count: 0 }]) {
    await mockApi(page, { notifications, settings: { ...settings, ...change } });
    await page.goto("/notifications");
    await expect(page.getByRole("region", { name: "Urgent Alerts" }).locator(":scope > ul > li")).toHaveCount(1);
    await expect(page.getByText("Summary text from the record.")).toHaveCount(count);
  }
});

test("too few sessions give no pattern", async ({ page }) => {
  await mockApi(page, { "emotional-assessments": [assessment({ pattern: null, reason: "insufficient_observations" })] });
  await page.goto("/emotional-wellbeing");
  await expect(page.getByRole("region", { name: "AI Explanation: Test child" })).toContainText("too few recorded sessions");
  await page.goto("/");
  await expect(page.getByText("Not enough information to describe a pattern")).toBeVisible();
});

test("urgent alerts describe recorded content and keep their severity", async ({ page }) => {
  await mockApi(page, { notifications: ["self_harm", "harm_to_others", "acute_distress"].map(urgent) });
  await page.goto("/notifications");
  const alerts = page.getByRole("region", { name: "Urgent Alerts" }).locator(":scope > ul > li");
  await expect(alerts).toHaveCount(3);
  await expect(alerts.nth(0)).toContainText("Wording related to self-harm was detected");
  await expect(alerts.nth(1)).toContainText("Content about harming others");
  await expect(alerts.nth(1)).toContainText("This describes the content, not what your child intends.");
  await expect(alerts.nth(2)).toContainText("is not a diagnosis");
  for (let index = 0; index < 3; index += 1) await expect(alerts.nth(index)).toContainText("High risk");
});

const notification = (kind: string, riskLevel: string, day: number, time: string | null = "12:00") => ({
  id: `${kind}-${riskLevel}-${day}-${time}`, kind, childId: child.id, date: `2026-12-${day}`, time, riskLevel,
  ...(kind === "behavior" ? {} : { urgentReason: kind === "urgent" ? "self_harm" : "none" }),
});

const ORDER_CASES = [
  {
    name: "older urgent alerts come before newer notifications, newest urgent first",
    notifications: [notification("flagged", "high", 28), notification("behavior", "moderate", 27, null), notification("urgent", "high", 22), notification("urgent", "high", 24)],
    expected: [/Self-harm related content.*24 Dec 2026/, /Self-harm related content.*22 Dec 2026/],
  },
  {
    name: "urgent alerts are ordered by date even when their risk levels differ",
    notifications: [notification("urgent", "high", 23), notification("urgent", "moderate", 25)],
    expected: [/25 Dec 2026.*Moderate/, /23 Dec 2026.*High/],
  },
  {
    name: "one urgent alert is followed by the most severe of the rest",
    notifications: [notification("flagged", "moderate", 28), notification("flagged", "high", 23), notification("urgent", "high", 22)],
    expected: [/Self-harm related content.*22 Dec 2026/, /Session flagged for review.*23 Dec 2026.*High/],
  },
  {
    name: "without urgent alerts, severity comes before date",
    notifications: [notification("flagged", "low", 28), notification("behavior", "moderate", 26, null), notification("flagged", "high", 22)],
    expected: [/22 Dec 2026.*High/, /Unusual activity.*26 Dec 2026.*Not rated/],
  },
  {
    name: "the same severity is ordered newest first, including by time",
    notifications: [notification("flagged", "moderate", 25, "09:00"), notification("flagged", "moderate", 24), notification("flagged", "moderate", 25, "18:30")],
    expected: [/25 Dec 2026, 18:30/, /25 Dec 2026, 09:00/],
  },
];

for (const { name, notifications, expected } of ORDER_CASES) {
  test(`recent notifications: ${name}`, async ({ page }) => {
    await mockApi(page, { notifications });
    await page.goto("/");
    await expect(page.getByRole("region", { name: "Recent Safety Notifications" }).getByRole("listitem")).toHaveText(expected);
  });
}

const session = {
  sessionId: "s1", childId: child.id, timestamp: "2026-12-25T12:00", riskLevel: "moderate", emotionalState: "calm",
  selfRegulationShown: true, escalationFlag: true, dialogueTurns: 4,
};
const flagged = (urgency: object) => ({ ...notification("flagged", "moderate", 25), urgentReason: undefined, ...urgency });
const confirmed = notification("urgent", "high", 26);

const URGENCY_CASES = [
  { name: "a missing field is unknown", notifications: [flagged({})], tile: /^Urgency Unknown 1 flagged session to review$/, section: "Urgency unknown for 1 flagged session", count: null },
  { name: "a null value is unknown", notifications: [flagged({ urgentReason: null })], tile: /^Urgency Unknown/, section: "Urgency unknown for 1 flagged session", count: null },
  { name: "an unrecognised value is unknown", notifications: [flagged({ urgentReason: "added_later" })], tile: /^Urgency Unknown/, section: "Urgency unknown for 1 flagged session", count: null },
  { name: "one unknown session among known ones is enough", notifications: [flagged({}), notification("flagged", "low", 24)], tile: /^Urgency Unknown 1 flagged session/, section: "Urgency unknown for 1 flagged session", count: null },
  { name: "unknown urgency is reported even without session records", sessions: [], notifications: [flagged({})], tile: /^Urgency Unknown/, section: "Urgency unknown for 1 flagged session", count: null },
  { name: "a confirmed alert is shown together with unknown ones", notifications: [confirmed, flagged({})], tile: /^1 Urgent Alert Need your attention 1 more with unknown urgency$/, section: "1 more flagged session may also be urgent", count: "1 in this list" },
  { name: "a confirmed alert alone mentions nothing unknown", notifications: [confirmed], tile: /^1 Urgent Alert Need your attention$/, section: "Self-harm related content", count: "1 in this list" },
  { name: "an explicit none is not urgent", notifications: [flagged({ urgentReason: "none" })], tile: /^No Urgent Alerts In the recorded sessions$/, section: "No urgent alerts were found", count: "0 in this list" },
  { name: "no session records are unavailable", sessions: [], notifications: [], tile: /^Alerts Unavailable/, section: "Information unavailable", count: null },
];

for (const { name, sessions = [session], notifications, tile, section, count } of URGENCY_CASES) {
  test(`urgency: ${name}`, async ({ page }) => {
    await mockApi(page, { sessions, notifications });
    await page.goto("/");
    await expect(page.getByRole("main").getByRole("link", { name: tile })).toBeVisible();
    await page.goto("/notifications");
    const urgentAlerts = page.getByRole("region", { name: "Urgent Alerts" });
    await expect(urgentAlerts).toContainText(section);
    if (count) await expect(urgentAlerts).toContainText(count);
    else await expect(urgentAlerts).not.toContainText(/in this list|no urgent alerts/i);
  });
}
