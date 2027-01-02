import { expect, test } from "@playwright/test";

const lastFourWeeks = async (page: import("@playwright/test").Page) => {
  await page.getByRole("button", { name: /Date range/ }).click();
  await page.getByRole("button", { name: "Last 28 days" }).click();
};

test("urgent alerts, flagged sessions and behavior observations stay separate", async ({ page }) => {
  await page.goto("/notifications");
  const urgent = page.getByRole("region", { name: "Urgent Alerts" });
  const flagged = page.getByRole("region", { name: "Flagged Sessions" });
  await expect(urgent.getByRole("heading", { level: 3 })).toHaveText(["Self-harm related content", "Strong distress recorded in a session"]);
  await expect(urgent.getByText("Alex · 28 Dec 2026, 22:50").first()).toBeVisible();
  await expect(flagged.getByRole("heading", { level: 3 })).toHaveText(["Session flagged for review"]);
  await expect(page.getByRole("region", { name: "Behavior Observations" }).getByRole("heading", { level: 3 })).toHaveText(["Unusual activity", "Unusual activity", "Unusual activity"]);
  await expect(urgent.getByText(/contact emergency services immediately/)).toHaveCount(2);
});

test("demo sessions have no summaries, because their records do not say what was discussed or why they ended", async ({ page }) => {
  await page.goto("/notifications");
  await lastFourWeeks(page);
  await expect(page.getByRole("region", { name: "Urgent Alerts" }).locator(":scope > ul > li")).toHaveCount(2);
  await expect(page.getByRole("region", { name: "Flagged Sessions" }).locator(":scope > ul > li")).toHaveCount(3);
  await expect(page.getByRole("main")).not.toContainText(/session summary|your child discussed|session covered|ended (early|so)|could (check in|help)/i);
});

test("a missing urgency field is reported as unknown, not as not urgent", async ({ page }) => {
  await page.goto("/notifications");
  await lastFourWeeks(page);
  const flagged = page.getByRole("region", { name: "Flagged Sessions" });
  await expect(flagged.getByText("1 session has no urgency information.")).toBeVisible();
  await expect(flagged.locator(":scope > ul > li").filter({ hasText: "18 Dec 2026" })).toContainText("does not say whether it was urgent");
});

test("unknown urgency never appears as no urgent alerts", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("combobox", { name: "Select child" }).click();
  await page.getByRole("option", { name: "Emma" }).click();
  await page.getByRole("button", { name: /Date range/ }).click();
  await page.getByLabel("From").fill("2026-12-18");
  await page.getByLabel("To").fill("2026-12-24");
  await page.getByRole("button", { name: "Apply dates" }).click();
  await expect(page.getByRole("link", { name: "Urgency Unknown 1 flagged session to review" })).toBeVisible();
  await expect(page.getByRole("main")).not.toContainText(/no urgent alerts/i);
  await page.getByRole("navigation", { name: "Main" }).getByRole("link", { name: "Safety Notifications" }).click();
  await expect(page.getByRole("region", { name: "Urgent Alerts" })).toContainText("Urgency unknown for 1 flagged session");
  await expect(page.getByRole("main")).not.toContainText(/no urgent alerts/i);
});

test("emotional assessments show only what Component 4 supports", async ({ page }) => {
  await page.goto("/emotional-wellbeing");
  const alex = page.getByRole("region", { name: "AI Explanation: Alex" });
  await expect(alex).toContainText("Assessment period: 16 – 29 Dec 2026 (still in progress)");
  await expect(alex).toContainText("12 sessions were recorded: 7 calm, 3 defensive, 1 distressed, 1 unclear.");
  await expect(alex).toContainText("Conversation length was considered (an average of 4.8 turns per session), but the recorded responses do not provide enough evidence to support a specific emotional pattern.");
  const emma = page.getByRole("region", { name: "AI Explanation: Emma" });
  await expect(emma).toContainText("Conversation length was considered (an average of 4.7 turns per session), but the recorded responses do not provide enough evidence");
  await expect(emma).toContainText("Assessment period: 17 – 30 Dec 2026 (still in progress)");
  for (const card of [alex, emma]) {
    await expect(card).toContainText("The records do not support a specific emotional pattern");
    await expect(card).toContainText("Limited evidence");
    await expect(card).toContainText("Choose a quiet moment and listen at your child's pace.");
    await expect(card).not.toContainText(/pattern match|Closest match|Supported by records|Calm \/ reflective|Withdrawn/);
  }
});

const NOT_ZERO = "Not available does not mean zero. Your child may have used a device, but this dashboard has no record of when or for how long.";

for (const scenario of ["normal", "empty"]) {
  test(`the overview reports unavailable screen time and no values: ${scenario}`, async ({ page }) => {
    await page.goto(`/?scenario=${scenario}`);
    const main = page.getByRole("main");
    await expect(main.getByText("Screen time information is not available")).toBeVisible();
    await expect(main.getByText(NOT_ZERO)).toBeVisible();
    await expect(main.getByRole("link", { name: /screen time/i })).toHaveCount(0);
    await expect(main.locator('a[href="/activity"]')).toHaveCount(0);
    await expect(main.getByRole("region", { name: /^Screen Time/ })).toHaveCount(0);
    await expect(main).not.toContainText(/\d+ (h|m)\b|\/ day|daily limit|Total Screen Time/i);
  });
}

for (const scenario of ["normal", "empty", "error"]) {
  test(`the activity page reports unavailable screen time and no values: ${scenario}`, async ({ page }) => {
    await page.goto(`/activity?scenario=${scenario}`);
    const main = page.getByRole("main");
    await expect(page.getByText("Screen-time monitoring availability and records.")).toBeVisible();
    await expect(main.getByRole("region")).toHaveCount(1);
    const records = main.getByRole("region", { name: "Screen Time Records" });
    await expect(records).toContainText("Total screen time is not monitored, and daily usage records are not currently collected.");
    await expect(records).toContainText(NOT_ZERO);
    // No number, child, chart or filter may suggest that something was measured.
    await expect(records).not.toContainText(/\d|Alex|Emma|language flag|average|limit/i);
    await expect(main.locator(".recharts-responsive-container, table")).toHaveCount(0);
    await expect(main.getByRole("combobox", { name: "Select child" })).toHaveCount(0);
    await expect(main.getByRole("button", { name: /Date range/ })).toHaveCount(0);
  });
}

const RECORD_PAGES = ["/", "/emotional-wellbeing", "/behavioral-anomaly", "/notifications"];

for (const path of RECORD_PAGES) {
  test(`${path} shows an error, never an all-clear, when loading fails`, async ({ page }) => {
    await page.goto(`${path}?scenario=error`);
    await expect(page.getByRole("alert")).toContainText("This does not mean that there are no alerts");
    await expect(page.getByRole("button", { name: "Try again" })).toBeVisible();
    await expect(page.getByText(/No urgent alerts|No unusual activity/i)).toHaveCount(0);
  });
}

test("empty records are unavailable, not an all-clear", async ({ page }) => {
  await page.goto("/notifications?scenario=empty");
  await expect(page.getByText("Information unavailable")).toHaveCount(3);
  await page.goto("/?scenario=empty");
  await expect(page.getByRole("link", { name: /Behavioral Status Not enough information/ })).toBeVisible();
  await expect(page.getByRole("link", { name: /No Urgent Alerts/ })).toHaveCount(0);
});

test("a loading state appears while records load", async ({ page }) => {
  await page.goto("/?scenario=slow");
  await expect(page.getByRole("status").filter({ hasText: "Loading" })).toBeVisible();
});
