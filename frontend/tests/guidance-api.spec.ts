import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";
import { GUIDANCE_TEMPLATES, type GuidanceCategory } from "@/lib/guidance";

/** Safety guidance for API responses. Every response is mocked; nothing is connected. */
const range = { start: "2026-12-22", end: "2026-12-28" };
const child = (id: string, name: string) => ({
  id, name, age: 10, avatar: "curly", dailyLimitMinutes: null, device: { deviceName: "Test device", linkedOn: "2026-12-01" },
});
const settings = {
  displayName: "Test", showSessionSummaries: true, hideSensitiveReasons: false, showUrgentBadge: true, notifyUrgent: true,
  notifyFlagged: true, weeklySummary: false,
};
const record = (id: string, childId: string, day: number, more: object = {}) => ({
  id, kind: "urgent", childId, date: `2026-12-${day}`, time: "18:00", riskLevel: "high", ...more,
});

async function mock(page: Page, notifications: object[], more: Record<string, unknown> = {}) {
  const responses: Record<string, unknown> = {
    "data-window": range, children: [child("robin", "Robin"), child("casey", "Casey")], sessions: [], behavior: [], notifications,
    "emotional-assessments": [], settings, ...more,
  };
  await page.route("http://localhost:4176/api/v1/**", (route) => {
    const answer = responses[new URL(route.request().url()).pathname.split("/").pop()!];
    const headers = { "Access-Control-Allow-Origin": "*" };
    return answer === 500 ? route.fulfill({ status: 500, headers }) : route.fulfill({ json: answer, headers });
  });
}

const PAGES = ["/", "/notifications"];
const guidanceFor = (page: Page, name = "") => page.getByRole("article", { name: `Guidance for ${name}` });
const loaded = (page: Page, path: string) =>
  expect(page.getByRole("region", { name: path === "/" ? "Parent Guidance" : "Urgent Alerts" })).toBeVisible();
const ALL = Object.keys(GUIDANCE_TEMPLATES) as GuidanceCategory[];

test("several alerts and children each get only their own guidance on both pages", async ({ page }) => {
  await mock(page, [
    record("n1", "robin", 28, { urgentReason: "self_harm" }), record("n2", "robin", 27, { urgentReason: "harm_to_others" }),
    record("n3", "casey", 28, { urgentReason: "acute_distress" }), record("n4", "casey", 26, { urgentReason: "added_later" }),
    record("n5", "casey", 25),
  ]);
  const expected: [string, GuidanceCategory][] = [
    ["Robin, 28 Dec", "self_harm"], ["Robin, 27 Dec", "harm_to_others"], ["Casey, 28 Dec", "acute_distress"],
    ["Casey, 26 Dec", "unknown"], ["Casey, 25 Dec", "unknown"],
  ];
  const REASON: Record<string, string> = {
    "Robin, 28 Dec": "Self-harm", "Robin, 27 Dec": "Harm to others", "Casey, 28 Dec": "Strong distress",
    "Casey, 26 Dec": "Not recognised", "Casey, 25 Dec": "Not recorded",
  };
  const texts: string[][] = [];
  for (const path of PAGES) {
    await page.goto(path);
    await expect(guidanceFor(page)).toHaveCount(5);
    for (const [name, key] of expected) {
      const card = guidanceFor(page, name);
      const template = GUIDANCE_TEMPLATES[key];
      for (const text of [`Reason: ${REASON[name]}`, template.introduction, ...template.actions, template.professionalSupport, template.immediateDanger]) {
        await expect(card).toContainText(text);
      }
      for (const other of ALL.filter((value) => value !== key)) await expect(card).not.toContainText(GUIDANCE_TEMPLATES[other].title);
    }
    await expect(page.getByRole("main")).not.toContainText("added_later");
    texts.push((await guidanceFor(page).allInnerTexts()).sort());
  }
  expect(texts[0]).toEqual(texts[1]);
});

test("guidance sits inside its own notification", async ({ page }) => {
  await mock(page, [record("n1", "robin", 28, { urgentReason: "self_harm" }), record("n2", "casey", 28, { urgentReason: "acute_distress" })]);
  await page.goto("/notifications");
  const alerts = page.getByRole("region", { name: "Urgent Alerts" }).locator(":scope > ul > li");
  await expect(alerts).toHaveCount(2);
  await expect(alerts.nth(0).getByRole("article")).toHaveAccessibleName(/Robin/);
  await expect(alerts.nth(1).getByRole("article")).toHaveAccessibleName(/Casey/);
});

test("reasons of none and non-urgent records get no guidance", async ({ page }) => {
  await mock(page, [
    record("n1", "robin", 28, { urgentReason: "none" }), record("n2", "robin", 27, { kind: "flagged", urgentReason: "none" }),
    record("n3", "casey", 26, { kind: "behavior", time: null }),
  ]);
  for (const path of PAGES) {
    await page.goto(path);
    await loaded(page, path);
    await expect(guidanceFor(page)).toHaveCount(0);
    await expect(page.getByRole("region", { name: "Safety Guidance" })).toHaveCount(0);
  }
});

for (const [name, urgency, text] of [
  ["missing", {}, "Reason: Not recorded"], ["null", { urgentReason: null }, "Reason: Not recorded"],
  ["sent under another field name", { urgent_reason: "self_harm" }, "Reason: Not recorded"],
  ["unrecognised", { urgentReason: "added_later" }, "Reason: Not recognised"],
] as const) {
  test(`a flagged session whose reason is ${name} gets neutral guidance`, async ({ page }) => {
    await mock(page, [record("n1", "robin", 28, { kind: "flagged", ...urgency })]);
    for (const path of PAGES) {
      await page.goto(path);
      await expect(guidanceFor(page, "Robin")).toContainText(text);
      await expect(guidanceFor(page, "Robin")).toContainText(GUIDANCE_TEMPLATES.unknown.title);
      await expect(page.getByRole("main")).not.toContainText(/self.harm|strong distress/i);
    }
  });
}

test("the source session is shown only when a loaded session confirms it", async ({ page }) => {
  const session = {
    sessionId: "s1", childId: "robin", timestamp: "2026-12-28T18:00", riskLevel: "high", emotionalState: "distressed",
    selfRegulationShown: false, escalationFlag: true, dialogueTurns: 4,
  };
  const notifications = [record("s1", "robin", 28, { urgentReason: "self_harm" }), record("n2", "casey", 28, { urgentReason: "self_harm" })];
  await mock(page, notifications, { sessions: [session] });
  for (const path of PAGES) {
    await page.goto(path);
    await expect(guidanceFor(page, "Robin")).toContainText("Source session: s1");
    await expect(guidanceFor(page, "Casey")).not.toContainText("Source session");
  }
  await page.unrouteAll();
  await mock(page, notifications, { sessions: 500 });
  for (const path of PAGES) {
    await page.goto(path);
    await expect(guidanceFor(page, "Robin")).not.toContainText("Source session");
    await expect(guidanceFor(page, "Robin")).toContainText(GUIDANCE_TEMPLATES.self_harm.title);
  }
});

for (const [name, value] of [["hidden", { ...settings, hideSensitiveReasons: true }], ["not loaded", 500]] as const) {
  test(`guidance does not reveal the reason while sensitive details are ${name}`, async ({ page }) => {
    await mock(page, [record("n1", "robin", 28, { urgentReason: "self_harm", summary: "Private summary." })], { settings: value });
    for (const path of PAGES) {
      await page.goto(path);
      await expect(guidanceFor(page, "Robin")).toContainText("Reason: Hidden");
      await expect(guidanceFor(page, "Robin")).toContainText(GUIDANCE_TEMPLATES.unknown.title);
      await expect(page.getByRole("main")).not.toContainText(/self.harm|suicid|Private summary/i);
      expect(await page.getByRole("main").innerHTML()).not.toContain("self_harm");
    }
  });
}

test("guidance never repeats the session summary", async ({ page }) => {
  await mock(page, [record("n1", "robin", 28, { urgentReason: "self_harm", summary: "Summary text." })]);
  for (const path of PAGES) {
    await page.goto(path);
    await expect(guidanceFor(page, "Robin")).not.toContainText("Summary text.");
  }
});

test("guidance is accessible and fits narrow and wide screens", async ({ page }) => {
  await mock(page, [
    record("a-very-long-session-reference-without-any-space-0123456789", "robin", 28, { urgentReason: "self_harm" }),
    record("n2", "casey", 28, { urgentReason: "harm_to_others" }), record("n3", "casey", 27, { kind: "flagged" }),
  ]);
  for (const path of PAGES) {
    for (const width of [320, 820, 1536]) {
      await page.setViewportSize({ width, height: 900 });
      await page.goto(path);
      await expect(guidanceFor(page)).toHaveCount(3);
      expect(await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth), `${path} at ${width}px`).toBeLessThanOrEqual(0);
    }
    expect((await new AxeBuilder({ page }).include("article").analyze()).violations).toEqual([]);
  }
});
