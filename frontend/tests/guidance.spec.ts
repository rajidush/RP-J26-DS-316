import { expect, test } from "@playwright/test";
import { GUIDANCE_TEMPLATES, selectGuidance, sourceSession } from "@/lib/guidance";
import type { EducatorSession, NotificationKind, SafetyNotification, UrgentReason } from "@/types";

const item = (urgentReason: unknown, kind: NotificationKind = "urgent"): SafetyNotification => ({
  id: "s1", kind, childId: "a", date: "2026-12-28", time: "18:00", riskLevel: "high", urgentReason: urgentReason as UrgentReason,
});
const REASONS = ["self_harm", "harm_to_others", "acute_distress"] as const;

/* ---- Selection ---- */

for (const reason of REASONS) {
  test(`${reason} selects its own guidance`, () => {
    for (const kind of ["urgent", "flagged"] as const) {
      expect(selectGuidance(item(reason, kind))).toEqual({ key: reason, template: GUIDANCE_TEMPLATES[reason], reasonState: "recorded" });
    }
  });
}

test("a missing reason is neutral and never assumed", () => {
  const { urgentReason: _, ...absent } = item("self_harm");
  for (const record of [absent, item(undefined), item(null), item("")]) {
    expect(selectGuidance(record)).toMatchObject({ key: "unknown", reasonState: "missing" });
  }
});

test("a reason outside the contract is neutral, even when it resembles a known one", () => {
  for (const value of ["added_later", "Self_Harm", "self-harm", " acute_distress", "constructor", "__proto__", "unknown", 3, {}]) {
    expect(selectGuidance(item(value)), String(value)).toMatchObject({ key: "unknown", reasonState: "unrecognised" });
  }
});

test("none and behavior observations give no guidance", () => {
  for (const kind of ["urgent", "flagged"] as const) expect(selectGuidance(item("none", kind))).toBeNull();
  for (const reason of [undefined, "none", "self_harm"]) expect(selectGuidance(item(reason, "behavior"))).toBeNull();
});

test("hiding sensitive details replaces specific guidance", () => {
  for (const reason of REASONS) expect(selectGuidance(item(reason), true)).toMatchObject({ key: "unknown", reasonState: "hidden" });
  expect(selectGuidance(item(undefined), true)).toMatchObject({ reasonState: "missing" });
  expect(selectGuidance(item("none"), true)).toBeNull();
});

test("risk level and other fields do not change the guidance", () => {
  const changed = { ...item("acute_distress"), riskLevel: "low", summary: "Mentions self_harm.", emotionalState: "distressed", anomalyScore: 1 } as SafetyNotification;
  expect(selectGuidance(changed)).toEqual(selectGuidance(item("acute_distress")));
});

test("every template is complete, distinct and free of claims about the child", () => {
  const templates = Object.values(GUIDANCE_TEMPLATES);
  for (const template of templates) {
    for (const text of [template.category, template.title, template.introduction, template.professionalSupport]) expect(text).not.toBe("");
    expect(template.actions.length).toBeGreaterThanOrEqual(3);
    expect(template.immediateDanger).toContain("contact emergency services immediately");
    expect(JSON.stringify(template)).not.toMatch(/your child (is|has) (suicidal|depressed|violent|dangerous)|disorder|the AI/i);
  }
  for (const field of ["category", "title", "introduction", "professionalSupport", "immediateDanger"] as const) {
    expect(new Set(templates.map((template) => template[field])).size).toBe(templates.length);
  }
  const { self_harm: _, ...others } = GUIDANCE_TEMPLATES;
  for (const template of [others.harm_to_others, others.unknown]) expect(JSON.stringify(template)).not.toMatch(/self-harm|suicid/i);
});

test("a source session is named only when a session of the same child has that ID", () => {
  const session: EducatorSession = {
    sessionId: "s1", childId: "a", timestamp: "2026-12-28T18:00", riskLevel: "high", emotionalState: "distressed",
    selfRegulationShown: false, escalationFlag: true, dialogueTurns: 4,
  };
  expect(sourceSession(item("self_harm"), [session])).toBe("s1");
  expect(sourceSession(item("self_harm"), [{ ...session, childId: "b" }])).toBeNull();
  expect(sourceSession(item("self_harm"), [])).toBeNull();
  expect(sourceSession(item("self_harm"), null)).toBeNull();
});

/* ---- Demo mode ---- */

test("demo alerts of two children keep their own guidance, the same on both pages", async ({ page }) => {
  const texts: string[][] = [];
  for (const path of ["/", "/notifications"]) {
    await page.goto(path);
    const guidance = page.getByRole("article", { name: /^Guidance for/ });
    await expect(guidance).toHaveCount(2);
    const alex = page.getByRole("article", { name: "Guidance for Alex, 28 Dec 2026, 22:50" });
    await expect(alex).toContainText("Reason: Self-harm");
    await expect(alex.getByText("Source session: demo-alex-session-28")).toBeHidden();
    await alex.getByText("Record details").click();
    await expect(alex.getByText("Source session: demo-alex-session-28")).toBeVisible();
    await alex.getByText("Record details").click();
    await expect(alex).toContainText(GUIDANCE_TEMPLATES.self_harm.title);
    await expect(alex).not.toContainText(GUIDANCE_TEMPLATES.acute_distress.title);
    const emma = page.getByRole("article", { name: /^Guidance for Emma, 25 Dec 2026/ });
    await expect(emma).toContainText("Reason: Strong distress");
    await expect(emma).toContainText(GUIDANCE_TEMPLATES.acute_distress.title);
    await expect(emma).not.toContainText(/self.harm/i);
    texts.push(await guidance.allInnerTexts());
  }
  expect(texts[0]).toEqual(texts[1]);
});

test("a demo session without a reason gets neutral guidance on both pages", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: /Date range/ }).click();
  await page.getByRole("button", { name: "Last 28 days" }).click();
  for (const last of [false, true]) {
    await expect(page.getByRole("article", { name: /^Guidance for/ })).toHaveCount(3);
    const unknown = page.getByRole("article", { name: /^Guidance for Emma, 18 Dec 2026/ });
    await expect(unknown).toContainText("Reason: Not recorded");
    await expect(unknown).toContainText("Review this alert yourself");
    if (!last) await page.getByRole("navigation", { name: "Main" }).getByRole("link", { name: /Safety Notifications/ }).click();
  }
});
