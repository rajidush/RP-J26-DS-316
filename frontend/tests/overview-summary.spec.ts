import { expect, test, type Page } from "@playwright/test";

const card = (page: Page, name: string) => page.getByRole("region", { name, exact: true });

async function show(page: Page, child: string, start: string, end: string) {
  await page.goto("/");
  await page.getByRole("combobox", { name: "Select child" }).click();
  await page.getByRole("option", { name: child }).click();
  await page.getByRole("button", { name: /Date range/ }).click();
  await page.getByLabel("From").fill(start);
  await page.getByLabel("To").fill(end);
  await page.getByRole("button", { name: "Apply dates" }).click();
  await expect(card(page, "XAI Explanation")).toBeVisible();
}

test("the explanation names one broad activity group and no specific reason", async ({ page }) => {
  await page.goto("/");
  const explanation = card(page, "XAI Explanation");
  await expect(explanation).toContainText("What influenced the result for Emma on 25 Dec 2026");
  await expect(explanation).toContainText("Screen activity contributed to this day looking more unusual to the AI.");
  await expect(explanation).toContainText("It does not mean time spent on screens.");
  await expect(explanation).toContainText("Two explanation methods (SHAP and LIME) pointed to this same broad type of activity.");
  await expect(explanation).toContainText("They do not confirm a specific event or cause.");
  await expect(explanation.getByRole("link", { name: "See all 3 unusual days" })).toBeVisible();
});

test("removed claims and made-up scores appear on no AI page", async ({ page }) => {
  for (const path of ["/", "/emotional-wellbeing", "/behavioral-anomaly", "/notifications"]) {
    await page.goto(path);
    await expect(page.getByText("Loading", { exact: true })).toHaveCount(0);
    await expect(page.getByRole("main").locator("section").first()).toBeVisible();
    await expect(page.getByRole("main")).not.toContainText(
      /late-night|more activity overall|did not follow the child|difference index|influenced the result most|second explanation check|Closest match/i,
    );
    await expect(page.getByRole("note", { name: "Demo data" })).toBeVisible();
  }
});

test("AI pages say that demo results come from made-up records", async ({ page }) => {
  for (const path of ["/", "/emotional-wellbeing", "/behavioral-anomaly"]) {
    await page.goto(path);
    await expect(page.getByText("were run on made-up records. The results do not describe a real child.")).toBeVisible();
  }
});

test("no unusual activity is confirmed when every day was checked", async ({ page }) => {
  await show(page, "Emma", "2026-12-26", "2026-12-28");
  await expect(card(page, "XAI Explanation")).toContainText("No unusual activity found");
  await expect(card(page, "XAI Explanation")).toContainText("The AI checked every day in these dates");
  await expect(card(page, "Behavioral Anomaly")).toHaveText(/No unusual activity was found on 3 checked days\.$/);
});

test("the summary keeps emotional and behavioral information apart", async ({ page }) => {
  await page.goto("/");
  const summary = card(page, "XAI Summary");
  const emotional = summary.getByRole("region", { name: "Emotional Pattern" });
  const behavioral = summary.getByRole("region", { name: "Behavioral Anomaly" });
  await expect(emotional).toContainText("14 sessions were recorded: 6 calm, 4 defensive, 2 distressed, 2 unclear.");
  await expect(emotional).toContainText("Alex (16 – 29 Dec 2026): The records do not support a specific emotional pattern.");
  await expect(emotional).toContainText("Emma (17 – 30 Dec 2026): The records do not support a specific emotional pattern.");
  await expect(emotional).not.toContainText(/unusual|activity/i);
  await expect(behavioral).toContainText("Unusual activity was found on 3 of 14 checked days.");
  await expect(behavioral).not.toContainText(/session|distress/i);
});

test("the summary is neutral when there are no records", async ({ page }) => {
  await page.goto("/?scenario=empty");
  const summary = card(page, "XAI Summary");
  await expect(summary).toContainText("No sessions were recorded in these dates");
  await expect(summary.getByText("Not enough information to describe a pattern")).toHaveCount(2);
  await expect(summary).toContainText("not enough information to check for unusual activity");
  await expect(card(page, "XAI Explanation")).toContainText("Explanation unavailable");
});

test("urgent alerts put safety guidance before general suggestions", async ({ page }) => {
  await page.goto("/");
  const safety = card(page, "Safety Guidance");
  await expect(safety.getByRole("article")).toHaveCount(2);
  await expect(safety).toContainText("contact emergency services immediately");
  const general = card(page, "Parent Guidance");
  await expect(general).toContainText("General suggestions for later");
  await expect(general).not.toContainText("emergency");
  expect((await safety.boundingBox())!.y).toBeLessThan((await general.boundingBox())!.y);
  await safety.getByRole("link", { name: "Review 2 urgent alerts" }).click();
  await expect(page).toHaveURL("/notifications");
});

test("without an urgent alert only general guidance is shown", async ({ page }) => {
  // 26 Dec has a flagged session, which is not urgent.
  await show(page, "Alex", "2026-12-22", "2026-12-26");
  await expect(card(page, "Safety Guidance")).toHaveCount(0);
  await expect(card(page, "Parent Guidance").getByRole("listitem")).toHaveCount(3);
  await expect(card(page, "Parent Guidance")).not.toContainText("for later");
});
