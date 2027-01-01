import { expect, test, type Page } from "@playwright/test";

const openPage = (page: Page, name: string) => page.getByRole("navigation", { name: "Main" }).getByRole("link", { name }).click();
const limitLine = (page: Page) => page.locator(".recharts-reference-line");

async function setLimit(page: Page, child: string, hours: string) {
  await page.getByRole("button", { name: `Edit ${child}'s profile` }).click();
  await page.getByLabel("Daily limit in hours").fill(hours);
  await page.getByRole("button", { name: "Save profile" }).click();
  await expect(page.getByRole("dialog")).toHaveCount(0);
}

test("no daily limit is shown anywhere until a parent sets one", async ({ page }) => {
  await page.goto("/");
  const main = page.getByRole("main");
  await expect(main.getByRole("region", { name: /^Screen Time/ })).toBeVisible();
  await expect(main.getByText(/daily limit/i)).toHaveCount(0);
  await expect(limitLine(page)).toHaveCount(0);
  await expect(page.getByRole("note", { name: "Demo data" })).toBeVisible();
  await openPage(page, "Activity & Screen Time");
  await expect(main.getByText("No limit set")).toBeVisible();
  await expect(main.getByText(/daily limit/i)).toHaveCount(0);
  await expect(limitLine(page)).toHaveCount(0);
  await openPage(page, "Child Profiles");
  await expect(main.getByText("No daily limit set")).toHaveCount(2);
  await page.getByRole("button", { name: "Add child" }).click();
  await expect(page.getByLabel("Daily limit in hours")).toHaveValue("");
});

test("a limit set by the parent is shown, and disappears when cleared", async ({ page }) => {
  await page.goto("/profiles");
  await setLimit(page, "Alex", "4");
  await openPage(page, "Overview");
  const chart = page.getByRole("region", { name: /^Screen Time/ });
  // Emma has no limit, so a line or a percentage for both children would be an assumption.
  await expect(chart).toBeVisible();
  await expect(chart.getByText(/Daily limit/)).toHaveCount(0);
  await expect(page.getByText("of the daily limit")).toHaveCount(0);

  await openPage(page, "Child Profiles");
  await setLimit(page, "Emma", "4");
  await openPage(page, "Overview");
  await expect(chart.getByText("Daily limit (4 h)")).toBeVisible();
  await expect(limitLine(page)).toHaveCount(1);
  await expect(page.getByRole("link", { name: /Total Screen Time .* 96% of the daily limit/ })).toBeVisible();

  await openPage(page, "Child Profiles");
  await setLimit(page, "Emma", "");
  await openPage(page, "Overview");
  await expect(chart).toBeVisible();
  await expect(chart.getByText(/Daily limit/)).toHaveCount(0);
});
