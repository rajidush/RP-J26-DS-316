import { expect, test } from "@playwright/test";

test("without a backend the app shows an error and never falls back to demo data", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("alert")).toContainText("could not be reached");
  await expect(page.getByText(/Alex|Emma/)).toHaveCount(0);
});
