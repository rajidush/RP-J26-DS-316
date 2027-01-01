import { expect, test } from "@playwright/test";
import { PAGES } from "./pages";

for (const { path, name } of PAGES) {
  test(`${name} fits the screen width`, async ({ page }) => {
    await page.goto(path);
    await expect(page.getByRole("heading", { level: 1, name })).toBeVisible();
    await expect(page.getByText("Loading", { exact: true })).toHaveCount(0);
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    expect(overflow).toBeLessThanOrEqual(0);
  });
}

test("the menu button opens the navigation on small screens", async ({ page, viewport }) => {
  test.skip(viewport!.width >= 1024, "The sidebar is always visible on large screens.");
  await page.goto("/");
  await page.getByRole("button", { name: "Open menu" }).click();
  await page.getByRole("dialog").getByRole("link", { name: "Settings" }).click();
  await expect(page.getByRole("heading", { level: 1, name: "Settings" })).toBeVisible();
  await expect(page.getByRole("dialog")).toHaveCount(0);
});
