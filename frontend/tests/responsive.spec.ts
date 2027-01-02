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

test("unsaved settings ask before another page opens", async ({ page, viewport }) => {
  const open = async (name: string) => {
    if (viewport!.width < 1024) await page.getByRole("button", { name: "Open menu" }).click();
    await page.getByRole("navigation", { name: "Main" }).getByRole("link", { name }).click();
  };
  const heading = (name: string) => page.getByRole("heading", { level: 1, name });
  const question = page.getByRole("dialog", { name: "Leave without saving?" });
  const weekly = page.getByRole("switch", { name: "Weekly summary" });
  await page.goto("/");
  await open("Settings");
  await weekly.click();
  await open("Activity & Screen Time");
  await expect(question).toBeVisible();
  await question.getByRole("button", { name: "Stay on this page" }).click();
  await expect(question).toHaveCount(0);
  await expect(heading("Settings")).toBeVisible();
  await expect(weekly).toBeChecked();
  // The browser's Back button is covered too.
  await page.goBack();
  await question.getByRole("button", { name: "Leave without saving" }).click();
  await expect(heading("Overview")).toBeVisible();
  await open("Settings");
  await expect(weekly).not.toBeChecked();
  await weekly.click();
  await page.getByRole("button", { name: "Save settings" }).click();
  await expect(page.getByText("Settings saved until you reload the page.")).toBeVisible();
  await open("Activity & Screen Time");
  await expect(heading("Activity & Screen Time")).toBeVisible();
  await expect(question).toHaveCount(0);
});
