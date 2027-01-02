import { expect, test, type Page } from "@playwright/test";

const openPage = (page: Page, name: string) => page.getByRole("navigation", { name: "Main" }).getByRole("link", { name }).click();

test("no daily limit is shown or editable anywhere", async ({ page }) => {
  await page.goto("/");
  const main = page.getByRole("main");
  await expect(main.getByText("Screen time information is not available")).toBeVisible();
  await expect(main.getByText(/daily limit/i)).toHaveCount(0);
  await expect(page.getByRole("note", { name: "Demo data" })).toBeVisible();
  await openPage(page, "Activity & Screen Time");
  await expect(main.getByText("Screen time information is not available")).toBeVisible();
  await expect(main.getByText(/daily limit/i)).toHaveCount(0);
  await openPage(page, "Child Profiles");
  await expect(main.getByRole("heading", { name: "Alex" })).toBeVisible();
  await expect(main.getByText(/limit/i)).toHaveCount(0);
  for (const button of ["Add child", "Edit Alex's profile"]) {
    await page.getByRole("button", { name: button }).click();
    const dialog = page.getByRole("dialog");
    await expect(dialog.getByLabel("Name")).toBeVisible();
    await expect(dialog.getByText(/limit/i)).toHaveCount(0);
    await dialog.getByRole("button", { name: "Cancel" }).click();
    await expect(dialog).toHaveCount(0);
  }
});
