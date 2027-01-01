import { expect, test } from "@playwright/test";

test("profiles can be added, linked, edited and removed", async ({ page }) => {
  await page.goto("/profiles");
  await page.getByRole("button", { name: "Add child" }).click();
  await page.getByLabel("Name").fill("Sam");
  await page.getByLabel("Age").fill("12");
  await page.getByText("Curly hair").click({ force: true });
  await page.getByRole("button", { name: "Save profile" }).click();
  const sam = page.getByRole("region", { name: "Sam's profile" });
  await expect(sam).toContainText("No device linked");
  await sam.getByRole("button", { name: "Link a demo device to Sam" }).click();
  await expect(sam).toContainText("Device linked");
  await sam.getByRole("button", { name: "Edit Sam's profile" }).click();
  await page.getByLabel("Age").fill("13");
  await page.getByRole("button", { name: "Save profile" }).click();
  await expect(sam).toContainText("13 years");
  await sam.getByRole("button", { name: "Remove Sam's profile" }).click();
  await page.getByRole("dialog").getByRole("button", { name: "Remove profile" }).click();
  await expect(sam).toHaveCount(0);
});

test("an unlinked child has no records anywhere", async ({ page }) => {
  await page.goto("/profiles");
  for (const name of ["Alex", "Emma"]) {
    await page.getByRole("button", { name: `Unlink ${name}'s device` }).click();
    await page.getByRole("dialog").getByRole("button", { name: "Unlink device" }).click();
    await expect(page.getByRole("region", { name: `${name}'s profile` })).toContainText("No device linked");
  }
  await page.getByRole("link", { name: "Safety Notifications" }).click();
  await expect(page.getByText("No linked device")).toBeVisible();
});

test("privacy settings change what the alerts show", async ({ page }) => {
  await page.goto("/settings");
  await expect(page.getByText("no sign-in or password")).toBeVisible();
  await page.getByRole("switch", { name: "Hide sensitive details" }).click();
  await page.getByRole("switch", { name: "Show the alert count in the menu" }).click();
  await page.getByRole("button", { name: "Save settings" }).click();
  await expect(page.getByText("Settings saved until you reload the page.")).toBeVisible();
  await page.getByRole("link", { name: "Safety Notifications", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Urgent safety concern" })).toHaveCount(2);
  await expect(page.getByText(/self-harm/i)).toHaveCount(0);
  await expect(page.getByText("Session summary:")).toHaveCount(0);
});
