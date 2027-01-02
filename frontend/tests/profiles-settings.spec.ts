import { expect, test } from "@playwright/test";

test("profiles can be added, edited and removed", async ({ page }) => {
  await page.goto("/profiles");
  await page.getByRole("button", { name: "Add child" }).click();
  await page.getByLabel("Name").fill("Sam");
  await page.getByLabel("Age").fill("12");
  await page.getByText("Curly hair").click({ force: true });
  await page.getByRole("button", { name: "Save profile" }).click();
  const sam = page.getByRole("region", { name: "Sam's profile" });
  await expect(sam).toContainText("12 years");
  await expect(page.getByText("3 profiles")).toBeVisible();
  await sam.getByRole("button", { name: "Edit Sam's profile" }).click();
  await page.getByLabel("Age").fill("13");
  await page.getByRole("button", { name: "Save profile" }).click();
  await expect(sam).toContainText("13 years");
  await sam.getByRole("button", { name: "Remove Sam's profile" }).click();
  await page.getByRole("dialog").getByRole("button", { name: "Remove profile" }).click();
  await expect(sam).toHaveCount(0);
  await expect(page.getByText("2 profiles")).toBeVisible();
});

test("child cards show profile details only", async ({ page }) => {
  await page.goto("/profiles");
  const main = page.getByRole("main");
  for (const [name, age] of [["Alex", 11], ["Emma", 9]]) {
    const card = page.getByRole("region", { name: `${name}'s profile` });
    await expect(card.getByRole("heading", { name: String(name) })).toBeVisible();
    await expect(card).toContainText(`${age} years`);
    await expect(card.getByRole("button")).toHaveText(["Edit", "Remove"]);
  }
  await expect(main).not.toContainText(/device|link|laptop|tablet|limit/i);
  await expect(main.getByText("Changes here are for demonstration.")).toBeVisible();
});

test("without monitoring data every page says so and never sends parents to Child Profiles", async ({ page }) => {
  await page.goto("/profiles");
  await page.getByRole("button", { name: "Add child" }).click();
  await page.getByLabel("Name").fill("Sam");
  await page.getByLabel("Age").fill("12");
  await page.getByRole("button", { name: "Save profile" }).click();
  for (const name of ["Alex", "Emma"]) {
    await page.getByRole("button", { name: `Remove ${name}'s profile` }).click();
    await page.getByRole("button", { name: "Remove profile" }).click();
    await expect(page.getByRole("region", { name: `${name}'s profile` })).toHaveCount(0);
  }
  const main = page.getByRole("main");
  for (const name of ["Overview", "Emotional Wellbeing", "Behavioral Anomaly", "Safety Notifications"]) {
    await page.getByRole("navigation", { name: "Main" }).getByRole("link", { name }).click();
    await expect(page.getByRole("heading", { level: 1, name })).toBeVisible();
    await expect(main.getByText("Monitoring data is not available")).toBeVisible();
    await expect(main).toContainText("Device monitoring is not currently connected");
    await expect(main.getByRole("link", { name: "Open Child Profiles" })).toHaveCount(0);
    await expect(main).not.toContainText(/link(ed)? (a )?device|device (is )?linked/i);
  }
});

test("a child without monitoring data is explained beside children with records", async ({ page }) => {
  await page.goto("/profiles");
  await page.getByRole("button", { name: "Add child" }).click();
  await page.getByLabel("Name").fill("Sam");
  await page.getByLabel("Age").fill("12");
  await page.getByRole("button", { name: "Save profile" }).click();
  await expect(page.getByText("3 profiles")).toBeVisible();
  await page.getByRole("link", { name: "Emotional Wellbeing" }).click();
  await expect(page.getByRole("region", { name: "AI Explanation: Sam" })).toContainText("Device monitoring is not currently connected");
  await expect(page.getByRole("region", { name: "AI Explanation: Alex" })).not.toContainText("not currently connected");
});

test("with no profiles at all, parents are sent to add one", async ({ page }) => {
  await page.goto("/profiles");
  for (const name of ["Alex", "Emma"]) {
    await page.getByRole("button", { name: `Remove ${name}'s profile` }).click();
    await page.getByRole("button", { name: "Remove profile" }).click();
    await expect(page.getByRole("region", { name: `${name}'s profile` })).toHaveCount(0);
  }
  await page.getByRole("link", { name: "Safety Notifications" }).click();
  await expect(page.getByText("No child profiles yet")).toBeVisible();
  await page.getByRole("link", { name: "Open Child Profiles" }).click();
  await expect(page).toHaveURL("/profiles");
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
});

test("settings say what is unavailable and that demo choices reset", async ({ page }) => {
  await page.goto("/settings");
  const weekly = page.getByRole("listitem").filter({ hasText: "Weekly summary" });
  await expect(weekly).toContainText("Not available yet");
  await expect(weekly).toContainText("Weekly summaries are not created or sent yet.");
  await expect(page.getByText("Not available yet")).toHaveCount(1);
  await expect(page.getByText("settings are not stored permanently and reset when you reload the page")).toBeVisible();
  await weekly.getByRole("switch", { name: "Weekly summary" }).click();
  await page.getByRole("button", { name: "Save settings" }).click();
  await expect(page.getByText("Settings saved until you reload the page.")).toBeVisible();
  await page.reload();
  await expect(page.getByRole("switch", { name: "Weekly summary" })).not.toBeChecked();
});

test("a second profile with the same name is rejected, but other edits are not", async ({ page }) => {
  await page.goto("/profiles");
  const dialog = page.getByRole("dialog");
  await page.getByRole("button", { name: "Add child" }).click();
  await page.getByLabel("Age").fill("8");
  for (const name of ["Alex", "  aLEX "]) {
    await page.getByLabel("Name").fill(name);
    await page.getByRole("button", { name: "Save profile" }).click();
    await expect(dialog.getByRole("alert")).toContainText("There is already a profile named Alex.");
  }
  await page.getByLabel("Name").fill("   ");
  await page.getByRole("button", { name: "Save profile" }).click();
  await expect(dialog.getByRole("alert")).toHaveText("Enter a name.");
  await dialog.getByRole("button", { name: "Cancel" }).click();
  await expect(page.getByText("2 profiles")).toBeVisible();
  await page.getByRole("button", { name: "Edit Emma's profile" }).click();
  await page.getByLabel("Name").fill("alex");
  await page.getByRole("button", { name: "Save profile" }).click();
  await expect(dialog.getByRole("alert")).toContainText("There is already a profile named Alex.");
  await page.getByLabel("Name").fill("Emma");
  await page.getByLabel("Age").fill("10");
  await page.getByRole("button", { name: "Save profile" }).click();
  await expect(page.getByRole("region", { name: "Emma's profile" })).toContainText("10 years");
});

test("a display name of only spaces is rejected", async ({ page }) => {
  await page.goto("/settings");
  const name = page.getByLabel("Your display name");
  await name.fill("   ");
  await page.getByRole("button", { name: "Save settings" }).click();
  await expect(page.getByRole("alert")).toHaveText("Enter a display name.");
  await expect(name).toBeFocused();
  await expect(name).toHaveAttribute("aria-invalid", "true");
  await expect(page.getByText("Settings saved")).toHaveCount(0);
  await name.fill("  Sam's parent ");
  await expect(page.getByRole("alert")).toHaveCount(0);
  await page.getByRole("button", { name: "Save settings" }).click();
  await expect(page.getByText("Settings saved")).toBeVisible();
  await expect(name).toHaveValue("Sam's parent");
});

test("reloading with unsaved settings asks first", async ({ page }) => {
  await page.goto("/settings");
  await page.getByRole("switch", { name: "Weekly summary" }).click();
  const asked = page.waitForEvent("dialog");
  // The reload never finishes, because the question is answered with "stay".
  void page.evaluate(() => window.location.reload()).catch(() => {});
  const question = await asked;
  expect(question.type()).toBe("beforeunload");
  await question.dismiss();
  await expect(page.getByRole("switch", { name: "Weekly summary" })).toBeChecked();
});
