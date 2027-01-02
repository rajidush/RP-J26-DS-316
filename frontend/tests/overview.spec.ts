import { expect, test } from "@playwright/test";

const pickChild = async (page: import("@playwright/test").Page, name: string) => {
  await page.getByRole("combobox", { name: "Select child" }).click();
  await page.getByRole("option", { name }).click();
};

test("summary values match the demo records", async ({ page }) => {
  await page.goto("/");
  const main = page.getByRole("main");
  await expect(main.getByRole("link", { name: /2 Urgent Alerts/ })).toBeVisible();
  await expect(main.getByRole("link", { name: /14 Sessions 3 escalated/ })).toBeVisible();
  await expect(main.getByRole("button", { name: /Alex 11 years View wellbeing$/ })).toBeVisible();
  await expect(main.getByRole("button", { name: /Emma 9 years View wellbeing$/ })).toBeVisible();
  await expect(main.getByRole("region", { name: "Your Children (2)" })).toContainText("Device monitoring is not currently connected.");
  await expect(main).not.toContainText(/device linked|linked device/i);
  await expect(main.getByRole("row", { name: "Calm 43% (6)" })).toBeVisible();
  await expect(main.getByText("not a medical or psychological diagnosis")).toBeVisible();
});

test("the child selector filters values and is kept between pages", async ({ page }) => {
  await page.goto("/");
  await pickChild(page, "Emma");
  await expect(page.getByRole("link", { name: /1 Urgent Alert / })).toBeVisible();
  await expect(page.getByRole("button", { name: /Alex/ })).toHaveCount(0);
  await page.getByRole("link", { name: "Behavioral Anomaly" }).click();
  await expect(page.getByRole("combobox", { name: "Select child" })).toHaveText("Emma");
  await expect(page.getByRole("heading", { name: "Daily Results: Emma" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Daily Results: Alex" })).toHaveCount(0);
});

test("the date range changes the records and rejects invalid dates", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: /Date range/ }).click();
  await page.getByLabel("From").fill("2026-12-28");
  await page.getByLabel("To").fill("2026-12-20");
  await expect(page.getByRole("button", { name: "Apply dates" })).toBeDisabled();
  await page.getByRole("button", { name: "Last 28 days" }).click();
  await expect(page.getByRole("button", { name: "Date range: 1 – 28 Dec 2026" })).toBeVisible();
  await expect(page.getByRole("main").getByRole("link", { name: /39 Sessions/ })).toBeVisible();
});

test("cards open the matching page", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("link", { name: /2 Urgent Alerts/ }).click();
  await expect(page).toHaveURL("/notifications");
  await page.goto("/");
  await page.getByRole("button", { name: /Alex/ }).click();
  await expect(page).toHaveURL("/emotional-wellbeing");
  await expect(page.getByRole("combobox", { name: "Select child" })).toHaveText("Alex");
});

test("recent notifications show both urgent alerts and still link to the full list", async ({ page }) => {
  await page.goto("/");
  const recent = page.getByRole("region", { name: "Recent Safety Notifications" });
  await expect(recent.getByRole("listitem")).toHaveText([/Alex · 28 Dec 2026/, /Emma · 25 Dec 2026/]);
  await recent.getByRole("link", { name: "View All" }).click();
  await expect(page).toHaveURL("/notifications");
  await expect(page.getByRole("region", { name: "Behavior Observations" })).toContainText("Emma · 23 Dec 2026");
});
