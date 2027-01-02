import { expect, test, type Page } from "@playwright/test";

const WIDTHS = [320, 360, 375, 768, 820, 900, 1024, 1060, 1140, 1180, 1220, 1280, 1536];

/** Child names that are cut off, and content that crosses the inner edge of its card. */
const layoutProblems = (page: Page) => page.evaluate(() => {
  const problems: string[] = [];
  for (const name of document.querySelectorAll<HTMLElement>("main button .truncate")) {
    const text = document.createRange();
    text.selectNodeContents(name);
    const needed = text.getBoundingClientRect().width;
    if (!name.clientWidth || needed > name.clientWidth + 1) problems.push(`name "${name.textContent}" has ${name.clientWidth}px of ${Math.round(needed)}px`);
  }
  for (const card of document.querySelectorAll("main section")) {
    const edge = card.getBoundingClientRect();
    const style = getComputedStyle(card);
    const left = edge.left + parseFloat(style.paddingLeft);
    const right = edge.right - parseFloat(style.paddingRight);
    for (const part of card.querySelectorAll("button, button > *, table, .recharts-responsive-container")) {
      if (part.closest(".sr-only, details:not([open])")) continue;
      const box = part.getBoundingClientRect();
      if (box.width && (box.left < left - 1 || box.right > right + 1)) problems.push(`${part.tagName} "${part.textContent!.slice(0, 25)}" leaves its card`);
    }
  }
  if (document.documentElement.scrollWidth > document.documentElement.clientWidth) problems.push("the page scrolls sideways");
  return problems;
});

for (const width of WIDTHS) {
  test(`names are readable and charts stay inside their cards at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    await page.goto("/");
    for (const name of ["Alex", "Emma"]) await expect(page.getByRole("main").getByRole("button", { name }).getByText(name, { exact: true })).toBeVisible();
    await expect(page.getByRole("row", { name: "Calm 43% (6)" })).toBeVisible();
    await expect.poll(() => layoutProblems(page)).toEqual([]);
    await page.goto("/emotional-wellbeing");
    await expect(page.getByRole("row", { name: "Calm 43% (6)" })).toBeVisible();
    await expect.poll(() => layoutProblems(page)).toEqual([]);
  });
}

test("names stay readable after a third child is added", async ({ page }) => {
  await page.goto("/profiles");
  await page.getByRole("button", { name: "Add child" }).click();
  await page.getByLabel("Name").fill("Grace");
  await page.getByLabel("Age").fill("10");
  await page.getByRole("button", { name: "Save profile" }).click();
  await expect(page.getByRole("region", { name: "Grace's profile" })).toBeVisible();
  await page.getByRole("link", { name: "Overview" }).click();
  await expect(page.getByRole("button", { name: /Grace 10 years View wellbeing$/ })).toBeVisible();
  for (const width of WIDTHS) {
    await page.setViewportSize({ width, height: 900 });
    await expect.poll(() => layoutProblems(page), `at ${width}px`).toEqual([]);
  }
});
