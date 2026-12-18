import { expect, test } from "@playwright/test";

test("Day 15.5 snapshot SQL and ablation examples expand on mobile", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("course/day-15-5/");
  const article = page.locator(".md-content article");
  await article.getByRole("link", { name: "日批 SQL 与快照回放" }).click();
  await expect(page).toHaveURL(/#ut-replay$/);
  for (const [title, text] of [
    ["第一步 · 构建", "available_at < :freeze_at"],
    ["第二步 · 曝光", "b.published_at <= e.scored_at"],
    ["验收题", "迟到"],
    ["Python 复算", "0.8333 1.0000"],
    ["面试追问", "重新训练"],
  ]) {
    const panel = article.locator("details").filter({ has: page.locator("summary", { hasText: title }) });
    await panel.locator("summary").click();
    await expect(panel).toHaveAttribute("open", "");
    await expect(panel).toContainText(text);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  }
  await expect(article.getByRole("table").filter({ hasText: "0.9007" })).toContainText("0.9052");
});

test("rolling orders become labels and then history without leaking other items", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("course/day-15-5/#rolling-sample");
  const lab = page.getByRole("region", { name: /滚动训练样本模拟器/ });
  const metrics = lab.locator("[data-attribution-result]");
  const o3 = lab.locator('[data-day="16"] [data-role]');
  const leak = lab.getByRole("checkbox");
  for (const [day, role, values] of [
    [15, "未来", ["2 单", "¥300", "0"]],
    [16, "标签 Y", ["2 单", "¥300", "1"]],
    [17, "历史 X", ["3 单", "¥699", "0"]],
    [18, "历史 X", ["3 单", "¥699", "0"]],
  ]) {
    await lab.getByRole("radio", { name: day + " 日" }).check();
    await expect(metrics).toHaveText(values);
    await expect(o3).toHaveText(role);
  }
  await leak.check();
  await expect(metrics).toHaveText(["4 单", "¥998", "0"]);
  await expect(lab.getByRole("status")).toContainText("多算了 ¥299");
  await lab.getByRole("radio", { name: "16 日" }).check();
  await expect(metrics).toHaveText(["3 单", "¥699", "1"]);
  await expect(o3).toHaveText("穿越 · X 和 Y");
  await leak.uncheck();
  await expect(metrics).toHaveText(["2 单", "¥300", "1"]);
  await page.getByRole("link", { name: "搜索词下的转化统计" }).click();
  await expect(page).toHaveURL(/day-16\/#feature-sources$/);
  await expect(page.locator("#query-history")).toBeVisible();
  await page.locator("details").filter({ hasText: "100 次转化曝光" }).locator("summary").click();
  await expect(page.getByText(/正样本行数会大于独立订单数/)).toBeVisible();
  await page.getByRole("link", { name: "Day 15.5 的同日规则" }).click();
  await expect(page).toHaveURL(/day-15-5\/#sample-sql$/);
});
