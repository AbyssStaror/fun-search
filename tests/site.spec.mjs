import { expect, test } from "@playwright/test";

const publishedDayNumbers = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 19, 21];
const publishedDays = publishedDayNumbers.length;
const totalDays = 36;

test("home preview uses live BM25 and lists all seven modules", async ({ page }) => {
  await page.goto("./");
  await expect(page.getByRole("heading", { level: 1 })).toContainText("动手学搜索");
  await expect(page.locator(".fs-module-card")).toHaveCount(7);
  const results = page.getByRole("list", { name: "搜索结果" });
  await expect(results.getByRole("listitem").first()).toContainText("杭州西湖湖景酒店");
  await page.getByRole("button", { name: "杭州 门票" }).click();
  await expect(results.getByRole("listitem").first()).toContainText("杭州灵隐寺门票");
  await page.getByRole("button", { name: "亲子 酒店" }).click();
  await expect(results.getByRole("listitem").first()).toContainText("苏州太湖亲子酒店");
});

test("progress survives reload and other tabs, and pending lessons are labelled", async ({ page, context }) => {
  await page.goto("./");
  await page.getByRole("link", { name: "从 Day 1 开始" }).click();
  const complete = page.getByRole("checkbox", { name: "标为已完成" });
  await complete.check();
  await expect(page.getByRole("status")).toContainText("已保存");
  await page.reload();
  await expect(complete).toBeChecked();
  await page.locator(".md-footer__link--next").click();
  await expect(page.getByRole("heading", { level: 1 })).toContainText("Day 2");
  await page.locator(".md-footer__link--prev").click();
  await expect(complete).toBeChecked();

  await page.goto("./");
  await expect(page.locator("[data-progress-count]")).toHaveText("1 / " + publishedDays + " 节");
  await expect(page.getByRole("link", { name: "继续 Day 2" })).toHaveAttribute("href", /day-02\/$/);
  await page.goto("course/");
  await expect(page.locator(".fs-directory-group li")).toHaveCount(totalDays);
  await expect(page.locator("[data-lesson-state='1']")).toBeVisible();
  await expect(page.getByText("待更新", { exact: true })).toHaveCount(totalDays - publishedDays);
  await page.getByRole("link", { name: /Day 17 Cross-Encoder/ }).click();
  await expect(page.locator(".admonition-title")).toHaveText("待更新");
  await expect(page.getByRole("checkbox", { name: "标为已完成" })).toHaveCount(0);
  await page.goto("course/day-01/");
  await complete.uncheck();
  await page.goto("./");
  await expect(page.locator("[data-progress-count]")).toHaveText("0 / " + publishedDays + " 节");

  const lessonInAnotherTab = await context.newPage();
  await lessonInAnotherTab.goto("course/day-02/");
  await lessonInAnotherTab.getByRole("checkbox", { name: "标为已完成" }).check();
  await expect(page.locator("[data-progress-count]")).toHaveText("1 / " + publishedDays + " 节");
});

test("Chinese search finds a lesson from the Pages subpath", async ({ page }) => {
  await page.goto("./");
  const search = page.locator("input[data-md-component='search-query']");
  await search.fill("倒排索引");
  const result = page.locator(".md-search-result__link").filter({ hasText: "Day 1 · 倒排索引" }).first();
  await expect(result).toBeVisible();
  await result.click();
  await expect(page.getByRole("heading", { level: 1 })).toContainText("倒排索引");
});

test("quiz reveals the explanation and Material copies Python code", async ({ page, context }) => {
  await context.grantPermissions(["clipboard-read", "clipboard-write"]);
  await page.goto("course/day-01/");
  const quiz = page.locator("details.question").first();
  await expect(quiz).not.toHaveAttribute("open", "");
  await quiz.locator("summary").click();
  await expect(quiz).toHaveAttribute("open", "");
  await expect(quiz).toContainText("共两条 posting");
  const code = page.locator(".highlight").filter({ hasText: "from collections import Counter" });
  await code.hover();
  await code.getByRole("button", { name: "复制", exact: true }).click();
  await expect.poll(() => page.evaluate(() => navigator.clipboard.readText())).toContain("from collections import Counter");
});

test("both lexical experiments recalculate scores from user input", async ({ page }) => {
  await page.goto("labs/");
  const tfidf = page.getByRole("region", { name: "TF-IDF", exact: true });
  await expect(tfidf.locator("tbody tr").first()).toContainText("4.269");
  await tfidf.getByRole("textbox", { name: "查询词" }).fill("亲子酒店");
  await tfidf.getByRole("button", { name: "计算 TF-IDF" }).click();
  await expect(tfidf.locator("tbody tr").first()).toContainText("T03");
  await tfidf.getByRole("button", { name: "库外查询" }).click();
  await expect(tfidf.getByRole("status")).toContainText("未知词项");
  await expect(tfidf.locator("tbody td.fs-score")).toHaveText(["0.000", "0.000", "0.000"]);
  await tfidf.getByRole("textbox", { name: "查询词" }).fill("");
  await tfidf.getByRole("button", { name: "计算 TF-IDF" }).click();
  await expect(tfidf.locator("tbody tr")).toHaveCount(0);

  const bm25 = page.getByRole("region", { name: "BM25", exact: true });
  await expect(bm25.locator("tbody tr").first()).toContainText("1.587");
  const b = bm25.getByRole("slider", { name: "b 长度归一化" });
  await b.press("Home");
  await expect(b).toHaveValue("0");
  await expect(bm25.locator("tbody td.fs-score").nth(1)).toHaveText("0.470");
  await bm25.getByRole("button", { name: "只看「酒店」" }).click();
  await bm25.getByRole("slider", { name: "k₁ 词频饱和" }).press("Home");
  await expect(bm25.locator("tbody td.fs-score")).toHaveText(["0.470", "0.470", "0.000"]);
});

test("cosine experiment moves vectors and handles limiting cases", async ({ page }) => {
  await page.goto("labs/#cosine");
  const lab = page.getByRole("region", { name: "向量余弦相似度", exact: true });
  const result = lab.getByRole("status").first();
  await expect(result).toContainText("0.960");
  await lab.getByRole("button", { name: "正交" }).click();
  await expect(result).toContainText("90.0°");
  await expect(lab.locator("[data-vector-comparison]")).toHaveAttribute("y2", "30");
  await lab.getByRole("button", { name: "反向" }).click();
  await expect(result).toContainText("-1.000");
  await lab.getByRole("button", { name: "零向量" }).click();
  await expect(result).toContainText("未定义");
  await lab.getByRole("button", { name: "同向" }).click();
  await expect(result).toContainText("1.000");
});

for (const day of publishedDayNumbers) {
  test("MathJax renders every formula on Day " + day, async ({ page }) => {
    await page.goto("course/day-" + String(day).padStart(2, "0") + "/");
    await expect(page.locator(".arithmatex mjx-container").first()).toBeVisible();
    await expect(page.locator(".arithmatex:not(:has(mjx-container))")).toHaveCount(0);
    await expect(page.locator("mjx-merror")).toHaveCount(0);
  });
}

test("Day 9 and its supplement are linked and render the imported material", async ({ page }) => {
  await page.goto("course/");
  const directory = page.locator(".fs-directory-group");
  await expect(directory.getByRole("link", { name: /Day 9\.1 Softmax/ })).toHaveAttribute("href", /day-09-1\/$/);
  await directory.getByRole("link", { name: /Day 9 双塔训练样本与 InfoNCE/ }).click();
  await expect(page.getByRole("heading", { level: 1 })).toContainText("Day 9：双塔模型的训练样本与 Loss");
  await expect(page.locator(".fs-diagram svg")).toHaveCount(3);
  await expect(page.locator(".fs-diagram svg").filter({ hasText: "BPR Loss" })).toBeVisible();
  await expect(page.locator(".md-content article")).not.toContainText("genui");
  await expect(page.getByRole("checkbox", { name: "标为已完成" })).toHaveCount(1);

  await page.locator(".md-footer__link--next").click();
  await expect(page.getByRole("heading", { level: 1 })).toContainText("Day 9.1");
  await expect(page.getByRole("heading", { name: /手写 Forward \+ Backward/ })).toBeVisible();
  await expect(page.locator(".arithmatex mjx-container").first()).toBeVisible();
  await expect(page.locator(".arithmatex:not(:has(mjx-container))")).toHaveCount(0);
  await expect(page.locator("mjx-merror")).toHaveCount(0);
  await expect(page.getByRole("checkbox", { name: "标为已完成" })).toHaveCount(0);
  await expect(page.locator(".md-footer__link--prev")).toHaveAttribute("href", /day-09\/$/);
  await expect(page.locator(".md-footer__link--next")).toHaveAttribute("href", /day-10\/$/);
});

test("Day 10 links to its LogQ supplement and the optional reading expands", async ({ page }) => {
  await page.goto("course/");
  const directory = page.locator(".fs-directory-group");
  await expect(directory.getByRole("link", { name: /Day 10\.1 LogQ Correction/ })).toHaveAttribute("href", /day-10-1\/$/);
  await directory.getByRole("link", { name: /Day 10 负采样/ }).click();
  await expect(page.getByRole("heading", { level: 1 })).toContainText("Day 10：双塔模型的负样本策略");
  await expect(page.locator(".fs-diagram svg")).toContainText("实际正样本");
  await expect(page.locator(".md-content article")).not.toContainText(/\uE200/);
  await expect(page.getByRole("checkbox", { name: "标为已完成" })).toHaveCount(1);

  await page.locator(".md-footer__link--next").click();
  await expect(page.getByRole("heading", { level: 1 })).toContainText("Day 10.1");
  await expect(page.getByRole("heading", { name: /手算一次/ })).toBeVisible();
  await expect(page.getByRole("link", { name: /Yi 等，RecSys 2019/ }).first()).toHaveAttribute(
    "href", "https://storage.googleapis.com/gweb-research2023-media/pubtools/5716.pdf"
  );
  const paper = page.locator("details").filter({ has: page.locator("summary", { hasText: "展开论文进阶" }) });
  const experiment = page.locator("details").filter({ has: page.locator("summary", { hasText: "展开实验设计" }) });
  for (const section of [paper, experiment]) {
    await expect(section).not.toHaveAttribute("open", "");
    await section.locator("summary").click();
    await expect(section).toHaveAttribute("open", "");
  }
  await expect(paper.getByRole("heading", { name: /正样本和负样本的采样机制不同/ })).toBeVisible();
  await expect(paper.getByRole("link", { name: /Khrylchenko 等，RecSys 2025/ }).first()).toHaveAttribute(
    "href", "https://arxiv.org/html/2507.09331v1"
  );
  await expect(experiment.getByText("示意实验维度，不代表实际实验结果。", { exact: true })).toBeVisible();
  await expect(experiment.getByText("长尾商品（Recall@50）", { exact: true })).toBeVisible();
  await expect(page.locator(".md-content article")).not.toContainText(/\uE200/);
  await expect(page.locator(".arithmatex mjx-container").first()).toBeVisible();
  await expect(page.locator(".arithmatex:not(:has(mjx-container))")).toHaveCount(0);
  await expect(page.locator("mjx-merror")).toHaveCount(0);
  await expect(page.getByRole("checkbox", { name: "标为已完成" })).toHaveCount(0);
  await expect(page.locator(".md-footer__link--prev")).toHaveAttribute("href", /day-10\/$/);
  await expect(page.locator(".md-footer__link--next")).toHaveAttribute("href", /day-11\/$/);
});

test("the vector index supplements appear in order before hybrid retrieval", async ({ page }) => {
  await page.goto("course/");
  const directory = page.locator(".fs-directory-group");
  await expect(directory.getByRole("link", { name: /Day 12\.5 向量索引/ })).toHaveAttribute("href", /day-12-5\/$/);
  await expect(directory.getByRole("link", { name: /Day 12\.6 IVF-PQ/ })).toHaveAttribute("href", /day-12-6\/$/);
  await directory.getByRole("link", { name: /Day 12 HNSW/ }).click();
  await expect(page.locator(".fs-diagram svg")).toContainText("底层探索多个候选");

  for (const [day, previous] of [["12.5", "12"], ["12.6", "12-5"]]) {
    await page.locator(".md-footer__link--next").click();
    await expect(page.getByRole("heading", { level: 1 })).toContainText("Day " + day);
    await expect(page.locator(".md-footer__link--prev")).toHaveAttribute("href", new RegExp("day-" + previous + "/$"));
    await expect(page.locator(".arithmatex mjx-container").first()).toBeVisible();
    await expect(page.locator(".arithmatex:not(:has(mjx-container))")).toHaveCount(0);
    await expect(page.locator("mjx-merror")).toHaveCount(0);
    await expect(page.locator(".fs-diagram svg")).toBeVisible();
    await expect(page.getByRole("checkbox", { name: "标为已完成" })).toHaveCount(0);
  }

  await page.locator(".md-footer__link--next").click();
  await expect(page.getByRole("heading", { level: 1 })).toContainText("混合召回");
  await expect(page.getByRole("cell", { name: "0.2485", exact: true })).toBeVisible();
  await page.locator("details.question summary").last().click();
  await expect(page.locator("details.question[open]")).toContainText("让 P3 排得更靠前");
  await expect(page.locator(".md-footer__link--prev")).toHaveAttribute("href", /day-12-6\/$/);
  await expect(page.locator(".md-footer__link--next")).toHaveAttribute("href", /day-14\/$/);
});

test("the evaluation and ranking lessons lead to the attribution supplement", async ({ page }) => {
  await page.goto("course/");
  const directory = page.locator(".fs-directory-group");
  await expect(directory.getByRole("link", { name: /Day 15\.5 排序监督信号/ })).toHaveAttribute("href", /day-15-5\/$/);

  await directory.getByRole("link", { name: /Day 14 召回与排序评估/ }).click();
  await expect(page.getByRole("heading", { level: 1 })).toContainText("搜索召回评估体系");
  await expect(page.locator(".md-content article")).toContainText("0.714");
  await page.locator("details.question summary").first().click();
  await expect(page.locator("details.question[open]").first()).toContainText("Leave-Last-One-Out");

  await page.locator(".md-footer__link--next").click();
  await expect(page.getByRole("heading", { level: 1 })).toContainText("Learning to Rank");
  const cascade = page.locator("details.note").filter({ hasText: "展开模型选择与级联" });
  await expect(cascade).not.toHaveAttribute("open", "");
  await cascade.locator("summary").click();
  await expect(cascade).toHaveAttribute("open", "");
  await expect(page.getByRole("link", { name: "XGBoost 排序教程" }).first()).toHaveAttribute(
    "href", "https://xgboost.readthedocs.io/en/stable/tutorials/learning_to_rank.html"
  );
  await expect(page.locator(".md-content article")).not.toContainText(/\uE200/);

  await page.locator(".md-footer__link--next").click();
  await expect(page.getByRole("heading", { level: 1 })).toContainText("Day 15.5 — 排序监督信号与订单归因工程");
  await expect(page.locator(".arithmatex mjx-container").first()).toBeVisible();
  await expect(page.locator(".arithmatex:not(:has(mjx-container))")).toHaveCount(0);
  await expect(page.locator("mjx-merror")).toHaveCount(0);
  const flows = page.locator("#attribution-flows");
  const direct = flows.getByRole("figure", { name: "强归因 · 直接行为链归因" });
  await expect(direct.getByRole("listitem")).toHaveText(["曝光", "点击", "购买"]);
  await expect(direct).toContainText("同一条行为链");
  const indirect = flows.getByRole("figure", { name: "弱归因 · 间接关联归因" });
  await expect(indirect.getByRole("listitem")).toHaveCount(3);
  await expect(indirect.getByRole("listitem").nth(1)).toContainText("同用户、同商品");
  await expect(indirect.getByRole("listitem").nth(1)).toContainText("订单在窗口内");
  await expect(page.locator('.fs-diagram svg[viewBox="0 0 80 12"]')).toHaveCount(0);
  await expect(page.locator(".fs-diagram svg").filter({ hasText: "窗口未结束" })).toBeVisible();
  await expect(page.locator(".fs-diagram svg").filter({ hasText: "Feature Window" })).toBeVisible();
  await expect(page.getByRole("heading", { name: /今日可选思考题/ })).toBeVisible();
  await expect(page.locator(".md-content article")).not.toContainText("Current selection unavailable.");
  await expect(page.locator(".md-footer__link--prev")).toHaveAttribute("href", /day-15\/$/);
  await expect(page.locator(".md-footer__link--next")).toHaveAttribute("href", /day-16\/$/);
  await expect(page.getByRole("checkbox", { name: "标为已完成" })).toHaveCount(0);

  await page.locator(".md-footer__link--next").click();
  await expect(page.getByRole("heading", { level: 1 })).toContainText("Query-Item 特征工程");
  await expect(page.locator(".md-footer__link--prev")).toHaveAttribute("href", /day-15-5\/$/);
  await expect(page.locator(".md-footer__link--next")).toHaveAttribute("href", /day-17\/$/);
  await expect(page.getByRole("checkbox", { name: "标为已完成" })).toHaveCount(1);
});

test("the attribution window updates candidate rows and the join total", async ({ page }) => {
  await page.goto("course/day-15-5/#attribution-window");
  const lab = page.getByRole("region", { name: /归因窗口模拟器/ });
  await expect(lab.getByRole("radio", { name: "6小时", exact: true })).toBeChecked();
  await expect(lab).toContainText("距下单 2 小时 · 有点击");
  await expect(lab.locator("[data-attribution-result]")).toHaveText(["2 条", "¥798"]);

  for (const [window, count, amount, statuses] of [
    ["1小时", "0 条", "¥0", ["窗口外", "窗口外", "窗口外"]],
    ["3小时", "1 条", "¥399", ["窗口外", "窗口外", "纳入候选"]],
    ["6小时", "2 条", "¥798", ["窗口外", "纳入候选", "纳入候选"]],
    ["24小时", "3 条", "¥1,197", ["纳入候选", "纳入候选", "纳入候选"]],
  ]) {
    await lab.getByRole("radio", { name: window, exact: true }).check();
    await expect(lab.locator("[data-attribution-result]")).toHaveText([count, amount]);
    await expect(lab.locator("[data-attribution-status]")).toHaveText(statuses);
  }
});

test("changing attribution labels recalculates ranking metrics with fixed scores", async ({ page }) => {
  await page.goto("course/day-15-5/#attribution-metrics");
  const lab = page.getByRole("region", { name: /归因口径与离线指标实验/ });
  const scores = lab.locator("[data-model-score]");
  const labels = lab.locator("[data-current-label]");
  const metrics = lab.locator("[data-attribution-result]");
  const strong = lab.getByRole("radio", { name: "仅强归因" });
  await expect(strong).toBeChecked();
  await expect(metrics).toHaveText(["2", "0.6667", "0.6131", "50.0%"]);
  await expect(labels).toHaveText(["1", "0", "0", "1", "0"]);
  await expect(scores).toHaveText(["0.95", "0.80", "0.60", "0.40", "0.20"]);

  await strong.press("ArrowRight");
  await expect(lab.getByRole("radio", { name: "扩展归因" })).toBeChecked();
  await expect(metrics).toHaveText(["3", "0.8333", "0.7654", "66.7%"]);
  await expect(labels).toHaveText(["1", "1", "0", "1", "0"]);
  await expect(scores).toHaveText(["0.95", "0.80", "0.60", "0.40", "0.20"]);

  await strong.check();
  await expect(metrics).toHaveText(["2", "0.6667", "0.6131", "50.0%"]);
});

test("feature engineering compares recall channels and recalculates sparse CTR", async ({ page }) => {
  await page.goto("course/day-16/#ctr-smoothing");
  await expect(page.locator(".fs-diagram svg")).toHaveCount(5);
  const scores = page.getByRole("region", { name: "分通道查看召回分数" });
  const channel = scores.getByRole("combobox", { name: "召回通道" });
  const scoreRows = scores.getByRole("listitem");
  await expect(scoreRows.first()).toContainText("18.6");
  await channel.selectOption("3");
  await expect(scoreRows.first()).toContainText("0.032");
  await expect(scoreRows.nth(1)).toContainText("0.031");

  const smoothing = page.getByRole("region", { name: /CTR 贝叶斯平滑模拟器/ });
  const raw = smoothing.locator("[data-ctr-raw]");
  const estimated = smoothing.locator("[data-ctr-smoothed]");
  const impressions = smoothing.getByRole("spinbutton", { name: "历史曝光数" });
  const clicks = smoothing.getByRole("spinbutton", { name: "历史点击数" });
  await expect(estimated).toHaveText("8.91%");
  await impressions.fill("10");
  await clicks.fill("2");
  await expect(raw).toHaveText("20.00%");
  await expect(estimated).toHaveText("9.09%");
  await smoothing.getByRole("slider", { name: "先验强度 m" }).press("Home");
  await expect(estimated).toHaveText("20.00%");
  await impressions.fill("0");
  await expect(clicks).toHaveValue("0");
  await expect(raw).toHaveText("—");
  await expect(estimated).toHaveText("—");
  await smoothing.getByRole("button", { name: "重置参数" }).click();
  await expect(estimated).toHaveText("8.91%");

  const quiz = page.locator("details.question").filter({ hasText: "原始 CTR 和平滑 CTR 各是多少" });
  await quiz.locator("summary").click();
  await expect(quiz).toHaveAttribute("open", "");
  await expect(quiz).toContainText("9.09");
});

test("Mermaid renders and the theme persists", async ({ page }) => {
  await page.goto("course/day-01/");
  await expect(page.locator(".fs-diagram svg")).toBeVisible();
  await expect(page.locator(".travel-diagram")).toBeHidden();
  await page.locator('label[title="切换到深色模式"]').click();
  await expect(page.locator("body")).toHaveAttribute("data-md-color-scheme", "slate");
  await expect(page.locator(".fs-diagram svg")).toBeVisible();
  await page.goto("project/");
  await expect(page.locator("body")).toHaveAttribute("data-md-color-scheme", "slate");
  await expect(page.locator(".fs-diagram svg")).toContainText("合成商品目录");
});

test("the ranking phase ends after the personalization lesson", async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 844 });
  await page.goto("course/");
  const ranking = page.getByRole("region", { name: "排序与评估" });
  await ranking.getByRole("link", { name: /Day 18 搜索重排与多目标优化/ }).click();
  await expect(page.getByRole("heading", { level: 1 })).toContainText("搜索重排与多目标优化");
  await expect(page.locator("article .arithmatex mjx-container").first()).toBeVisible();
  const quiz = page.locator("details.question").first();
  await quiz.locator("summary").click();
  await expect(quiz).toHaveAttribute("open", "");
  await expect(quiz).toContainText("0.94");
  await page.locator(".md-footer__link--next").click();
  await expect(page.getByRole("heading", { level: 1 })).toContainText("个性化搜索");
  await expect(page.locator("#ranking-wrap-up")).toBeVisible();
  await expect(page.locator(".md-footer__link--prev")).toHaveAttribute("href", /day-18\/$/);
  await page.locator(".md-footer__link--next").click();
  await expect(page.getByRole("heading", { level: 1 })).toContainText("从传统搜索到 LLM 搜索");
  await page.goto("course/");
  await expect(ranking.getByRole("link", { name: /Day 20 / })).toHaveCount(0);
  await expect(page.getByRole("region", { name: "LLM 搜索" }).getByRole("link", { name: /Day 20 / })).toBeVisible();
});

test("LLM slot filling applies budget and hard or soft service constraints", async ({ page }) => {
  await page.goto("course/day-21/#slot-retrieval");
  await expect(page.getByRole("heading", { level: 1 })).toContainText("Day 21");
  const lab = page.getByRole("region", { name: /业务召回模拟器/ });
  const candidates = lab.locator("[data-slot-result='candidates']");
  const budget = lab.getByRole("slider", { name: "最高预算（元）" });
  await expect(budget).toBeEnabled();
  await expect(candidates).toHaveText("P2 快通门票 → P1 普通门票");
  await budget.press("ArrowLeft");
  await expect(candidates).toHaveText("P1 普通门票");
  await lab.getByRole("radio", { name: "必须有快通" }).check();
  await expect(candidates).toHaveText("没有符合条件的商品");
  await budget.press("End");
  await expect(candidates).toHaveText("P2 快通门票 → P3 尊享快通门票");
});

test("LLM slot filling updates latency, cache misses, and the published lesson", async ({ page }) => {
  await page.goto("course/day-21/#slot-latency");
  const latency = page.getByRole("region", { name: /LLM 抽槽延迟计算器/ });
  await expect(latency.locator("[data-slot-result='total']")).toHaveText("550 ms");
  const length = latency.getByRole("slider", { name: /JSON 输出长度/ });
  await expect(length).toBeEnabled();
  await length.press("End");
  await expect(latency.locator("[data-slot-result='total']")).toHaveText("950 ms");
  await latency.getByRole("slider", { name: /解码速度/ }).press("End");
  await expect(latency.locator("[data-slot-result='total']")).toHaveText("350 ms");

  const cache = page.getByRole("region", { name: /Query 抽槽缓存收益模拟/ });
  const rate = cache.getByRole("slider", { name: /缓存命中率/ });
  await expect(cache.locator("[data-slot-result='average']")).toHaveText("61.6 ms");
  await expect(cache.locator("[data-slot-result='llm-qps']")).toHaveText("200");
  await rate.press("Home");
  await expect(cache.locator("[data-slot-result='average']")).toHaveText("300.0 ms");
  await expect(cache.locator("[data-slot-result='llm-qps']")).toHaveText("1000");
  await rate.press("End");
  await expect(cache.locator("[data-slot-result='average']")).toHaveText("2.0 ms");
  await expect(cache.locator("[data-slot-result='llm-qps']")).toHaveText("0");

  await expect(page.locator(".fs-diagram svg").filter({ hasText: "全部槽位正确的概率" })).toBeVisible();
  await expect(page.locator(".md-content article")).not.toContainText("当前值不可用。");
  await expect(page.locator(".md-footer__link--prev")).toHaveAttribute("href", /day-20\/$/);
  await expect(page.locator(".md-footer__link--next")).toHaveAttribute("href", /day-21-5\/$/);
  const quiz = page.locator("details.question");
  await quiz.locator("summary").click();
  await expect(quiz).toHaveAttribute("open", "");
  await expect(quiz).toContainText("68");
});

test("Day 21 shows the original slot-filling concepts as readable figures", async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 844 });
  await page.goto("course/day-21/#slot-model-comparison");

  const comparison = page.locator("#slot-model-comparison");
  await expect(comparison.getByRole("heading", { name: "BERT-CRF" })).toBeVisible();
  await expect(comparison.getByText("I-POI", { exact: true })).toBeVisible();
  await expect(comparison.getByRole("heading", { name: "LLM", exact: true })).toBeVisible();
  await expect(comparison.getByText("attraction_ticket", { exact: true })).toBeVisible();

  const intent = page.locator("#slot-travel-intent");
  await expect(intent.getByRole("row", { name: /酒店接送/ })).toContainText("软偏好");
  await expect(intent.getByRole("row", { name: /总价1000以内/ })).toContainText("硬约束");

  const decoding = page.locator("#slot-constrained-decoding");
  await expect(decoding.getByRole("row", { name: /"ticket"/ })).toContainText("40%");
  await expect(decoding.getByRole("row", { name: /"flight"/ })).toContainText("0% · 已屏蔽");

  const linking = page.locator("#slot-entity-linking svg");
  await expect(linking).toContainText("poi_text = 魔都迪士尼");
  await expect(linking).toContainText("上海迪士尼乐园 0.98");
  await expect(linking).toContainText("POI_001");

  const timeline = page.locator("#slot-parallel-timeline");
  await expect(timeline.getByRole("img", { name: /总计 400 ms.*总计 330 ms/ })).toBeVisible();
  const tracks = await timeline.locator(".fs-slot-time-track").evaluateAll(rows => rows.map(row => {
    const { x, width } = row.getBoundingClientRect();
    return [...row.children].map(child => {
      const bar = child.getBoundingClientRect();
      return [(bar.x - x) / width, bar.width / width];
    });
  }));
  expect(tracks[1][0][1]).toBeCloseTo(.75);
  expect(tracks[2][0][0]).toBeCloseTo(0);
  expect(tracks[2][0][1]).toBeCloseTo(.25);
  expect(tracks[1][1][0]).toBeCloseTo(.75);
  expect(tracks[1][1][1]).toBeCloseTo(.075);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(360);
});

test("the Elasticsearch supplement replays index publication and rollback", async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 844 });
  await page.goto("course/");
  await page.locator(".fs-directory-group").getByRole("link", { name: /Day 21\.5 Elasticsearch 索引构建/ }).click();
  await expect(page.getByRole("heading", { level: 1 })).toContainText("Day 21.5");
  await expect(page.locator(".md-footer__link--prev")).toHaveAttribute("href", /day-21\/$/);
  await expect(page.locator(".md-footer__link--next")).toHaveAttribute("href", /day-22\/$/);
  await expect(page.locator(".fs-diagram svg")).toContainText("固定读别名");
  await expect(page.locator(".arithmatex mjx-container").first()).toBeVisible();

  const lab = page.getByRole("region", { name: "索引别名切换模拟器" });
  for (const [label, stage, candidates] of [
    ["导入中", "building", ["v1", "P1、P2"]],
    ["验收通过", "ready", ["v1", "P1、P2"]],
    ["切换后", "switched", ["v2", "P2、P1、P4"]],
    ["回滚后", "rollback", ["v1", "P1、P2"]],
  ]) {
    await lab.getByRole("radio", { name: label, exact: true }).check();
    const active = lab.locator("[data-es-stage]:visible");
    await expect(active).toHaveAttribute("data-es-stage", stage);
    await expect(active.locator("dd")).toHaveText(candidates);
  }

  const consolePractice = page.locator("details.example");
  await consolePractice.locator("summary").click();
  await expect(consolePractice).toHaveAttribute("open", "");
  await expect(consolePractice).toContainText("must_exist");
  await expect(page.getByRole("checkbox", { name: "标为已完成" })).toHaveCount(0);
});

test("mobile pages fit the viewport", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  for (const path of ["./", "course/", "course/day-04/", "course/day-09/", "course/day-09-1/",
    "course/day-10/", "course/day-10-1/", "course/day-11/", "course/day-12/", "course/day-12-5/",
    "course/day-12-6/", "course/day-13/", "course/day-14/", "course/day-15/", "course/day-15-5/",
    "course/day-16/", "course/day-18/", "course/day-19/", "course/day-21/", "course/day-21-5/", "labs/"]) {
    await page.goto(path);
    await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  }
});
