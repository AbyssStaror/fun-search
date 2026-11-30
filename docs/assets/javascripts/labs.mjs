import { cosine, dot, rankLexical } from "./algorithms.mjs";

function element(name, className, content) {
  const node = document.createElement(name);
  if (className) {
    node.className = className;
  }
  if (content !== undefined) {
    node.textContent = content;
  }
  return node;
}

function renderPreview(panel, catalog, selected) {
  const query = panel.querySelector("[data-preview-query]");
  query.textContent = selected.value;
  panel.querySelectorAll("button").forEach(button => {
    button.setAttribute("aria-pressed", String(button === selected));
  });

  const { rows } = rankLexical(catalog, selected.value, "bm25");
  const matches = rows.filter(row => row.score > 0);
  const list = panel.querySelector("[data-preview-results]");
  list.replaceChildren(...matches.map(({ product, score }, index) => {
    const entry = element("li", "fs-preview-result");
    const rank = element("span", "fs-preview-rank", String(index + 1).padStart(2, "0"));
    rank.setAttribute("aria-hidden", "true");
    const label = element("span", "fs-preview-item");
    label.append(element("strong", "", product.title), element("small", "", product.description));
    const value = element("span", "fs-preview-score", score.toFixed(3));
    value.setAttribute("aria-label", "BM25 得分 " + value.textContent);
    entry.append(rank, label, value);
    return entry;
  }));
  panel.querySelector("[data-preview-count]").textContent = matches.length + " 个结果";
}

function mountRanking(panel, catalog) {
  const form = panel.querySelector("form");
  const query = form.elements.query;
  const summary = panel.querySelector("[data-lab-summary]");
  const table = panel.querySelector("tbody");
  const sliders = [...form.querySelectorAll("input[type=range]")];

  function update() {
    sliders.forEach(input => { input.nextElementSibling.value = Number(input.value).toFixed(2); });
    const params = Object.fromEntries(sliders.map(input => [input.name, Number(input.value)]));
    const { tokens, rows, unknown, average } = rankLexical(catalog, query.value, panel.dataset.rankLab, params);
    if (!tokens.length) {
      summary.textContent = "输入一个查询，查看每个商品的得分。";
      table.replaceChildren();
      return;
    }

    const notes = ["分词 " + tokens.join("、")];
    if (unknown.length) {
      notes.push("未知词项 " + unknown.join("、") + "，不计入得分");
    }
    if (sliders.length) {
      notes.push("平均文档长度 " + average.toFixed(2));
    }
    summary.textContent = notes.join(" · ");
    table.replaceChildren(...rows.map(({ product, score, contributions }) => {
      const row = document.createElement("tr");
      const id = element("th", "", product.id + " " + product.title);
      id.scope = "row";
      const breakdown = contributions.map(item =>
        item.term + "（TF " + item.tf + "，DF " + item.df +
        "，IDF " + item.idf.toFixed(3) + "）→ " + item.score.toFixed(3),
      );
      row.append(
        id,
        element("td", "fs-number", String(product.tokens.length)),
        element("td", "fs-number fs-score", score.toFixed(3)),
        element("td", "", breakdown.join("；") || "—"),
      );
      return row;
    }));
  }

  form.addEventListener("submit", event => {
    event.preventDefault();
    update();
  });
  sliders.forEach(input => input.addEventListener("input", update));
  panel.querySelectorAll("[data-query-example]").forEach(button => {
    button.addEventListener("click", () => {
      query.value = button.value;
      update();
    });
  });
  update();
}

export async function initLexicalLabs() {
  const preview = document.querySelector("[data-search-preview]");
  const labs = [...document.querySelectorAll("[data-rank-lab]")];
  if (!preview && !labs.length) {
    return;
  }
  try {
    const response = await fetch(new URL("../data/catalog.json", import.meta.url));
    if (!response.ok) {
      throw new Error("HTTP " + response.status);
    }
    const catalog = await response.json();
    if (preview) {
      const buttons = [...preview.querySelectorAll("button")];
      buttons.forEach(button => {
        button.disabled = false;
        button.addEventListener("click", () => renderPreview(preview, catalog, button));
      });
      renderPreview(preview, catalog, buttons[0]);
    }
    labs.forEach(panel => mountRanking(panel, catalog));
  } catch (error) {
    document.querySelectorAll("[data-lab-summary], [data-preview-count]").forEach(output => {
      output.textContent = "商品数据读取失败，请刷新页面重试。";
    });
    console.error("Could not initialize the lexical labs", error);
  }
}

export function initCosineLab() {
  const panel = document.querySelector("[data-cosine-lab]");
  if (!panel) {
    return;
  }
  const inputs = [...panel.querySelectorAll("input[type=range]")];
  const reference = panel.querySelector("[data-vector-reference]");
  const comparison = panel.querySelector("[data-vector-comparison]");
  const result = panel.querySelector("[data-cosine-result]");

  function draw(line, [x, y]) {
    line.setAttribute("x2", String(120 + 90 * x));
    line.setAttribute("y2", String(120 - 90 * y));
    line.style.visibility = x === 0 && y === 0 ? "hidden" : "visible";
  }

  function update() {
    const values = inputs.map(input => {
      const value = Number(input.value);
      input.nextElementSibling.value = value.toFixed(1);
      return value;
    });
    const left = values.slice(0, 2);
    const right = values.slice(2, 4);
    draw(reference, left);
    draw(comparison, right);
    const score = cosine(left, right);
    result.textContent = score === null
      ? "余弦相似度未定义。零向量没有方向。"
      : "余弦相似度 " + score.toFixed(3) + " · 夹角 " + (Math.acos(score) * 180 / Math.PI).toFixed(1) + "°";
    panel.querySelector("[data-dot-result]").textContent =
      "点积 " + dot(left, right).toFixed(3) + " · 向量模长 " +
      Math.hypot(...left).toFixed(3) + " / " + Math.hypot(...right).toFixed(3);
  }

  inputs.forEach(input => input.addEventListener("input", update));
  panel.querySelectorAll("[data-vector-example]").forEach(button => {
    button.addEventListener("click", () => {
      button.value.split(",").forEach((value, index) => { inputs[index].value = value; });
      update();
    });
  });
  update();
}
