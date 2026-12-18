export function evaluateWindow(exposures, orderHour, orderAmount, windowHours) {
  const matches = exposures.map(exposed => exposed <= orderHour && orderHour - exposed <= windowHours);
  const count = matches.filter(Boolean).length;
  return { matches, count, joinedAmount: count * orderAmount };
}

function discountedGain(labels) {
  return labels.reduce((sum, label, index) => sum + label / Math.log2(index + 2), 0);
}

export function evaluateAttributionRanking(rows, k = 3) {
  const positives = rows.filter(row => row.label === 1);
  const negatives = rows.filter(row => row.label === 0);
  let wins = 0;
  for (const positive of positives) {
    for (const negative of negatives) {
      if (positive.score > negative.score) {
        wins += 1;
      } else if (positive.score === negative.score) {
        wins += .5;
      }
    }
  }

  const ranked = [...rows].sort((a, b) => b.score - a.score);
  const labelsAtK = ranked.slice(0, k).map(row => row.label);
  const hits = labelsAtK.reduce((sum, label) => sum + label, 0);
  const positiveCount = positives.length;
  const pairs = positiveCount * negatives.length;
  const ideal = discountedGain(Array(Math.min(positiveCount, k)).fill(1));
  return {
    positiveCount,
    auc: pairs ? wins / pairs : null,
    ndcg: ideal ? discountedGain(labelsAtK) / ideal : 0,
    recall: positiveCount ? hits / positiveCount : 0,
  };
}

function showResults(panel, values) {
  for (const [metric, value] of Object.entries(values)) {
    panel.querySelector('[data-attribution-result="' + metric + '"]').textContent = value;
  }
}

function bindChoice(panel, render) {
  const controls = panel.querySelector("fieldset");
  const update = () => render(controls.querySelector('input[type="radio"]:checked').value);
  controls.addEventListener("change", update);
  update();
  controls.disabled = false;
}

function initWindow(panel) {
  const rows = [...panel.querySelectorAll("[data-exposure-hour]")];
  const exposures = rows.map(row => Number(row.dataset.exposureHour));
  const orderHour = Number(panel.dataset.orderHour);
  const orderAmount = Number(panel.dataset.orderAmount);
  const yuan = new Intl.NumberFormat("zh-CN");

  bindChoice(panel, value => {
    const { matches, count, joinedAmount } = evaluateWindow(exposures, orderHour, orderAmount, Number(value));
    for (const [index, row] of rows.entries()) {
      row.dataset.inWindow = matches[index];
      row.querySelector("[data-attribution-status]").textContent = matches[index] ? "纳入候选" : "窗口外";
    }
    showResults(panel, { count: count + " 条", joinedAmount: "¥" + yuan.format(joinedAmount) });
  });
}

function initMetrics(panel) {
  const rows = [...panel.querySelectorAll("tbody tr")];
  const scores = rows.map(row => Number(row.querySelector("[data-model-score]").textContent));

  bindChoice(panel, rule => {
    const ranking = rows.map((row, index) => {
      const label = Number(row.dataset[rule + "Label"]);
      row.querySelector("[data-current-label]").textContent = label;
      row.dataset.positive = label === 1;
      return { score: scores[index], label };
    });
    const { positiveCount, auc, ndcg, recall } = evaluateAttributionRanking(ranking);
    showResults(panel, {
      positiveCount,
      auc: auc === null ? "—" : auc.toFixed(4),
      ndcg: ndcg.toFixed(4),
      recall: (recall * 100).toFixed(1) + "%",
    });
  });
}

// One user and one ticket type, all dates in December within the 30-day lookback.
export function rollingSample(orders, day, includeToday, item) {
  let count = 0;
  let gmv = 0;
  let label = 0;
  const roles = orders.map(order => {
    const today = order.day === day;
    const matched = today && order.item === item;
    if (matched) label = 1;
    if (order.day < day || (today && includeToday)) {
      count++;
      gmv += order.amount;
      if (today) return matched ? "leakedLabel" : "leaked";
      return "history";
    }
    if (today) return matched ? "label" : "other";
    return "future";
  });
  return { count, gmv, label, roles };
}

function initRolling(panel) {
  const rows = [...panel.querySelectorAll("[data-day]")];
  const orders = rows.map(({ dataset }) => ({
    day: Number(dataset.day), amount: Number(dataset.amount), item: dataset.item,
  }));
  const names = {
    history: "历史 X", label: "标签 Y", other: "当天其他商品", future: "未来",
    leakedLabel: "穿越 · X 和 Y", leaked: "穿越 · 进入 X",
  };
  const explanations = {
    15: "O3 还没发生。今天没有匹配订单，改错边界也看不出差别。",
    16: "O3 决定 D1 的标签。历史金额为 100 + 200 = 300 元。",
    17: "O3 已经是历史。今天没买 D1，昨天的正标签不会延续到今天。",
    18: "O4 和 D1 同票种、不同商品。今天的 O4 既不进历史，也不算 D1 的购买。",
  };
  bindChoice(panel, value => {
    const day = Number(value);
    const includeToday = panel.querySelector("[data-leak]").checked;
    const { count, gmv, label, roles } = rollingSample(orders, day, includeToday, "D1");
    roles.forEach((role, i) => {
      const tag = rows[i].querySelector("[data-role]");
      tag.dataset.role = role;
      tag.textContent = names[role];
    });
    showResults(panel, { count: count + " 单", gmv: "¥" + gmv, label });
    const note = panel.querySelector("[role=status]");
    const leak = roles.findIndex(role => role.startsWith("leaked"));
    note.dataset.warning = leak >= 0;
    const reason = label ? "同一笔购买同时出现在 X 和 Y。" : "标签仍为 0，X 却看到了未来的购买。";
    const message = leak >= 0
      ? "历史金额多算了 ¥" + orders[leak].amount + "。" + reason
      : explanations[day];
    note.textContent = day + " 日 · " + (includeToday ? "≤ D" : "< D") + " · " + message;
  });
}

export function initAttributionLabs() {
  const rolling = document.querySelector('[data-attribution-lab="rolling"]');
  if (rolling) initRolling(rolling);
  const windowPanel = document.querySelector('[data-attribution-lab="window"]');
  if (windowPanel) {
    initWindow(windowPanel);
  }
  const metricsPanel = document.querySelector('[data-attribution-lab="metrics"]');
  if (metricsPanel) {
    initMetrics(metricsPanel);
  }
}
