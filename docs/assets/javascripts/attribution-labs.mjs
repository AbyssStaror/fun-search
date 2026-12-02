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
  const update = () => render(controls.querySelector("input:checked").value);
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

export function initAttributionLabs() {
  const windowPanel = document.querySelector('[data-attribution-lab="window"]');
  if (windowPanel) {
    initWindow(windowPanel);
  }
  const metricsPanel = document.querySelector('[data-attribution-lab="metrics"]');
  if (metricsPanel) {
    initMetrics(metricsPanel);
  }
}
