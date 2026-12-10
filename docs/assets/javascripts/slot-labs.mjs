const formatMilliseconds = value => Math.round(value) + " ms";

function bindControls(panel, update) {
  const sliders = [...panel.querySelectorAll('input[type="range"]')];
  const outputs = sliders.map(slider => panel.querySelector('output[for="' + slider.id + '"]'));
  const refresh = () => {
    sliders.forEach((slider, index) => {
      outputs[index].value = slider.value;
    });
    update();
  };
  panel.addEventListener("input", refresh);
  refresh();
  panel.querySelectorAll("fieldset[disabled]").forEach(controls => {
    controls.disabled = false;
  });
}

function showResults(panel, values) {
  for (const [metric, value] of Object.entries(values)) {
    panel.querySelector('[data-slot-result="' + metric + '"]').textContent = value;
  }
}

function initRetrieval(panel) {
  const budget = panel.querySelector("#slot-budget");
  const required = panel.querySelector('input[value="required"]');
  const items = [...panel.querySelectorAll("tbody tr")]
    .filter(row => row.dataset.poi === "POI_001" && row.dataset.category === "ticket" && row.dataset.ticket === "adult")
    .map(row => ({
      name: row.querySelector("th").textContent,
      price: Number(row.dataset.price),
      hasFastPass: row.dataset.service === "fast_pass",
    }))
    .sort((a, b) => Number(b.hasFastPass) - Number(a.hasFastPass) || a.price - b.price);

  bindControls(panel, () => {
    const candidates = items
      .filter(item => item.price <= budget.valueAsNumber && (!required.checked || item.hasFastPass))
      .map(item => item.name);
    showResults(panel, { candidates: candidates.join(" → ") || "没有符合条件的商品" });
  });
}

function initLatency(panel) {
  const length = panel.querySelector("#slot-output-length");
  const rate = panel.querySelector("#slot-decode-rate");
  const overhead = panel.querySelector("#slot-overhead");
  const searchTime = panel.querySelector("#slot-search-time");

  bindControls(panel, () => {
    const decode = 1000 * length.valueAsNumber / rate.valueAsNumber;
    const llm = overhead.valueAsNumber + decode;
    const total = llm + searchTime.valueAsNumber;
    const parts = { overhead: overhead.valueAsNumber, decode, search: searchTime.valueAsNumber };

    showResults(panel, {
      llm: formatMilliseconds(llm),
      total: formatMilliseconds(total),
      share: (100 * llm / total).toFixed(1) + "%",
    });
    for (const [part, time] of Object.entries(parts)) {
      const meter = panel.querySelector('[data-slot-meter="' + part + '"]');
      meter.max = total;
      meter.value = time;
      showResults(panel, { [part]: formatMilliseconds(time) });
    }
  });
}

function initCache(panel) {
  const hitRate = panel.querySelector("#slot-hit-rate");
  const searchQps = panel.querySelector("#slot-search-qps");
  const hitMeter = panel.querySelector('[data-slot-meter="hit"]');
  const missMeter = panel.querySelector('[data-slot-meter="miss"]');

  bindControls(panel, () => {
    const hit = hitRate.valueAsNumber;
    const miss = 100 - hit;
    showResults(panel, {
      average: ((hit * 2 + miss * 300) / 100).toFixed(1) + " ms",
      "llm-qps": Math.round(searchQps.valueAsNumber * miss / 100),
      hit: hit + "%",
      miss: miss + "%",
    });
    hitMeter.value = hit;
    missMeter.value = miss;
  });
}

export function initSlotLabs() {
  const panels = { retrieval: initRetrieval, latency: initLatency, cache: initCache };
  for (const [name, init] of Object.entries(panels)) {
    const panel = document.querySelector('[data-slot-lab="' + name + '"]');
    if (panel) {
      init(panel);
    }
  }
}
