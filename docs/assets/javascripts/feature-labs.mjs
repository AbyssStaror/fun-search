export function ctrEstimates(impressions, clicks, priorRate, priorWeight) {
  const total = impressions + priorWeight;
  return {
    raw: impressions ? clicks / impressions : null,
    smoothed: total ? (clicks + priorRate * priorWeight) / total : null,
  };
}

function initSmoothing(panel) {
  const form = panel.querySelector("form");
  const { impressions, clicks, priorRate, priorWeight } = form.elements;
  const shownRate = panel.querySelector('output[for="ctr-prior-rate"]');
  const shownWeight = panel.querySelector('output[for="ctr-prior-weight"]');
  const rawOutput = panel.querySelector("[data-ctr-raw]");
  const smoothOutput = panel.querySelector("[data-ctr-smoothed]");
  const calculation = panel.querySelector("[data-ctr-calculation]");
  const percentage = value => value === null ? "—" : (value * 100).toFixed(2) + "%";

  function update() {
    const exposures = Math.max(0, Math.trunc(impressions.valueAsNumber || 0));
    const hits = Math.min(exposures, Math.max(0, Math.trunc(clicks.valueAsNumber || 0)));
    const mean = priorRate.valueAsNumber;
    const weight = priorWeight.valueAsNumber;
    if (impressions.value && impressions.valueAsNumber !== exposures) {
      impressions.value = exposures;
    }
    clicks.max = exposures;
    if (clicks.value && clicks.valueAsNumber !== hits) {
      clicks.value = hits;
    }

    const { raw, smoothed } = ctrEstimates(exposures, hits, mean / 100, weight);
    shownRate.textContent = mean + "%";
    shownWeight.textContent = weight;
    rawOutput.textContent = percentage(raw);
    smoothOutput.textContent = percentage(smoothed);
    calculation.textContent = smoothed === null
      ? "有曝光或正的先验强度时才能计算平滑 CTR。"
      : "平滑计算 (" + hits + " + " + weight + " × " + mean + "%) / (" + exposures + " + " + weight + ")";
  }

  form.addEventListener("input", update);
  form.addEventListener("reset", () => requestAnimationFrame(update));
  form.addEventListener("submit", event => event.preventDefault());
  update();
  form.querySelector("fieldset").disabled = false;
}

function initRecallScores(panel) {
  const candidates = [...panel.querySelectorAll("tbody tr")].map(row =>
    [...row.cells].map(cell => cell.textContent.trim())
  );
  const controls = panel.querySelector("[data-recall-channel-controls]");
  const channel = controls.querySelector("select");
  const bars = controls.querySelector("ul");

  function update() {
    const index = Number(channel.value);
    const maximum = Math.max(...candidates.map(row => Number(row[index]))) || 1;
    bars.replaceChildren(...candidates.map(row => {
      const entry = document.createElement("li");
      const product = document.createElement("span");
      product.textContent = row[0];
      const bar = document.createElement("meter");
      bar.max = maximum;
      bar.value = Number(row[index]);
      bar.setAttribute("aria-hidden", "true");
      const value = document.createElement("strong");
      value.textContent = row[index];
      entry.append(product, bar, value);
      return entry;
    }));
  }

  channel.addEventListener("change", update);
  update();
  controls.hidden = false;
}

export function initFeatureLabs() {
  const smoothing = document.querySelector("[data-ctr-smoothing]");
  if (smoothing) {
    initSmoothing(smoothing);
  }
  const scores = document.querySelector("[data-feature-scores]");
  if (scores) {
    initRecallScores(scores);
  }
}
