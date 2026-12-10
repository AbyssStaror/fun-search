import { initAttributionLabs } from "./attribution-labs.mjs";
import { initFeatureLabs } from "./feature-labs.mjs";
import { initCosineLab, initLexicalLabs } from "./labs.mjs";
import { initProgress } from "./progress.mjs";
import { initSlotLabs } from "./slot-labs.mjs";

initProgress();
initCosineLab();
initLexicalLabs();
initAttributionLabs();
initFeatureLabs();
initSlotLabs();

if (document.querySelector(".arithmatex")) {
  window.MathJax = {
    tex: {
      inlineMath: [["\\(", "\\)"]],
      displayMath: [["\\[", "\\]"]],
      packages: { "[-]": ["autoload", "require"] },
    },
    options: { ignoreHtmlClass: ".*|", processHtmlClass: "arithmatex" },
  };
  const script = document.createElement("script");
  script.src = new URL("../vendor/mathjax/tex-chtml.js", import.meta.url);
  document.head.append(script);
}

const diagrams = [...document.querySelectorAll("pre.travel-diagram")].map(source => ({
  source,
  target: document.createElement("div"),
  text: source.textContent.trim(),
}));

if (diagrams.length) {
  const { default: mermaid } = await import("../vendor/mermaid/mermaid.esm.min.mjs");
  diagrams.forEach(diagram => {
    diagram.target.className = "fs-diagram";
    diagram.target.hidden = true;
    diagram.source.after(diagram.target);
  });
  let revision = 0;
  async function renderDiagrams() {
    const current = ++revision;
    mermaid.initialize({
      startOnLoad: false,
      securityLevel: "strict",
      theme: document.body.dataset.mdColorScheme === "slate" ? "dark" : "neutral",
      flowchart: { htmlLabels: false },
    });
    for (const [index, diagram] of diagrams.entries()) {
      const { svg } = await mermaid.render("travel-diagram-" + current + "-" + index, diagram.text);
      if (current !== revision) {
        return;
      }
      diagram.target.innerHTML = svg;
      diagram.target.hidden = false;
      diagram.source.hidden = true;
    }
  }

  const render = () => renderDiagrams().catch(error => console.error("Diagram rendering failed", error));
  await render();
  new MutationObserver(render).observe(document.body, {
    attributes: true,
    attributeFilter: ["data-md-color-scheme"],
  });
}
