import { cp, mkdir } from "node:fs/promises";

const root = new URL("../", import.meta.url);
const files = [
  ["mathjax/es5/tex-chtml.js", "mathjax/tex-chtml.js"],
  ["mathjax/es5/output/chtml/fonts/woff-v2/", "mathjax/output/chtml/fonts/woff-v2/"],
  ["mathjax/LICENSE", "mathjax/LICENSE"],
  ["mermaid/dist/mermaid.esm.min.mjs", "mermaid/mermaid.esm.min.mjs"],
  ["mermaid/dist/chunks/mermaid.esm.min/", "mermaid/chunks/mermaid.esm.min/"],
  ["mermaid/LICENSE", "mermaid/LICENSE"],
];

for (const [dependency, asset] of files) {
  const destination = new URL("docs/assets/vendor/" + asset, root);
  const directory = asset.endsWith("/") ? destination : new URL(".", destination);
  await mkdir(directory, { recursive: true });
  await cp(new URL("node_modules/" + dependency, root), destination, {
    recursive: true,
    filter: source => !source.endsWith(".map"),
  });
}
