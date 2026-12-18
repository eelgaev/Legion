// Mermaid diagrams in replies. A ```mermaid block shows its source and asks (optional.js)
// whether to load Mermaid from a CDN. On yes every mermaid block is drawn in this browser with
// securityLevel "strict": the diagram text never leaves the page, the CDN only sees the script
// request. No, or a script that does not load, keeps the source with a short note. The choice
// is remembered in localStorage under `legion.mermaid` when the user ticks the box.

import { el, optionalLibrary } from "./optional.js";

export const MERMAID_VERSION = "12.4.1";
export const DEFAULT_URL = `https://cdnjs.cloudflare.com/ajax/libs/mermaid/${MERMAID_VERSION}/mermaid.min.js`;
export const DEFAULT_SRI =
  "sha512-emFFPYePijlf582lkUxroFFhHkTnsz9HvemlDA4i1TS2G+LX12HVNMoCOnEP2x/Quu8rtcXXKNOnFLWoyI2Uyw==";

// ---------- browser only ----------

const drawn = new Map(); // source -> <svg> to clone, null while drawing, or the Error
const showSource = new Set(); // sources the user toggled back to their text
let queue = Promise.resolve(); // one draw at a time

const lib = optionalLibrary({
  name: "Mermaid",
  version: MERMAID_VERSION,
  url: DEFAULT_URL,
  sri: DEFAULT_SRI,
  storeKey: "legion.mermaid",
  ask: "to draw this diagram?",
  privacy: "The diagram is drawn in this browser; only the script is fetched.",
  isLoaded: () => !!window.mermaid?.run,
  init: () =>
    window.mermaid.initialize({ startOnLoad: false, securityLevel: "strict", theme: "dark", suppressErrorRendering: true }),
  refresh: refreshAll,
});

function refreshAll() {
  for (const block of document.querySelectorAll(".mermaid-block")) update(block);
}

// Mermaid measures text while it lays out, so it draws into a hidden element in the page;
// the <svg> is kept and cloned into every block (and re-render) with the same source.
function draw(source) {
  drawn.set(source, null);
  queue = queue.then(async () => {
    const holder = el("div", { className: "mermaid-holder", textContent: source });
    document.body.append(holder);
    try {
      await window.mermaid.run({ nodes: [holder], suppressErrors: false });
      const svg = holder.querySelector("svg");
      if (!svg) throw new Error("Mermaid returned no diagram");
      svg.remove();
      drawn.set(source, svg);
    } catch (e) {
      drawn.set(source, e instanceof Error ? e : new Error(String(e?.message ?? e)));
    }
    holder.remove();
    refreshAll();
  });
}

// Sets a block's view from the current state: the prompt, a note, the source or the diagram.
function update(block) {
  const { source, open } = block.mermaid;
  const [pre, diagram, box, toggle] = ["pre", ".mermaid-diagram", ".opt-note", ".mermaid-view"].map((s) =>
    block.querySelector(s),
  );
  const state = lib.state();
  let svg = null;
  let msg = null;
  if (state === "ask") msg = lib.prompt();
  else if (state === "no") msg = lib.note("Diagram not drawn: Mermaid is off.", "Load Mermaid…");
  else if (state === "failed")
    msg = lib.note(`Could not load Mermaid from ${lib.host()} (offline, LAN-only or blocked?). Showing the source.`, "Try again…");
  else if (state === "loading") msg = lib.note("Loading Mermaid…");
  else if (!open) {
    const r = drawn.get(source);
    if (r === undefined) draw(source);
    else if (r instanceof Error) msg = lib.note(`Mermaid could not draw this: ${r.message}`);
    else svg = r;
  }
  if (svg && !diagram.firstChild) diagram.append(svg.cloneNode(true));
  const showDiagram = !!svg && !showSource.has(source);
  diagram.hidden = !showDiagram;
  pre.hidden = showDiagram;
  toggle.hidden = !svg;
  toggle.textContent = showDiagram ? "Source" : "Diagram";
  box.replaceChildren(...(msg ? [msg] : []));
  box.hidden = !msg;
}

/** Turns the code block `node` built by markdown.js into a mermaid block (source + prompt). */
export function mermaidBlock(node, source, open) {
  node.classList.add("mermaid-block");
  node.mermaid = { source, open };
  const toggle = el("button", { type: "button", className: "mermaid-view", hidden: true });
  toggle.addEventListener("click", () => {
    if (!showSource.delete(source)) showSource.add(source);
    update(node);
  });
  node.querySelector(".copy-code").before(toggle);
  node.append(el("div", { className: "mermaid-diagram", hidden: true }), el("div", { className: "opt-note" }));
  update(node);
  return node;
}
