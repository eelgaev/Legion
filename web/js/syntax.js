// Syntax colours for fenced code blocks, from highlight.js loaded at run time: the first code
// block of a reply asks (optional.js) whether to load it from a CDN, remembered in localStorage
// under `legion.highlight` when the user ticks the box. The library only tokenizes: we read its
// token tree and build the <span class="hljs-..."> nodes ourselves with createElement and text
// nodes, so its HTML output is never used and the code is never parsed as HTML. The colours are
// our own (style.css maps the hljs-* classes to theme variables): no third-party CSS. Plain code
// stays when the user says no, the script does not load, the fence names no language we know,
// the block is still streaming (it is coloured once its fence closes) or it is very large.

import { el, optionalLibrary } from "./optional.js";

export const HLJS_VERSION = "11.13.0";
export const DEFAULT_URL = `https://cdnjs.cloudflare.com/ajax/libs/highlight.js/${HLJS_VERSION}/highlight.min.js`;
export const DEFAULT_SRI =
  "sha512-Po6DCRuESTcraRGN10j53SfR1PXxRlCizr8lIyS7xgtJo+0zOuKAkNf67JEFS9Nky7xiYWEi3ZhBMOBMc3wzSg==";
const MAX_CODE = 100 * 1024; // characters; bigger blocks stay plain
// Fence names the common bundle lacks: CUDA is C++ with a few extensions.
const ALIASES = { cuda: "cpp", cu: "cpp", cuh: "cpp", jsonl: "json", ndjson: "json" };
const PLAIN = new Set(["", "text", "txt", "plain", "plaintext", "output", "log", "console-output"]);

/** Whether a fence language is worth asking about (no language or plain text is not). */
export const wantsColour = (lang) => !PLAIN.has(lang);

/** The highlight.js language for a fence name, or null; `known(name)` asks highlight.js. */
export function languageFor(lang, known) {
  if (!wantsColour(lang)) return null;
  const name = ALIASES[lang] ?? lang;
  return known(name) ? name : null;
}

/** The classes highlight.js gives a scope: "title.function" -> "hljs-title function_". */
export function scopeClass(scope) {
  if (scope.startsWith("language:")) return "language-" + scope.slice(9);
  const [first, ...rest] = scope.split(".");
  return ["hljs-" + first, ...rest.map((p, i) => p + "_".repeat(i + 1))].join(" ");
}

// ---------- browser only ----------

const coloured = new Map(); // lang + "\n" + source -> a fragment to clone, or false (stays plain)
let askHere = null; // the block whose "Colours" button asked again

const lib = optionalLibrary({
  name: "highlight.js",
  version: HLJS_VERSION,
  url: DEFAULT_URL,
  sri: DEFAULT_SRI,
  storeKey: "legion.highlight",
  ask: "to colour the code?",
  privacy: "The code is coloured in this browser; only the script is fetched.",
  isLoaded: () => typeof window.hljs?.highlight === "function" && typeof window.hljs.getLanguage === "function",
  init: () => {},
  refresh: refreshAll,
});

function refreshAll() {
  for (const block of document.querySelectorAll(".hl-block")) update(block);
}

// highlight.js's token tree (strings and {scope, children}) as DOM nodes.
function nodesOf(n) {
  if (typeof n === "string") return document.createTextNode(n);
  const kids = (n.children ?? []).map(nodesOf);
  const node = n.scope ? el("span", { className: scopeClass(String(n.scope)) }) : document.createDocumentFragment();
  node.append(...kids);
  return node;
}

function colour(lang, source) {
  const key = lang + "\n" + source;
  let r = coloured.get(key);
  if (r !== undefined) return r;
  r = false;
  const hljs = window.hljs;
  const name = source.length <= MAX_CODE ? languageFor(lang, (n) => !!hljs.getLanguage(n)) : null;
  if (name) {
    try {
      // The token tree, not `.value` (an HTML string); a build without one stays plain.
      const root = hljs.highlight(source, { language: name, ignoreIllegals: true })._emitter?.root;
      const frag = root?.children ? nodesOf(root) : null;
      if (frag && frag.textContent === source) r = frag;
    } catch {} // a grammar error: plain code
  }
  if (coloured.size >= 300) coloured.delete(coloured.keys().next().value);
  coloured.set(key, r);
  return r;
}

// The block that shows the prompt or a failure note: the one whose button asked, else the
// first finished code block of its reply (one prompt per reply, not one per block).
function leads(block) {
  const { lang, source } = block.hl;
  if (askHere) return askHere === lang + "\n" + source;
  const reply = block.closest(".message") ?? block.parentElement;
  return reply?.querySelector(".hl-block:not(.hl-open)") === block;
}

function update(block) {
  const { lang, source, open } = block.hl;
  const [code, again, box] = ["pre > code", ".hl-again", ".opt-note"].map((s) => block.querySelector(s));
  const state = lib.state();
  let msg = null;
  if (state !== "ask" && state !== "failed") askHere = null;
  if (!open && leads(block)) {
    if (state === "ask") msg = lib.prompt();
    else if (state === "failed")
      msg = lib.note(`Could not load highlight.js from ${lib.host()} (offline, LAN-only or blocked?). Plain code.`, "Try again…");
  }
  if (state === "ready" && !open && !block.classList.contains("hl-done")) {
    const frag = colour(lang, source);
    if (frag) {
      code.replaceChildren(frag.cloneNode(true));
      block.classList.add("hl-done");
    }
  }
  again.hidden = state !== "no" && state !== "failed";
  box.replaceChildren(...(msg ? [msg] : []));
  box.hidden = !msg;
}

/** Colours the code block `node` built by markdown.js, once the user said yes. */
export function highlightBlock(node, lang, source, open) {
  if (!wantsColour(lang)) return node;
  node.classList.add("hl-block");
  node.classList.toggle("hl-open", open);
  node.hl = { lang, source, open };
  const again = el("button", { type: "button", className: "hl-again", textContent: "Colours", hidden: true });
  again.title = "Load highlight.js to colour the code";
  again.addEventListener("click", () => {
    askHere = lang + "\n" + source;
    lib.askAgain();
  });
  node.querySelector(".copy-code").before(again);
  node.append(el("div", { className: "opt-note", hidden: true }));
  update(node); // colours from the cache at once, so streaming re-renders do not flicker
  queueMicrotask(() => node.isConnected && update(node)); // in the page now: may lead its reply
  return node;
}
