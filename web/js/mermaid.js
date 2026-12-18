// Mermaid diagrams in replies. web/ ships no third-party code, so a ```mermaid block shows its
// source and asks whether to load Mermaid from a CDN. Yes adds one <script>: the pinned cdnjs
// file, checked with its Subresource Integrity hash, or a URL the user typed instead (any CDN or
// a mirror on their own network), which loads without that check and the prompt says so. Then
// every mermaid block is drawn in this browser with securityLevel "strict": the diagram text
// never leaves the page, the CDN only sees the script request. No, or a script that does not
// load (offline, LAN-only box, blocked CDN), keeps the source with a short note. "Remember my
// choice" keeps the answer and the URL in localStorage under `legion.mermaid`.
// Nothing is fetched unless a reply has a mermaid block and the user said yes.

export const MERMAID_VERSION = "12.4.1";
export const DEFAULT_URL = `https://cdnjs.cloudflare.com/ajax/libs/mermaid/${MERMAID_VERSION}/mermaid.min.js`;
export const DEFAULT_SRI =
  "sha512-emFFPYePijlf582lkUxroFFhHkTnsz9HvemlDA4i1TS2G+LX12HVNMoCOnEP2x/Quu8rtcXXKNOnFLWoyI2Uyw==";
const STORE_KEY = "legion.mermaid";
const LOAD_TIMEOUT_MS = 20000;

/** An http(s) script URL from what the user typed (relative to `base`), else null. */
export function scriptUrl(text, base) {
  try {
    const u = new URL(String(text).trim(), base);
    return u.protocol === "https:" || u.protocol === "http:" ? u.href : null;
  } catch {
    return null;
  }
}

/** The stored choice from its JSON: `{choice: "yes" | "no", url}`, else null (ask). */
export function readChoice(raw) {
  try {
    const v = JSON.parse(raw);
    if (v?.choice !== "yes" && v?.choice !== "no") return null;
    return { choice: v.choice, url: typeof v.url === "string" && v.url ? v.url : DEFAULT_URL };
  } catch {
    return null;
  }
}

/** The <script> attributes for `url`: only the pinned default carries its SRI hash. */
export function scriptAttrs(url) {
  return url === DEFAULT_URL ? { src: url, integrity: DEFAULT_SRI, crossorigin: "anonymous" } : { src: url };
}

/** The host a script URL loads from, for the prompt text. */
export function hostOf(url) {
  try {
    return new URL(url).host || url;
  } catch {
    return url;
  }
}

// ---------- browser only ----------

let decision; // {choice, url}; undefined until read from localStorage, null while undecided
let asking = false; // the user asked to see the prompt again (after No or a failed load)
let status = "idle"; // idle | loading | ready | failed: the script
const draft = { url: null, remember: false }; // the prompt's fields, kept across re-renders
const drawn = new Map(); // source -> <svg> to clone, null while drawing, or the Error
const showSource = new Set(); // sources the user toggled back to their text
let queue = Promise.resolve(); // one draw at a time

function current() {
  if (decision === undefined) {
    try {
      decision = readChoice(localStorage.getItem(STORE_KEY));
    } catch {
      decision = null;
    }
  }
  return decision;
}

function decide(choice, url, remember) {
  decision = { choice, url };
  asking = false;
  try {
    if (!remember) localStorage.removeItem(STORE_KEY);
    else localStorage.setItem(STORE_KEY, JSON.stringify({ choice, url: url === DEFAULT_URL ? null : url }));
  } catch {} // storage off: the choice holds for this page
  if (choice === "yes" && status === "failed") status = "idle"; // try (again) with this URL
  refreshAll();
}

const el = (tag, props = {}, ...kids) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...kids);
  return node;
};

function refreshAll() {
  for (const block of document.querySelectorAll(".mermaid-block")) update(block);
}

function load(url) {
  if (status !== "idle") return;
  status = "loading";
  const done = (ok) => {
    clearTimeout(timer);
    if (ok && window.mermaid?.run) {
      window.mermaid.initialize({ startOnLoad: false, securityLevel: "strict", theme: "dark", suppressErrorRendering: true });
      status = "ready";
    } else if (status === "loading") status = "failed";
    refreshAll();
  };
  const timer = setTimeout(() => done(false), LOAD_TIMEOUT_MS);
  if (window.mermaid?.run) return queueMicrotask(() => done(true)); // loaded before (e.g. a retry)
  const script = document.createElement("script");
  for (const [name, value] of Object.entries(scriptAttrs(url))) script.setAttribute(name, value);
  script.onload = () => done(true); // also after a timeout: a slow load still draws
  script.onerror = () => {
    script.remove(); // network error, blocked, or an SRI mismatch; a retry adds a new one
    done(false);
  };
  document.head.append(script);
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

function prompt() {
  draft.url ??= current()?.url ?? DEFAULT_URL;
  const host = el("strong", { textContent: hostOf(draft.url) });
  const check = el("span", { className: "mermaid-check" });
  const input = el("input", { type: "url", value: draft.url, spellcheck: false });
  const remember = el("input", { type: "checkbox", checked: draft.remember });
  const yes = el("button", { type: "button", className: "mermaid-yes", textContent: "Yes" });
  const no = el("button", { type: "button", className: "mermaid-no", textContent: "No" });
  const sync = () => {
    draft.url = input.value;
    const url = scriptUrl(input.value, location.href);
    host.textContent = url ? hostOf(url) : "?";
    check.textContent = !url
      ? "Not an http(s) URL."
      : url === DEFAULT_URL
        ? `Mermaid ${MERMAID_VERSION}, checked with its SRI hash.`
        : "Integrity not verified: this URL loads without the SRI check.";
    check.classList.toggle("unverified", url !== DEFAULT_URL);
    yes.disabled = !url;
  };
  input.addEventListener("input", sync);
  remember.addEventListener("change", () => (draft.remember = remember.checked));
  yes.addEventListener("click", () => decide("yes", scriptUrl(input.value, location.href), remember.checked));
  no.addEventListener("click", () =>
    decide("no", scriptUrl(input.value, location.href) ?? DEFAULT_URL, remember.checked),
  );
  sync();
  return el(
    "div",
    { className: "mermaid-prompt" },
    el("p", {}, "Load Mermaid from ", host, " to draw this diagram?"),
    el("label", { className: "mermaid-url" }, el("span", { textContent: "Script" }), input),
    check,
    el("p", { className: "mermaid-privacy", textContent: "The diagram is drawn in this browser; only the script is fetched." }),
    el(
      "div",
      { className: "mermaid-actions" },
      el("label", {}, remember, " Remember my choice"),
      no,
      yes,
    ),
  );
}

function note(text, action) {
  const p = el("p", { className: "mermaid-msg", textContent: text });
  if (action) {
    const again = el("button", { type: "button", textContent: action });
    again.addEventListener("click", () => {
      asking = true;
      refreshAll();
    });
    p.append(" ", again);
  }
  return p;
}

// Sets a block's view from the current state: the prompt, a note, the source or the diagram.
function update(block) {
  const { source, open } = block.mermaid;
  const [pre, diagram, box, toggle] = ["pre", ".mermaid-diagram", ".mermaid-note", ".mermaid-view"].map((s) =>
    block.querySelector(s),
  );
  const d = current();
  let svg = null;
  let msg = null;
  if (!d || asking) msg = prompt();
  else if (d.choice === "no") msg = note("Diagram not drawn: Mermaid is off.", "Load Mermaid…");
  else if (status === "failed")
    msg = note(`Could not load Mermaid from ${hostOf(d.url)} (offline, LAN-only or blocked?). Showing the source.`, "Try again…");
  else if (status !== "ready") {
    msg = note("Loading Mermaid…");
    load(d.url);
  } else if (!open) {
    const r = drawn.get(source);
    if (r === undefined) draw(source);
    else if (r instanceof Error) msg = note(`Mermaid could not draw this: ${r.message}`);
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
  node.append(el("div", { className: "mermaid-diagram", hidden: true }), el("div", { className: "mermaid-note" }));
  update(node);
  return node;
}
