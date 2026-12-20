// Optional renderers: a library the user may load from a CDN at run time (Mermaid draws
// diagrams, highlight.js colours code). web/ ships no third-party code, so a block that could
// use one asks first: Yes/No, the script URL in an editable field (the pinned cdnjs file,
// checked with its Subresource Integrity hash; any other URL, e.g. a mirror on the user's own
// network, loads without that check and the prompt says so) and "Remember my choice"
// (localStorage, with the URL). Yes adds that one <script>; No, offline, a blocked CDN or a
// 20 s timeout keeps the plain block. Only the script is fetched; reply text stays in the page.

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
export function readChoice(raw, defaultUrl) {
  try {
    const v = JSON.parse(raw);
    if (v?.choice !== "yes" && v?.choice !== "no") return null;
    return { choice: v.choice, url: typeof v.url === "string" && v.url ? v.url : defaultUrl };
  } catch {
    return null;
  }
}

/** The <script> attributes for `url`: only the pinned default carries its SRI hash. */
export function scriptAttrs(url, defaultUrl, sri) {
  return url === defaultUrl ? { src: url, integrity: sri, crossorigin: "anonymous" } : { src: url };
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

export const el = (tag, props = {}, ...kids) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...kids);
  return node;
};

/**
 * One optional library. `o` = {name, version, url, sri (of the pinned url), storeKey, ask (the
 * prompt's question after "Load <name> from <host> "), privacy (the line under the URL),
 * isLoaded() (its global is there), init() (once loaded), refresh() (re-show every block)}.
 */
export function optionalLibrary(o) {
  let decision; // {choice, url}; undefined until read from localStorage, null while undecided
  let asking = false; // the user asked to see the prompt again (after No or a failed load)
  let status = "idle"; // idle | loading | ready | failed: the script
  const draft = { url: null, remember: false }; // the prompt's fields, kept across re-renders

  function current() {
    if (decision === undefined) {
      try {
        decision = readChoice(localStorage.getItem(o.storeKey), o.url);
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
      if (!remember) localStorage.removeItem(o.storeKey);
      else localStorage.setItem(o.storeKey, JSON.stringify({ choice, url: url === o.url ? null : url }));
    } catch {} // storage off: the choice holds for this page
    if (choice === "yes" && status === "failed") status = "idle"; // try (again) with this URL
    o.refresh();
  }

  function load(url) {
    if (status !== "idle") return;
    status = "loading";
    const done = (ok) => {
      clearTimeout(timer);
      if (ok && o.isLoaded()) {
        o.init();
        status = "ready";
      } else if (status === "loading") status = "failed";
      o.refresh();
    };
    const timer = setTimeout(() => done(false), LOAD_TIMEOUT_MS);
    if (o.isLoaded()) return queueMicrotask(() => done(true)); // loaded before (e.g. a retry)
    const script = document.createElement("script");
    for (const [name, value] of Object.entries(scriptAttrs(url, o.url, o.sri))) script.setAttribute(name, value);
    script.onload = () => done(true); // also after a timeout: a slow load still renders
    script.onerror = () => {
      script.remove(); // network error, blocked, or an SRI mismatch; a retry adds a new one
      done(false);
    };
    document.head.append(script);
  }

  /** "ask" | "no" | "failed" | "loading" | "ready"; starts the load once the user said yes. */
  function state() {
    const d = current();
    if (!d || asking) return "ask";
    if (d.choice === "no") return "no";
    if (status === "failed") return "failed";
    if (status !== "ready") load(d.url);
    return status === "ready" ? "ready" : status === "failed" ? "failed" : "loading";
  }

  function prompt() {
    draft.url ??= current()?.url ?? o.url;
    const host = el("strong", { textContent: hostOf(draft.url) });
    const check = el("span", { className: "opt-check" });
    const input = el("input", { type: "url", value: draft.url, spellcheck: false });
    const remember = el("input", { type: "checkbox", checked: draft.remember });
    const yes = el("button", { type: "button", className: "opt-yes", textContent: "Yes" });
    const no = el("button", { type: "button", className: "opt-no", textContent: "No" });
    const sync = () => {
      draft.url = input.value;
      const url = scriptUrl(input.value, location.href);
      host.textContent = url ? hostOf(url) : "?";
      check.textContent = !url
        ? "Not an http(s) URL."
        : url === o.url
          ? `${o.name} ${o.version}, checked with its SRI hash.`
          : "Integrity not verified: this URL loads without the SRI check.";
      check.classList.toggle("unverified", url !== o.url);
      yes.disabled = !url;
    };
    input.addEventListener("input", sync);
    remember.addEventListener("change", () => (draft.remember = remember.checked));
    yes.addEventListener("click", () => decide("yes", scriptUrl(input.value, location.href), remember.checked));
    no.addEventListener("click", () => decide("no", scriptUrl(input.value, location.href) ?? o.url, remember.checked));
    sync();
    return el(
      "div",
      { className: "opt-prompt" },
      el("p", {}, `Load ${o.name} from `, host, ` ${o.ask}`),
      el("label", { className: "opt-url" }, el("span", { textContent: "Script" }), input),
      check,
      el("p", { className: "opt-privacy", textContent: o.privacy }),
      el("div", { className: "opt-actions" }, el("label", {}, remember, " Remember my choice"), no, yes),
    );
  }

  /** A short note, with an optional button that shows the prompt again. */
  function note(text, action) {
    const p = el("p", { className: "opt-msg", textContent: text });
    if (action) {
      const again = el("button", { type: "button", textContent: action });
      again.addEventListener("click", askAgain);
      p.append(" ", again);
    }
    return p;
  }

  function askAgain() {
    asking = true;
    o.refresh();
  }

  return { state, prompt, note, askAgain, host: () => hostOf(current()?.url ?? o.url) };
}
