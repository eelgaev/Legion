// The Dashboard view (#1406): the terminal dashboard's panels (`legion top`, `serve --tui`) in
// the page, from the admin routes. The header's Dashboard button opens it in place of the chat;
// the streams run only while it is open. The admin key lives in the settings dialog next to the
// chat's API key; without one the chat key is sent (a server without --admin-key answers local
// callers with it), and a refused key or a missing one covers the panels with a scrim pointing
// at the settings. Data and rules: dashdata.js; streams: adminstream.js; drawing: here, with
// DOM nodes and SVG (no HTML strings).
import {
  follow } from "./adminstream.js";
import {
  Dash,
  RECENT_KEEP,
  LEVELS,
  duration,
  fixed,
  gb,
  gpuCell,
  gpuKey,
  gpuLabel,
  gpusTitle,
  kindLabel,
  layoutOf,
  levelRank,
  loadBand,
  ms,
  msParts,
  pct,
  specDepth,
  stepParts,
  tokens,
  wallSeconds,
} from "./dashdata.js";
import { getSettings } from "./settings.js";
import { on } from "./bus.js";

const VIEW_STORE = "legion.view";
const INTERVAL_MS = 500;
/** Log lines drawn at most (the newest); the filter and search see all kept lines. */
const LOG_SHOWN = 500;
const SVG = "http://www.w3.org/2000/svg";

const app = document.querySelector("#app");
const view = document.querySelector("#dashboard");
const button = document.querySelector("#dashboard-button");

const dash = new Dash();
let running = null; // AbortController of the open streams
let paused = false;
let heldLogs = []; // done lines that landed while paused: they enter the list on Resume
let conn = { state: "idle", text: "" };
let refused = null; // the AdminError that stopped the streams
let lastKey = ""; // the key the open streams were started with (settings changes it)
let level = 3;
let search = "";
let logsDirty = true;
let logsRedraw = true; // a rebuilt panel or a filter change: draw even while paused
let frame = 0;

// ---------- DOM helpers ----------

/** An element with attributes (`style` object, `on*` handlers, others as attributes) and
 *  children (strings become text). `svg:` names make SVG elements. */
function h(tag, attrs = {}, ...children) {
  const el = tag.startsWith("svg:") ? document.createElementNS(SVG, tag.slice(4)) : document.createElement(tag);
  for (const [k, v] of Object.entries(attrs ?? {})) {
    if (v == null || v === false) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "style") Object.assign(el.style, v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) if (c != null && c !== false) el.append(c);
  return el;
}

const panel = (id, title, ...body) => h("section", { class: "dash-panel", "data-panel": id }, h("h3", {}, title), ...body);
const dim = (text) => h("span", { class: "dim" }, text);
const maxSpan = (text) => h("span", { class: "max" }, text);
const na = (text) => h("p", { class: "na" }, text);

function setPanel(id, node) {
  view.querySelector(`[data-panel="${id}"]`)?.replaceWith(node);
}

const slot = (name) => view.querySelector(`[data-slot="${name}"]`);

/** The key the streams send: the admin key from the settings, else the chat's API key (a server
 *  without --admin-key answers local callers with it). */
const dashboardKey = () => (getSettings().adminKey || "").trim() || (getSettings().apiKey || "").trim();

// ---------- Streams ----------

function start() {
  stop();
  refused = null;
  const ctrl = new AbortController();
  running = ctrl;
  heldLogs = []; // a reconnect replays the ring: nothing to catch up from the freeze
  const key = dashboardKey();
  lastKey = key;
  setConn("connecting", "connecting");
  const down = (err, retry) => {
    if (retry == null) {
      refused = err;
      setConn("refused", err.status === 403 ? "key not accepted" : "needs admin key");
      ctrl.abort();
    } else {
      setConn("down", `disconnected: ${err.message} (retry in ${(retry / 1000).toFixed(1)} s)`);
    }
  };
  follow(`/v1/stats/stream?interval_ms=${INTERVAL_MS}`, {
    key,
    signal: ctrl.signal,
    silenceMs: 10000,
    onOpen: () => setConn("live", "live"),
    onEvent: (s) => {
      if (paused) return;
      dash.push(s);
      schedule();
    },
    onDown: down,
  });
  let reset = true; // a new connection sends the server's whole ring again
  follow("/v1/logs/stream", {
    key,
    signal: ctrl.signal,
    onOpen: () => (reset = true),
    onEvent: (line) => {
      if (paused) {
        // Frozen views must stay consistent: a line pushed now would move the finished list
        // under a snapshot that still shows the row running. Buffer it for Resume instead.
        heldLogs.push({ line, reset });
        reset = false;
        return;
      }
      dash.pushLogs([line], reset);
      reset = false;
      logsDirty = true;
      schedule();
    },
    onDown: (err, retry) => {
      if (retry == null) down(err, retry);
      reset = true;
    },
  });
}

function stop() {
  running?.abort();
  running = null;
}

function setConn(state, text) {
  conn = { state, text };
  schedule();
}

function schedule() {
  if (!frame) frame = requestAnimationFrame(render);
}

// ---------- Open / close ----------

function open() {
  app.dataset.view = "dashboard";
  view.hidden = false;
  button.setAttribute("aria-pressed", "true");
  sessionStorage.setItem(VIEW_STORE, "dashboard");
  build();
  start();
}

function close() {
  stop();
  delete app.dataset.view;
  view.hidden = true;
  button.setAttribute("aria-pressed", "false");
  sessionStorage.removeItem(VIEW_STORE);
}

export function initDashboard() {
  button.addEventListener("click", () => (view.hidden ? open() : close()));
  // A chat picked or started in the sidebar brings the chat back.
  const back = () => !view.hidden && close();
  document.querySelector("#new-chat").addEventListener("click", back);
  document.querySelector("#conversations").addEventListener("click", back);
  addEventListener("hashchange", back);
  // The streams' key lives in the settings dialog; saving it there reconnects an open panel.
  on("settings", () => {
    // A changed key always reconnects; while refused, saving reconnects even the same key
    // (typing the admin key back unchanged after a rejection is the common retry).
    if (!view.hidden && (dashboardKey() !== lastKey || refused != null)) start();
  });
  if (sessionStorage.getItem(VIEW_STORE) === "dashboard") open();
}

// ---------- Skeleton ----------
// A web page, not the terminal: a card grid. Headline cards on top (the two throughput series
// live in the Decode and Prefill cards), then slots, the engine (KV, speculative, MoE, step),
// the hardware (GPUs, memory, links), the logs. Every card is redrawn per snapshot; chart hover
// is kept across redraws. The Slots card toggles between the slot tiles and the request list.

let chartWindow = "minute"; // "minute" (60 s) or "ten" (10 min)
const hover = new Map(); // chart id -> fraction along x, while the pointer is over it
const chartEls = new Map(); // chart id -> the wrap of the last draw, for the pointer tests below
let pointer = { x: -1, y: -1 }; // last pointer position, for deciding whether a hover is stale
// A redraw replaces every card, so a chart the pointer sits over is a new element each
// second and never sees a pointerleave. The tip is therefore re-checked against the live
// element (in chart) and against the pointer position here, and dropped when either says
// the pointer is gone: without this, leaving a card mid-hover left the tip on screen.
document.addEventListener(
  "pointermove",
  (e) => {
    pointer = { x: e.clientX, y: e.clientY };
    let changed = false;
    for (const [id, el] of chartEls) {
      if (!hover.has(id)) continue;
      const r = el.isConnected ? el.getBoundingClientRect() : null;
      const inside = r && pointer.x >= r.left && pointer.x <= r.right && pointer.y >= r.top && pointer.y <= r.bottom;
      if (!inside) (hover.delete(id), (changed = true));
    }
    if (changed) schedule();
  },
  { passive: true },
);
let follow_ = true; // logs follow the tail
let slotsView = "slots"; // the Slots card: "slots" tiles or the "requests" list
let finishedPage = 0; // the page of the finished list the requests view shows

const card = (id, title, opts = {}, ...body) =>
  h(
    "section",
    { class: `dv-card ${opts.cls ?? ""}`, "data-card": id },
    title || opts.right ? h("header", {}, title ? h("h3", {}, title) : null, opts.right ?? null) : null,
    ...body,
  );
// The column count for n tiles that keeps the rows as even as possible at up to four
// across: 6 slots make 3+3, 8 GPUs make 4+4, rather than 4+2.
const evenCols = (n) => (n <= 1 ? 1 : Math.ceil(n / Math.ceil(n / 4)));
const setCard = (id, node) => view.querySelector(`[data-card="${id}"]`)?.replaceWith(node);
const chip = (text, cls = "", title) => h("span", { class: `dv-chip ${cls}`, title }, text);
const empty = (text) => h("p", { class: "dv-empty" }, text);
// ⓘ badge with a translucent floating tip. The tip is centred under the
// badge; when that would push it past the edge of its clipping card or the
// viewport, it is slid back in. Clamping to the card matters because the
// tiles clip overflow: a tip measured only against the viewport can still
// sit half outside its own card and get cut off there.
const info = (tip) => {
  const pop = h("span", { class: "dv-pop", "aria-hidden": "true" }, tip);
  const badge = h("span", { class: "dv-info", tabindex: "0", "aria-label": tip }, pop);
  const clamp = () => {
    pop.style.translate = "-50% 0";
    // Measure while visible: the CSS shows the tip on :hover / :focus-visible,
    // which may not have applied yet when this handler runs.
    const wasHidden = getComputedStyle(pop).display === "none";
    if (wasHidden) pop.style.display = "block";
    const r = pop.getBoundingClientRect();
    if (wasHidden) pop.style.display = "";
    // The box the tip must stay inside: the nearest overflow-clipping ancestor
    // intersected with the viewport (whichever is tighter on each side).
    let left = 8;
    let right = window.innerWidth - 8;
    for (let n = badge.parentElement; n; n = n.parentElement) {
      const ov = getComputedStyle(n);
      if (ov.overflowX === "visible" && ov.overflowY === "visible") continue;
      const b = n.getBoundingClientRect();
      left = Math.max(left, b.left + 8);
      right = Math.min(right, b.right - 8);
      if (left >= right) break; // a degenerate band: keep the viewport bounds
    }
    const over_l = left - r.left;
    const over_r = r.right - right;
    if (over_l > 0) pop.style.translate = `calc(-50% + ${over_l}px) 0`;
    else if (over_r > 0) pop.style.translate = `calc(-50% - ${over_r}px) 0`;
  };
  badge.addEventListener("pointerenter", clamp);
  badge.addEventListener("focus", clamp);
  return badge;
};

function build() {
  slotsView = "slots"; // a rebuild (reopening the dashboard) starts at the cards
  finishedPage = 0;
  view.replaceChildren(
    h(
      "div",
      { class: "dv-top" },
      h("div", { class: "dv-title", "data-slot": "head" }),
      h(
        "div",
        { class: "dv-actions" },
        h("button", { type: "button", "data-slot": "pause", onclick: togglePause, title: "Freeze the numbers (rates start over after it)" }, paused ? "Resume" : "Pause"),
        h("button", { type: "button", onclick: () => (dash.reset(), logsDirty = logsRedraw = true, schedule()), title: "Start every accumulated figure over: maxes, peaks, the history behind the charts, the logs, the finished requests" }, "Reset"),
      ),
    ),
    h(
      "div",
      { class: "dv-main", "data-slot": "main" },
      h("div", { class: "dv-kpis", "data-slot": "kpis" }),
      h(
        "div",
        { class: "dv-grid" },
        card("slots", "Slots", { cls: "wide" }),
        card("kv", "KV cache"),
        card("spec", "Speculative decoding"),
        card("moe", "MoE experts"),
        card("conv", "Cold tier"),
        card("gpus", "GPUs"),
        card("ram", "Host memory", { cls: "wide" }),
        card("memory", "Memory bandwidth"),
        card("links", "Links"),
        logsCard(),
        helpCard(),
      ),
    ),
  );
  logsDirty = logsRedraw = true;
  schedule();
}

function togglePause(e) {
  paused = !paused;
  if (e && e.currentTarget) e.currentTarget.textContent = paused ? "Resume" : "Pause";
  if (!paused) {
    for (const { line, reset } of heldLogs) dash.pushLogs([line], reset);
    heldLogs = [];
    dash.restart(); // rates after a pause would span it
    build(); // the frozen SVG scales fit the pause-time range: rebuild with live ones
    return;
  }
  schedule();
}

// A blocked panel: the scrim over the cards, pointing at the settings dialog for the key.
function keyScrim(title, note) {
  return h(
    "div",
    { class: "dv-veil" },
    h(
      "div",
      { class: "dv-veil-box" },
      h("b", {}, title),
      h("p", {}, note),
      h("button", { type: "button", onclick: () => document.querySelector("#settings-button").click() }, "Open settings"),
    ),
  );
}

/** Whether the panels are blocked on the key: the streams were refused, or no admin key is set
 *  and the streams are not live yet (a keyless server lets the chat key through, and once the
 *  first snapshot arrives there is nothing to point at). */
const keyBlocked = () =>
  refused != null || (!dashboardKey() && (conn.state === "idle" || conn.state === "connecting"));

/** The scrim over the cards while the key is missing or wrong; gone the moment a stream lives. */
function drawScrim() {
  const main = slot("main");
  if (!main) return;
  let now = null;
  if (refused != null) {
    now = keyScrim(
      refused.status === 403 ? "The key was refused" : "Admin key refused",
      `The server rejected the key for the stats and logs streams: ${refused.message}. Set the server's --admin-key in Settings, next to the chat's API key.`,
    );
  } else if (keyBlocked()) {
    now = keyScrim("Admin key needed", "The stats and logs streams need the server's --admin-key. Set it in Settings, next to the chat's API key.");
  }
  const here = main.querySelector(".dv-veil");
  if (!now) {
    here?.remove();
    return;
  }
  if (here) here.replaceWith(now);
  else main.append(now);
}

// ---------- Drawing ----------

function render() {
  frame = 0;
  if (view.hidden) return;
  drawScrim();
  const s = dash.snap;
  drawHead(s);
  drawKpis(s);
  drawSlots(s);
  drawKv(s);
  drawSpec(s);
  drawMoe(s);
  drawConv(s);
  drawGpus(s);
  drawRam(s);
  drawMemory();
  drawLinks();
  if (logsDirty && (!paused || logsRedraw)) drawLogs(); // paused: new lines wait for Resume
}

function drawHead(s) {
  const state = paused ? "paused" : conn.state;
  const pill = h("span", { class: "dv-conn", "data-state": state, title: conn.text }, h("i"), paused ? "paused" : conn.state === "live" ? "live" : conn.text);
  if (!s) {
    slot("head").replaceChildren(
      h("div", { class: "dv-model" }, h("b", {}, "Legion"), pill),
      h("div", { class: "dv-sub" }, refused ? `the streams refused the key: ${refused.message}` : "waiting for the first snapshot"),
    );
    return;
  }
  const hd = s.header;
  const spec = !hd.spec || hd.spec === "none" ? null : `${hd.spec} ${specDepth(hd.spec_k)}`;
  slot("head").replaceChildren(
    h("div", { class: "dv-model" }, h("b", {}, hd.model), hd.quant ? chip(hd.quant, "quant") : null, pill),
    h(
      "div",
      { class: "dv-sub" },
      chip(`${hd.gpus} GPU${hd.gpus === 1 ? "" : "s"} · ${layoutOf(hd)}`, "", hd.devices.join(", ")),
      chip(`ctx ${tokens(hd.ctx_size)}`),
      chip(`${hd.max_seqs} slots`),
      spec ? chip(spec) : null,
      chip(`up ${duration(s.uptime_s)}`),
      h("span", { class: "dv-version" }, hd.version),
    ),
  );
}

// ---------- Charts ----------

/** An area sparkline (no axes) of `data`, scaled to `top`. */
function spark(data, cls, top) {
  const n = data.length;
  const svg = h("svg:svg", { viewBox: "0 0 100 30", preserveAspectRatio: "none", class: `dv-spark ${cls}`, "aria-hidden": "true" });
  if (n < 2) return svg;
  const m = Math.max(top ?? Math.max(...data), 1e-9);
  const pts = data.map((v, i) => `${((i / (n - 1)) * 100).toFixed(2)},${(29 - ((v ?? 0) / m) * 27).toFixed(2)}`);
  svg.append(h("svg:path", { d: `M0,30 L${pts.join(" L")} L100,30 Z`, class: "area" }), h("svg:polyline", { points: pts.join(" "), class: "line" }));
  return svg;
}

/** A line chart with a y grid and hover: `series` = [{ name, cls, data, unit, digits }].
 *  `w` is the viewBox width: pass the card's pixel width so the drawn height stays ~170 px
 *  whether the chart fills a wide card or shares one (the tiles are 600 by default). */
function chart(id, series, secondsPerPoint, w) {
  const W = w ?? 600, H = 170, L = 44, R = 8, T = 8, B = 22;
  const n = Math.max(...series.map((x) => x.data.length), 0);
  const svg = h("svg:svg", { viewBox: `0 0 ${W} ${H}`, class: "dv-chart", role: "img", "aria-label": series.map((x) => x.name).join(" and ") });
  const top = niceTop(Math.max(1, ...series.flatMap((x) => x.data.map((v) => v ?? 0))));
  for (let i = 0; i <= 4; i++) {
    const y = T + ((H - T - B) * i) / 4;
    svg.append(h("svg:line", { x1: L, x2: W - R, y1: y, y2: y, class: "grid" }), h("svg:text", { x: L - 6, y: y + 4, class: "ylab" }, compact(top * (1 - i / 4))));
  }
  const span = Math.max(n - 1, 1) * secondsPerPoint;
  for (const [f, t] of [[0, `-${duration(span)}`], [1, "now"]]) svg.append(h("svg:text", { x: L + f * (W - L - R), y: H - 6, class: `xlab ${f ? "end" : ""}` }, t));
  const px = (i) => L + (n <= 1 ? 1 : i / (n - 1)) * (W - L - R);
  const py = (v) => T + (H - T - B) * (1 - (v ?? 0) / top);
  for (const x of series) {
    if (x.data.length < 2) continue;
    const off = n - x.data.length;
    const pts = x.data.map((v, i) => (v == null ? null : `${px(i + off).toFixed(1)},${py(v).toFixed(1)}`));
    if (x.area !== false) svg.append(h("svg:path", { d: `M${px(off)},${py(0)} L${pts.filter((p) => p != null).join(" L")} L${px(n - 1)},${py(0)} Z`, class: `area ${x.cls}` }));
    // A null samples nothing (a link with no counter of any kind): it breaks the line into
    // runs instead of drawing it along the baseline, where a real zero and a gap would
    // be indistinguishable.
    let run = [];
    const flush = () => { if (run.length > 1) svg.append(h("svg:polyline", { points: run.join(" "), class: `line ${x.cls}` })); run = []; };
    for (const p of pts) { if (p == null) flush(); else run.push(p); }
    flush();
  }
  const wrap = h("div", { class: "dv-chart-wrap" }, svg);
  if (n === 0) {
    wrap.append(h("div", { class: "dv-chart-empty" }, "collecting history…"));
    return wrap;
  }
  const f = hover.get(id);
  if (f != null && n > 1) {
    const i = Math.round(f * (n - 1));
    svg.append(h("svg:line", { x1: px(i), x2: px(i), y1: T, y2: H - B, class: "cursor" }));
    for (const x of series) {
      const v = x.data[i - (n - x.data.length)];
      if (v != null) svg.append(h("svg:circle", { cx: px(i), cy: py(v), r: 3.5, class: `dot ${x.cls}` }));
    }
    const ago = (n - 1 - i) * secondsPerPoint;
    wrap.append(
      h(
        "div",
        { class: "dv-tip", style: { left: `${(px(i) / W) * 100}%` } },
        h("div", { class: "when" }, ago === 0 ? "now" : `${duration(ago)} ago`),
        series.map((x) => {
          const v = x.data[i - (n - x.data.length)];
          return h("div", {}, h("i", { class: x.cls }), `${x.name} `, h("b", {}, v == null ? "n/a" : `${v.toFixed(x.digits ?? 1)} ${x.unit}`));
        }),
      ),
    );
  }
  const track = (e) => {
    const r = svg.getBoundingClientRect();
    const x = ((e.clientX - r.left) / r.width) * W;
    hover.set(id, Math.min(Math.max((x - L) / (W - L - R), 0), 1));
    schedule();
  };
  wrap.addEventListener("pointermove", track);
  wrap.addEventListener("pointerleave", () => (hover.delete(id), schedule()));
  chartEls.set(id, wrap);
  // Once laid out: slide the tip back inside its card (the tiles clip overflow, so a tip
  // centred on a late point is cut off at the right edge), and drop the hover if the
  // pointer has in fact left — a redraw cannot see a leave that happened between draws.
  requestAnimationFrame(() => {
    const tip = wrap.querySelector(".dv-tip");
    if (!tip) return;
    const b = wrap.getBoundingClientRect();
    if (!b.width) return;
    if (!(pointer.x >= b.left && pointer.x <= b.right && pointer.y >= b.top && pointer.y <= b.bottom)) {
      hover.delete(id);
      schedule();
      return;
    }
    const r = tip.getBoundingClientRect();
    const over_l = b.left + 6 - r.left;
    const over_r = r.right - (b.right - 6);
    if (over_l > 0) tip.style.translate = `calc(-50% + ${over_l.toFixed(0)}px) 0`;
    else if (over_r > 0) tip.style.translate = `calc(-50% - ${over_r.toFixed(0)}px) 0`;
  });
  return wrap;
}

function niceTop(v) {
  const p = 10 ** Math.floor(Math.log10(v));
  for (const m of [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) if (m * p >= v) return m * p;
  return 10 * p;
}
const compact = (v) => (v >= 10000 ? `${(v / 1000).toFixed(0)}k` : v >= 1000 ? `${(v / 1000).toFixed(1)}k` : v >= 10 ? v.toFixed(0) : v.toFixed(1));

/** A horizontal meter: `frac` 0-1 filled, optional peak marker, coloured by load unless `cls`. */
function meter(frac, { cls, peak, title } = {}) {
  const f = Math.min(Math.max(frac ?? 0, 0), 1);
  const fill = h("div", { class: `fill ${cls ?? ""}`, style: { width: `${(f * 100).toFixed(1)}%` } });
  if (!cls) fill.style.background = loadColor(f);
  const m = h("div", { class: "dv-meter", title }, fill);
  if (peak != null) m.append(h("div", { class: "peak", style: { left: `${(Math.min(Math.max(peak, 0), 1) * 100).toFixed(1)}%` } }));
  return m;
}

function loadColor(frac) {
  const band = loadBand(frac);
  return `color-mix(in oklab, var(--load-${band.from}) ${((1 - band.t) * 100).toFixed(0)}%, var(--load-${band.to}))`;
}

/** A 240-degree arc gauge with the value in the middle. */
function gauge(frac, big, unit, cls, peakFrac) {
  const R = 42, C = 50;
  const arc = (a0, a1) => {
    const p = (a) => [C + R * Math.cos(a), C + R * Math.sin(a)];
    const [x0, y0] = p(a0), [x1, y1] = p(a1);
    return `M${x0.toFixed(2)},${y0.toFixed(2)} A${R},${R} 0 ${a1 - a0 > Math.PI ? 1 : 0} 1 ${x1.toFixed(2)},${y1.toFixed(2)}`;
  };
  const a0 = (150 * Math.PI) / 180, sweep = (240 * Math.PI) / 180;
  const f = Math.min(Math.max(frac ?? 0, 0), 1);
  const svg = h("svg:svg", { viewBox: "0 0 100 88", class: `dv-gauge ${cls}`, "aria-hidden": "true" }, h("svg:path", { d: arc(a0, a0 + sweep), class: "track" }));
  if (f > 0.002) svg.append(h("svg:path", { d: arc(a0, a0 + sweep * f), class: "value", style: { stroke: cls ? null : loadColor(f) } }));
  if (peakFrac != null) {
    const a = a0 + sweep * Math.min(Math.max(peakFrac, 0), 1);
    svg.append(h("svg:line", { x1: C + (R - 7) * Math.cos(a), y1: C + (R - 7) * Math.sin(a), x2: C + (R + 7) * Math.cos(a), y2: C + (R + 7) * Math.sin(a), class: "peak" }));
  }
  svg.append(h("svg:text", { x: C, y: C + 4, class: "big" }, big), h("svg:text", { x: C, y: C + 17, class: "unit" }, unit));
  return svg;
}

// ---------- Cards ----------

function kpi(label, value, unit, sub, sparkData, cls, tip) {
  return h(
    "div",
    { class: `dv-kpi ${cls}` },
    h("div", { class: "label" }, label, tip ? info(tip) : null),
    h("div", { class: "value" }, h("b", {}, value), unit ? h("span", {}, unit) : null),
    h("div", { class: "sub" }, sub),
    sparkData ? spark(sparkData, cls) : null,
  );
}

function drawKpis(s) {
  if (!s) return slot("kpis").replaceChildren();
  const l = s.latency;
  const pm = (of, d) => `peak ${fixed(dash.peak(of), d)} · max ${fixed(dash.max(of), d)}`;
  const step = chartWindow === "minute" ? 1 : 10;
  const dec = dash.series((p) => p.decode)[chartWindow];
  const pre = dash.series((p) => p.prefill)[chartWindow];
  slot("kpis").replaceChildren(
    bigKpi("Decode (TG)", fixed(dash.decode.tokS, 1), "tok/s", pm("decode", 1), "decode", "kpi-dec", dec, step, "Generated tokens per second, all requests together (TG). Peak: highest in the last 10 s; max: since this page opened."),
    bigKpi("Prefill (PP)", fixed(dash.prefill.tokS, 0), "tok/s", pm("prefill", 0), "prefill", "kpi-pre", pre, step, "Prompt tokens per second while prompts are being read (PP). The 60 s / 10 min switch is shared by every chart on the page."),
    ttftKpi(l),
    stepKpi(),
  );
}

/** The latency tile: the p50 as number and unit split, so the unit sits in the muted face
 *  like every other card instead of inside the mono headline. */
function ttftKpi(l) {
  const t = msParts(l.ttft_p50_ms);
  return h(
    "div",
    { class: "dv-kpi lat" },
    h("div", { class: "label" }, "Time to first token (TTFT)", info(`Over the last 5 minutes: ${l.ttft_samples} requests, ${l.itl_samples} tokens.`)),
    h("div", { class: "value" }, h("b", {}, t.n), h("span", {}, `${t.u} p50`)),
    h("div", { class: "sub" }, `p95 ${ms(l.ttft_p95_ms)} · ITL p50 ${ms(l.itl_p50_ms)}`),
  );
}

/** The Engine step tile in the headline row: the host phases of one step as a share of its
 *  wall time (the queue side kept from the old Requests tile), replacing the grid card. */
function stepKpi() {
  const r = dash.rates;
  const parts = r ? stepParts(r.stepUs) : [];
  const total = parts.reduce((a, p) => a + p[1], 0);
  // The bar is always there, empty or not: the tile's height must not change when the
  // timings arrive, or every card in the headline row jumps once.
  const stack = h(
    "div",
    { class: "dv-stack kpi" },
    total > 0
      ? parts.map(([name, us, cls]) => h("div", { class: `part ${cls}`, style: { flexGrow: us }, title: `${name}: ${((us / total) * 100).toFixed(0)}%` }))
      : h("div", { class: "part idle", style: { flexGrow: 1 } }),
  );
  const sub = total > 0 ? `${(1e6 / total).toFixed(0)} steps/s` : "no steps timed yet";
  const tip = "Wall time of one engine step split into host phases: the step body (kernels, attention and the TP exchange run inside it), the draft+verify pass, sampling and the host gaps between steps. The sub line is the step rate implied by the mean wall time.";
  return h(
    "div",
    { class: "dv-kpi step" },
    h("div", { class: "label" }, "Engine step", info(tip)),
    h("div", { class: "value" }, h("b", {}, total > 0 ? `${(total / 1000).toFixed(1)}` : "–"), h("span", {}, "ms")),
    h("div", { class: "sub" }, sub),
    stack,
  );
}

/** A headline card that carries its own line chart and the 60 s / 10 min switch: the two
 *  throughput series live here, no separate card. */
function bigKpi(label, value, unit, sub, cls, id, data, step, tip) {
  return h(
    "div",
    { class: `dv-kpi big ${cls}` },
    h("div", { class: "label" }, label, info(tip)),
    windowToggle(),
    h("div", { class: "value" }, h("b", {}, value), h("span", {}, unit)),
    h("div", { class: "sub" }, sub),
    h("div", { class: "dv-bigchart" }, chart(id, [{ name: label.split(" ")[0].toLowerCase(), cls, data, unit: "tok/s", digits: cls === "decode" ? 1 : 0 }], step, 480)),
  );
}

/** The wall-time bar: the queue, prefill and decode phases of one finished request, the
 *  segments at their true proportions (the queue in amber, prefill in cyan, decode in green). */
function wallBar(r) {
  const dec = r.seconds != null && r.prefill_s != null ? Math.max(r.seconds - r.prefill_s, 0) : null;
  const parts = [
    ["queue", r.queue_ms == null ? null : r.queue_ms / 1e3, "q"],
    ["prefill", r.prefill_s, "p"],
    ["decode", dec, "d"],
  ].filter(([, v]) => v != null && v > 0);
  const total = parts.reduce((s, [, v]) => s + v, 0);
  if (total <= 0) return h("div", { class: "dv-wall", title: "no phases reported" });
  return h(
    "div",
    { class: "dv-wall", title: `${duration(wallSeconds(r) ?? total)} wall` },
    parts.map(([name, v, cls]) => {
      const share = (v * 100) / total;
      const label = share >= 8 ? `${name} ${Math.round(share)}%` : "";
      return h("span", { class: cls, style: { flexGrow: String(v) }, title: `${name} ${duration(v)} (${share.toFixed(0)}%)` }, label);
    }),
  );
}

/** The finished requests, newest first, as the engine's own `request done` lines report them.
 *  The request view pages them RECENT_PAGE at a time (the pager sits on the Finished title row). */
const RECENT_PAGE = 10;
const RECENT_COLS = [
  ["#", ""],
  ["Prompt (cached)", ""],
  ["Gen", ""],
  ["PP/TG", "hide-narrow"],
  ["Wall s", "hide-narrow"],
  ["Split", ""],
];
const rcell = (text, cls = "") => h("span", { class: cls }, text);
const rnum = (v, fmt, cls = "") => rcell(v == null ? "n/a" : fmt(v), cls);

/** Wall seconds kept to a tenth: `7.9s`, `94.2s`, `2m05s` past a minute. */
const wallSec = (v) => (v == null ? "n/a" : v < 100 ? `${v.toFixed(1)}s` : duration(v));

function recentRows(rows) {
  const grid = (cls, cells) => h("div", { class: `dv-rrow ${cls}` }, cells.map(([t, c]) => rcell(t, c)));
  return h(
    "div",
    { class: "dv-recent dv-done" },
    grid("head", RECENT_COLS),
    ...rows.map((r) => {
      const cold = r.prompt - r.cached; // the tokens the prefix cache did not answer for
      const pp = r.prefill_s > 0 ? cold / r.prefill_s : null;
      return h(
        "div",
        { class: "dv-rrow" },
        rcell(`#${r.id}`),
        rcell(`${tokens(r.prompt)} (${pct(r.prompt > 0 ? (r.cached * 100) / r.prompt : null)})`),
        rnum(r.generated, (v) => String(Math.round(v))),
        rcell(`${pp == null ? "n/a" : compact(pp)}/${r.tg == null ? "n/a" : r.tg.toFixed(1)}`, "hide-narrow"),
        rnum(wallSeconds(r), wallSec, "hide-narrow"),
        wallBar(r),
      );
    }),
  );
}

function toggleSlotsView() {
  slotsView = slotsView === "slots" ? "requests" : "slots";
  finishedPage = 0; // each visit starts at the newest page
  schedule();
}

/** The live half of the request view: every in-flight and queued row of the snapshot. A queued
 *  row is not on a slot yet, so its row carries the wait; a running one carries its slot. */
const LIVE_COLS = [
  ["#", ""],
  ["State", ""],
  ["Endpoint", "hide-narrow"],
  ["Prompt", ""],
  ["Generated", ""],
  ["TTFT", "hide-narrow"],
  ["tok/s", "hide-narrow"],
  ["On screen", ""],
];

function liveRows(s) {
  const slotOf = new Map((s.slots ?? []).filter((x) => x.request != null).map((x) => [x.request, x]));
  const groups = new Set((s.slots ?? []).map((x) => x.group)).size;
  const rows = s.requests
    .slice()
    .sort((a, b) => (a.state === "queued") - (b.state === "queued") || a.id - b.id); // running first, then the queue in arrival order
  const grid = (cls, cells) => h("div", { class: `dv-rrow ${cls}` }, cells.map(([t, c]) => rcell(t, c)));
  return h(
    "div",
    { class: "dv-recent" },
    grid("head", LIVE_COLS),
    ...rows.map((r) => {
      const x = slotOf.get(r.id);
      const queued = r.state === "queued";
      return h(
        "div",
        { class: "dv-rrow" },
        rcell(r.id == null ? "n/a" : `#${r.id}`),
        h("span", {}, chip(queued ? "queued" : x ? `slot ${groups > 1 ? `${x.group}.${x.slot}` : x.slot}` : r.state, `st-${r.state}`, queued ? "waiting for a slot" : undefined)),
        rcell(r.endpoint ?? "n/a", "hide-narrow"),
        rnum(r.prompt_tokens, tokens),
        rnum(r.generated, (v) => String(Math.round(v))),
        rnum(r.ttft_ms, (v) => ms(v), "hide-narrow"),
        rnum(r.tok_s, (v) => v.toFixed(1), "hide-narrow"),
        rcell(queued ? `waiting ${duration(r.age_ms / 1e3)}` : duration(r.age_ms / 1e3)),
      );
    }),
  );
}

/** One row per context slot. Uses the server's slots when it reports them (#1406 r2), else
 *  places the running requests in order and shows the rest free. */
const hasSlots = (s) => Array.isArray(s.slots) && s.slots.length > 0;

/** The body of the Slots card's requests view: the live rows (in flight and queued), then the
 *  finished ones the engine logged, newest first. Both empty only on a server with no traffic. */
function requestsRows(s) {
  const live = s.requests.length ? liveRows(s) : empty("Nothing in flight or queued right now.");
  const all = dash.recent.slice(-RECENT_KEEP).reverse();
  const pages = Math.max(1, Math.ceil(all.length / RECENT_PAGE));
  finishedPage = Math.min(Math.max(finishedPage, 0), pages - 1);
  const shown = all.slice(finishedPage * RECENT_PAGE, finishedPage * RECENT_PAGE + RECENT_PAGE);
  const done = all.length ? recentRows(shown) : empty("No request has finished since the logs were opened.");
  // The TG/PP line: what the engine has really computed (generated tokens, and prompt
  // tokens read — the server's counters exclude prefix-cache hits and revived chats) and
  // the live rates of both. This is the Decode/Prefill pair folded into the request view.
  const e = s.engine ?? {};
  const rt = dash.rates;
  const sum = (k, v, tip) => h("span", { class: "s", title: tip }, h("b", {}, k), " ", v);
  const head = h(
    "div",
    { class: "dv-rhead" },
    h("h4", {}, `In flight · ${s.requests.filter((r) => r.state !== "queued").length} running, ${s.requests.filter((r) => r.state === "queued").length} queued`),
    h(
      "div",
      { class: "dv-rsum" },
      sum("TG", tokens(e.generated_tokens ?? 0), "Tokens generated since the server booted, all requests together."),
      sum("PP", tokens(e.prompt_tokens ?? 0), "Prompt tokens actually read since boot: prefix-cache hits and revived chats are not counted."),
      sum("TG/s", rt ? fixed(dash.decode.tokS, 1) : "n/a", "Live aggregate decode rate."),
      sum("PP/s", rt ? fixed(rt.prefillTokS, 0) : "n/a", "Live aggregate prefill rate."),
    ),
  );
  return h(
    "div",
    { class: "dv-rview" },
    head,
    live,
    h(
      "div",
      { class: "dv-rhead" },
      h("h4", {}, `Finished · ${all.length}`),
      pages > 1
        ? h(
            "div",
            { class: "dv-rfin-nav" },
            h("button", { type: "button", class: "dv-recent-btn", disabled: finishedPage === 0, title: "Newer finished requests", onclick: () => { finishedPage--; schedule(); } }, "‹"),
            h("span", {}, `${finishedPage + 1} / ${pages}`),
            h("button", { type: "button", class: "dv-recent-btn", disabled: finishedPage >= pages - 1, title: "Older finished requests", onclick: () => { finishedPage++; schedule(); } }, "›"),
          )
        : null,
    ),
    done,
  );
}

function slotRows(s) {
  if (hasSlots(s)) {
    const byId = new Map(s.requests.map((q) => [q.id, q]));
    const groups = new Set(s.slots.map((x) => x.group)).size;
    return s.slots.map((x) => ({
      slot: groups > 1 ? `${x.group}.${x.slot}` : x.slot,
      state: x.state,
      tokens: x.context_tokens,
      idle_s: x.state === "warm" && x.age_ms != null ? x.age_ms / 1e3 : null,
      req:
        x.request == null
          ? null
          : (byId.get(x.request) ?? { id: x.request, prompt_tokens: x.prompt_tokens, generated: x.generated ?? 0, tok_s: x.tok_s, ttft_ms: x.ttft_ms, age_ms: x.age_ms ?? 0 }),
    }));
  }
  const running = s.requests.filter((r) => r.state !== "queued");
  const rows = running.map((r, i) => ({ slot: null, state: r.state, req: r }));
  for (let i = rows.length; i < s.header.max_seqs; i++) rows.push({ slot: null, state: "free" });
  return rows;
}

function drawSlots(s) {
  if (!s) return setCard("slots", card("slots", "Slots", { cls: "wide" }));
  if (slotsView === "requests") {
    const right = h(
      "div",
      { class: "dv-slot-right" },
      h("button", { type: "button", class: "dv-recent-btn", onclick: toggleSlotsView, title: "Back to the context slots" }, "Slots View"),
    );
    return setCard("slots", card("slots", "Requests", { cls: "wide", right }, requestsRows(s)));
  }
  const rows = slotRows(s);
  const ctx = s.header.ctx_size;
  const count = (st) => rows.filter((r) => (st === "busy" ? r.state === "prefill" || r.state === "decode" : r.state === st)).length;
  const queued = s.requests.filter((r) => r.state === "queued");
  const tiles = rows.slice(0, 64).map((r, i) => {
    const q = r.req;
    const held = r.tokens ?? (q ? (q.prompt_tokens ?? 0) + q.generated : 0);
    // Every tile is numbered. From a server that reports its slots the number is the engine's;
    // from an older one the running requests are placed in order (the note says so).
    const label = r.slot ?? i;
    const body =
      r.state === "free"
        ? [h("div", { class: "dv-slot-free" }, "ready for a new request")]
        : [
            h("div", { class: "ctx" }, meter(ctx ? held / ctx : 0, { cls: `st-${r.state}`, title: `${held} of ${ctx} tokens` }), h("span", {}, `${tokens(held)} / ${tokens(ctx)}`)),
            r.state === "warm"
              ? h(
                  "div",
                  { class: "facts" },
                  h("span", {}, "kept for the next message"),
                  q?.prompt_tokens != null ? h("span", {}, h("b", {}, tokens(q.prompt_tokens)), " in · ", h("b", {}, String(q.generated ?? 0)), " out") : null,
                  r.idle_s != null ? h("span", {}, "idle ", h("b", {}, duration(r.idle_s))) : null,
                )
              : h(
                  "div",
                  { class: "facts" },
                  h("span", {}, h("b", {}, q?.tok_s == null ? "–" : q.tok_s.toFixed(1)), " tok/s"),
                  h("span", {}, "TTFT ", h("b", {}, ms(q?.ttft_ms))),
                  h("span", {}, h("b", {}, tokens(q?.prompt_tokens ?? 0)), " in · ", h("b", {}, String(q?.generated ?? 0)), " out"),
                  h("span", {}, duration((q?.age_ms ?? 0) / 1e3)),
                ),
          ];
    return h(
      "div",
      { class: `dv-slot st-${r.state}` },
      h("div", { class: "head" }, h("span", { class: "n" }, `slot ${label}`), chip(r.state, `st-${r.state}`), q ? h("span", { class: "req", title: "request number (also in the logs)" }, `#${q.id}`) : null),
      ...body,
    );
  });
  const right = h(
    "div",
    { class: "dv-slot-right" },
    h("div", { class: "dv-legend" }, chip(`${count("busy")} busy`, "st-decode"), chip(`${count("warm")} warm`, "st-warm"), chip(`${count("free")} free`, "st-free")),
    h("button", { type: "button", class: "dv-recent-btn", onclick: toggleSlotsView, title: "All requests: in flight and queued, then the finished ones with their wall-time split" }, "Requests View"),
  );
  setCard(
    "slots",
    card(
      "slots",
      "Slots",
      { cls: "wide", right },
      (() => { const g = h("div", { class: "dv-slots" }, tiles); g.style.setProperty("--n", String(evenCols(tiles.length))); return g; })(),
      queued.length ? h("div", { class: "dv-queue" }, `${queued.length} queued: `, queued.map((q) => chip(`#${q.id} ${duration(q.age_ms / 1e3)}`))) : null,
      hasSlots(s) ? null : h("p", { class: "dv-note" }, "This server does not report its slots yet, so requests are listed in order: the real slot numbers and warm chats appear with the server update."),
    ),
  );
}

/** The 60 s / 10 min switch shared by every card with a chart; all of them follow one window. */
function windowToggle() {
  return h(
    "div",
    { class: "dv-seg", role: "group", "aria-label": "Chart window" },
    [["minute", "60 s"], ["ten", "10 min"]].map(([k, t]) =>
      h("button", { type: "button", "aria-pressed": String(chartWindow === k), onclick: () => ((chartWindow = k), schedule()) }, t),
    ),
  );
}

function stat(label, value, sub) {
  return h("div", { class: "dv-stat" }, h("div", { class: "label" }, label), h("div", { class: "value" }, value), sub ? h("div", { class: "sub" }, sub) : null);
}

function drawKv(s) {
  if (!s) return setCard("kv", card("kv", "KV cache"));
  const hd = s.header, e = s.engine;
  const used = e.kv_blocks_total > 0 ? e.kv_blocks_used / e.kv_blocks_total : null;
  const all = e.prompt_tokens + e.prefix_cache_hit_tokens;
  const hit = all > 0 ? (e.prefix_cache_hit_tokens * 100) / all : null;
  const warm = s.engine.warm ?? (hasSlots(s) ? s.slots.filter((x) => x.state === "warm").length : null);
  setCard(
    "kv",
    card(
      "kv",
      "KV cache",
      {},
      h("div", { class: "dv-row" }, h("span", {}, "blocks in use"), h("b", {}, `${e.kv_blocks_used} / ${e.kv_blocks_total}`), h("span", { class: "dim" }, pct(used == null ? null : used * 100))),
      meter(used),
      h(
        "div",
        { class: "dv-stats" },
        stat("VRAM", `${tokens(hd.kv_device_tokens)} tok`),
        stat("host", `${tokens(hd.kv_host_tokens)} tok`),
        stat("prefix hits", pct(hit), `${tokens(e.prefix_cache_hit_tokens)} tok reused`),
        stat("warm chats", warm == null ? "n/a" : String(warm), hd.kv_types ?? null),
      ),
    ),
  );
}

function drawSpec(s) {
  if (!s) return setCard("spec", card("spec", "Speculative decoding"));
  const hd = s.header, sp = s.engine.spec;
  if (!hd.spec || hd.spec === "none") return setCard("spec", card("spec", "Speculative decoding", {}, empty("off (no --spec)")));
  // The headline is the acceptance rate: what share of the drafts the target kept. The per-step
  // token count follows from it and the depth, so it is not worth its own number.
  const live = dash.rates?.acceptRate ?? null;
  const drafted = sp.by_position.reduce((a, [d]) => a + d, 0);
  const all = drafted > 0 ? Math.min(sp.by_position.reduce((a, [, ac]) => a + ac, 0) / drafted, 1) : null;
  const pos = sp.by_position.map(([d, a]) => (d > 0 ? a / d : null));
  const bars = h(
    "div",
    { class: "dv-bars" },
    pos.map((f, i) =>
      h(
        "div",
        { class: "b", title: f == null ? `draft ${i + 1}: no drafts yet` : `draft ${i + 1}: ${(f * 100).toFixed(0)}% accepted` },
        h("div", { class: "col" }, h("div", { class: "fill", style: { height: `${((f ?? 0) * 100).toFixed(0)}%` } })),
        h("span", {}, String(i + 1)),
      ),
    ),
  );
  setCard(
    "spec",
    card(
      "spec",
      "Speculative decoding",
      { right: chip(`${hd.spec} ${specDepth(hd.spec_k)}`) },
      h("div", { class: "dv-row big" }, h("b", { class: "decode" }, pct(live == null ? null : live * 100)), h("span", {}, "accepted"), h("span", { class: "dim" }, `all ${pct(all == null ? null : all * 100)} · depth ${fixed(dash.rates?.draftedPerStep ?? (sp.steps > 0 ? sp.drafted / sp.steps : null), 1)}`)),
      pos.length ? [h("div", { class: "dv-caption" }, "accepted by draft position"), bars] : empty("no drafts yet"),
    ),
  );
}

function drawMoe(s) {
  if (!s) return setCard("moe", card("moe", "MoE experts"));
  const hd = s.header, e = s.engine;
  if (hd.expert_mode == null && e.expert_cache_slots === 0) return setCard("moe", card("moe", "MoE experts", {}, empty("dense model: no experts")));
  const all = e.expert_cache_hits + e.expert_cache_misses;
  const total = all > 0 ? e.expert_cache_hits / all : null;
  const r = dash.rates;
  const live = r?.expertHitRate ?? null;
  setCard(
    "moe",
    card(
      "moe",
      "MoE experts",
      { right: hd.expert_mode ? chip(hd.expert_mode) : null },
      e.expert_cache_slots > 0
        ? [
            h("div", { class: "dv-row" }, h("span", {}, "cache hit rate"), h("b", {}, pct(live == null ? null : live * 100)), h("span", { class: "dim" }, `all ${pct(total == null ? null : total * 100)}`)),
            meter(live ?? total ?? 0, { cls: "good" }),
            h("div", { class: "dv-stats" }, stat("resident", `${e.expert_cache_slots} slots`, `${e.expert_cache_layers} layers`), stat("read (model bytes)", `${gb(r?.expertStreamGbS ?? 0)} GB/s`)),
          ]
        : h("div", { class: "dv-stats" }, stat("resident", "all experts", "no expert cache")),
    ),
  );
}

function drawConv(s) {
  if (!s) return setCard("conv", card("conv", "Cold tier"));
  const c = s.engine.conv_tier;
  if (!c) return setCard("conv", card("conv", "Cold tier", {}, empty("no --conv-disk tier")));
  const r = dash.rates;
  const cr = r?.conv;
  const gib = (b) => `${(b / 2 ** 30).toFixed(1)} GiB`;
  const over = c.cap_bytes > 0 && c.held_bytes > c.cap_bytes;
  const frac = c.cap_bytes > 0 ? c.held_bytes / c.cap_bytes : null;
  const cacheAll = (c.state_cache_hit ?? 0) + (c.state_cache_miss ?? 0);
  const disk = s.header?.conv_disk_desc;
  setCard(
    "conv",
    card(
      "conv",
      disk ? `Cold tier on ${disk}` : "Cold tier",
      { right: over ? chip("over cap", "bad") : null },
      h(
        "div",
        { class: "dv-row" },
        h("span", {}, "index held"),
        h("b", {}, gib(c.held_bytes)),
        h("span", { class: "dim" }, `of ${gib(c.cap_bytes)}`),
      ),
      meter(frac ?? 0, { cls: over ? "bad" : null, title: over ? "over cap: the next trim evicts least-recently-used entries" : undefined }),
      h(
        "div",
        { class: "dv-stats" },
        stat("revives", String(c.walks), `${c.chains_present} found on disk`),
        stat("hydrate", cr?.hydrateGbS != null ? `${gb(cr.hydrateGbS)} GB/s` : "-", cr?.hydrateBytesPerWalk ? `${gib(cr.hydrateBytesPerWalk)} per walk` : null),
        stat("disk read", cr?.diskReadGbS != null ? `${gb(cr.diskReadGbS)} GB/s` : "-", "whole device"),
        stat("disk write", cr?.diskWriteGbS != null ? `${gb(cr.diskWriteGbS)} GB/s` : "-", "whole device"),
        stat("state cache", gib(c.state_cache_bytes), cacheAll ? `${pct(((c.state_cache_hit ?? 0) / cacheAll) * 100)} all` : null),
        stat("writer queue", gib(c.pending_bytes), c.dumps_backpressured ? `${c.dumps_backpressured} backpressured` : null),
      ),
    ),
  );
}

function drawGpus(s) {
  const host = s?.host_gpus ?? [];
  const wide = (s?.gpus.length ?? 1) + host.length > 1 ? "wide" : "";
  if (!s) return setCard("gpus", card("gpus", "GPUs", { cls: wide }));
  const why = dash.hwMissing();
  if (why) return setCard("gpus", card("gpus", gpusTitle(s), { cls: wide }, empty(why)));
  const gib = (b) => (b / 2 ** 30).toFixed(1);
  const tile = (g, idle) => {
    const k = gpuKey(g);
    const sm = g.sm_busy_pct;
    const vram = g.vram_used != null && g.vram_total != null ? g.vram_used / g.vram_total : null;
    const pk = dash.peak(`sm:${k}`);
    return h(
      "div",
      { class: `dv-gpu${idle ? " idle" : ""}`, title: idle ? "The engine does not run on this GPU" : null },
      h(
        "div",
        { class: "head" },
        h("b", {}, gpuLabel(g)),
        g.numa_node == null ? null : h("span", { class: "dim", title: "NUMA node (sysfs)" }, `n${g.numa_node}`),
        h("span", { class: "name", title: g.name }, g.name ?? ""),
      ),
      h("div", { class: "dv-row" }, h("span", {}, "compute"), h("b", {}, pct(sm)), h("span", { class: "dim" }, `peak ${fixed(pk, 0)}%`)),
      meter(sm == null ? 0 : sm / 100, { peak: pk == null ? null : pk / 100 }),
      h(
        "div",
        { class: "dv-row" },
        h("span", {}, "VRAM"),
        h("b", {}, vram != null ? `${gib(g.vram_used)} / ${gib(g.vram_total)} GiB` : g.unified ? "unified" : "n/a"),
      ),
      vram == null
        ? null
        : g.vram_parts == null
          ? meter(vram, { cls: "vram" })
          : vramBar(g, gib),
      h(
        "div",
        { class: "dv-stats small" },
        stat("power", g.power_w == null ? "n/a" : `${g.power_w.toFixed(0)} W`, `max ${fixed(dash.max(`power:${k}`), 0)} W`),
        stat("memory busy", pct(g.mem_busy_pct), "share of time"),
        stat("clocks", g.sm_clock_mhz == null ? "n/a" : `${g.sm_clock_mhz} MHz`, g.mem_clock_mhz == null ? null : `mem ${g.mem_clock_mhz} MHz`),
      ),
    );
  };
  const tiles = [...s.gpus.map((g) => tile(g, false)), ...host.map((g) => tile(g, true))];
  const grid = h("div", { class: "dv-gpus" }, tiles);
  grid.style.setProperty("--n", String(evenCols(tiles.length)));
  const split = s.gpus.some((g) => g.vram_parts != null);
  setCard("gpus", card("gpus", gpusTitle(s), { cls: wide }, grid, split ? vramLegend() : null));
}

/** VRAM split by purpose: what Legion holds, what else holds, then the free track. */
const VRAM_PARTS = [
  ["weights", "w", "model weights"],
  ["kv", "kv", "KV cache"],
  ["states", "st", "recurrent states"],
  ["experts", "ex", "expert cache"],
  ["compute", "cp", "compute buffers"],
];
function vramBar(g, gib) {
  const used = g.vram_used;
  const p = g.vram_parts || {};
  const held = VRAM_PARTS.reduce((a, [k]) => a + (p[k] || 0), 0);
  const other = Math.max(used - held, 0);
  const total = g.vram_total;
  const seg = (cls, b, name) =>
    b > 0 ? h("div", { class: `seg ${cls}`, style: { flexGrow: b }, title: `${name}: ${gib(b)} GiB` }) : null;
  return h(
    "div",
    {
      class: "dv-vram",
      title: `Legion ${gib(held)} · other ${gib(other)} · free ${gib(Math.max(total - used, 0))} GiB of ${gib(total)}`,
    },
    [
      ...VRAM_PARTS.map(([k, cls, name]) => seg(cls, p[k] || 0, name)),
      seg("other", other, "other process"),
      seg("free", Math.max(total - used, 0), "free"),
    ]
  );
}
function vramLegend() {
  return h(
    "div",
    { class: "dv-chart-legend" },
    [
      ...VRAM_PARTS.map(([, cls, name]) => h("span", {}, h("i", { class: `v-${cls}` }), name)),
      h("span", {}, h("i", { class: "v-other" }), "other process"),
      h("span", {}, h("i", { class: "v-free" }), "free"),
    ]
  );
}

/** Host RAM split by holder: what Legion holds by use, what else holds, page cache, free.
 *  One row per NUMA node when sysfs reports them, one row for the host when it does not. */
const RAM_PARTS = [
  ["experts", "ex", "expert arena"],
  ["kv", "kv", "KV host tier"],
  ["states", "st", "saved states"],
  ["weights", "w", "host weights"],
  ["tp", "tp", "TP buffers"],
];
function drawRam(s) {
  const rows = s?.ram ?? [];
  if (!s) return setCard("ram", card("ram", "Host memory", { cls: "wide" }));
  if (!rows.length) return setCard("ram", card("ram", "Host memory", { cls: "wide" }, empty("host RAM not reported")));
  const gib = (b) => (b / 2 ** 30).toFixed(1);
  const partTotal = (p) => RAM_PARTS.reduce((a, [k]) => a + (p?.[k] || 0), 0);
  const bar = (r) => {
    const legion = partTotal(r.legion);
    const other = Math.max(r.total - r.free - r.cache - legion, 0);
    const seg = (cls, b, name, label) =>
      b > 0
      ? h("div", { class: `seg ${cls}`, style: { flexGrow: String(b) }, title: `${name}: ${gib(b)} GiB` }, label)
      : null;
    const share = (b) => (b * 100) / Math.max(r.total, 1);
    const label = (cls, b, name) => (share(b) >= 8 ? `${cls} ${Math.round(share(b))}%` : "");
    return h(
      "div",
      { class: "dv-ram", title: `Legion ${gib(legion)} · free ${gib(r.free)} of ${gib(r.total)} GiB` },
      [
        ...RAM_PARTS.map(([k, cls, name]) => seg(cls, r.legion?.[k] || 0, name, label(cls, r.legion?.[k] || 0, name))),
        seg("other", other, "other process", label("other", other)),
        seg("cache", r.cache, "page cache", label("cache", r.cache)),
        seg("free", r.free, "free", label("free", r.free)),
      ]
    );
  };
  const lone = rows.length === 1 && rows[0].node == null; // a single-node host: the whole machine
  const nodeName = (n) => (n == null ? (lone ? "RAM" : "unbound") : `node ${n}`);
  const grid = h(
    "div",
    { class: "dv-ramgrid" },
    rows.map((r) =>
      h(
        "div",
        { class: "dv-ramrow" },
        h("span", { class: "dv-ramname", title: r.node == null ? "the whole host (no NUMA split reported)" : "memory node (sysfs)" }, nodeName(r.node)),
        bar(r),
        h("span", { class: "dv-ramnum" }, `Legion ${gib(partTotal(r.legion))} / ${gib(r.total)} GiB`),
      )
    ),
  );
  setCard("ram", card("ram", "Host memory", { cls: "wide" }, grid, ramLegend()));
}
function ramLegend() {
  return h(
    "div",
    { class: "dv-chart-legend" },
    [
      ...RAM_PARTS.map(([, cls, name]) => h("span", {}, h("i", { class: `v-${cls}` }), name)),
      h("span", {}, h("i", { class: "v-other" }), "other process"),
      h("span", {}, h("i", { class: "r-cache" }), "page cache"),
      h("span", {}, h("i", { class: "r-free" }), "free"),
    ]
  );
}

function drawMemory() {
  const s = dash.snap;
  if (!s) return setCard("memory", card("memory", "Memory bandwidth", { cls: "wide" }));
  const why = dash.hwMissing();
  if (why) return setCard("memory", card("memory", "Memory bandwidth", { cls: "wide" }, empty(why)));
  const dials = dash.memoryDials();
  if (!dials.length) return setCard("memory", card("memory", "Memory bandwidth", { cls: "wide" }, empty("no local GPU")));
  const step = chartWindow === "minute" ? 1 : 10;
  const series = dials.map((d, i) => ({
    name: d.title,
    cls: `c${i % 8}`,
    area: false,
    unit: "GB/s",
    digits: 1,
    data: dash.series((p) => p.mem?.[d.key])[chartWindow],
  }));
  const legend = h(
    "div",
    { class: "dv-chart-legend" },
    series.map((x) => h("span", { title: dials.find((d) => d.title === x.name)?.gpm ? "measured (GPM)" : "estimated from Legion's bytes (no bandwidth counter on this GPU)" }, h("i", { class: x.cls }), x.name)),
  );
  setCard(
    "memory",
    card(
      "memory",
      "Memory bandwidth",
      { cls: "wide", right: windowToggle() },
      legend,
      chart("mem-bw", series, step, 1200),
      h("p", { class: "dv-note" }, "One line per GPU. Measured where the counters exist (GPM); estimated from the bytes Legion's steps must read where the GPU exposes no bandwidth counter (NVIDIA added it on Hopper)."),
    ),
  );
}

function drawLinks() {
  const s = dash.snap;
  if (!s) return setCard("links", card("links", "Links", { cls: "wide" }));
  const why = dash.hwMissing();
  if (why) return setCard("links", card("links", "Links", { cls: "wide" }, empty(why)));
  const links = dash.links();
  if (!links.length) return setCard("links", card("links", "Links", { cls: "wide" }, empty("no links reported")));
  const step = chartWindow === "minute" ? 1 : 10;
  // One chart per link kind (NVLink CPU, PCIe, ...), one line per GPU endpoint.
  const groups = new Map();
  for (const l of links) {
    if (!groups.has(l.kind)) groups.set(l.kind, []);
    groups.get(l.kind).push(l);
  }
  const charts = [...groups.entries()].map(([kind, ls]) => {
    const series = ls.map((l, i) => ({
      name: l.name.replace(` ${kindLabel(kind)}`, ""),
      cls: `c${i % 8}`,
      area: false,
      unit: "GB/s",
      digits: 1,
      data: dash.series((p) => p.lk?.[l.key])[chartWindow],
    }));
    const scale = ls.find((l) => l.fullScale != null)?.fullScale;
    return h(
      "div",
      {},
      h("div", { class: "dv-link-head" }, h("b", {}, kindLabel(kind)), h("span", { class: "dim" }, scale == null ? "no full scale" : `${gb(scale)} GB/s each way`)),
      chart(`lk-${kind}`, series, step, groups.size === 1 ? 1200 : 600),
    );
  });
  setCard(
    "links",
    card(
      "links",
      "Links",
      { cls: "wide", right: windowToggle() },
      h("div", { class: "dv-chart-pair" }, charts),
      h("p", { class: "dv-note" }, "Combined RX+TX per link, one line per endpoint. Where no hardware counter exists (C2C), the line is the model bytes Legion's steps must read over the link per second of step time; a remote rank's link has neither and draws no line."),
    ),
  );
}

// ---------- Logs ----------

function logsCard() {
  const chips = h(
    "div",
    { class: "dv-seg levels", role: "group", "aria-label": "Lowest log level shown" },
    LEVELS.map((name, i) =>
      h(
        "button",
        {
          type: "button",
          "data-level": i + 1,
          "aria-pressed": String(i + 1 === level),
          title: `${name} and more severe`,
          onclick: (e) => {
            level = i + 1;
            e.currentTarget.parentElement.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(Number(b.dataset.level) === level)));
            logsDirty = logsRedraw = true;
            schedule();
          },
        },
        name,
      ),
    ),
  );
  const input = h("input", { type: "search", placeholder: "Search logs", "aria-label": "Search logs", oninput: (e) => ((search = e.target.value), (logsDirty = logsRedraw = true), schedule()) });
  input.value = search;
  const followBtn = h(
    "button",
    {
      type: "button",
      class: "follow",
      "aria-pressed": String(follow_),
      title: "Keep the newest line in view",
      onclick: (e) => {
        follow_ = !follow_;
        e.currentTarget.setAttribute("aria-pressed", String(follow_));
        logsDirty = logsRedraw = true;
        schedule();
      },
    },
    "Follow",
  );
  return h(
    "section",
    { class: "dv-card wide logs", "data-card": "logs" },
    h("header", {}, h("h3", {}, "Logs"), h("span", { class: "dim", "data-slot": "logcount" })),
    h("div", { class: "dv-log-tools" }, chips, input, followBtn),
    h("div", { class: "dv-log", "data-slot": "logs", tabindex: "0", role: "log", "aria-label": "Server log" }),
  );
}

const clock = (t) => new Date(t).toLocaleTimeString([], { hour12: false });

function drawLogs() {
  logsDirty = logsRedraw = false;
  const list = slot("logs");
  if (!list) return;
  const lines = dash.visibleLogs(level, search);
  const shown = lines.slice(-LOG_SHOWN);
  list.replaceChildren(
    ...shown.map((l) =>
      h(
        "div",
        { class: "dv-line", "data-level": levelRank(l.level) },
        h("span", { class: "t" }, clock(l.time_ms)),
        h("span", { class: "lv" }, l.level),
        h("span", { class: "tg", title: l.target }, l.target.split("::").pop()),
        h("span", { class: "msg" }, l.message),
      ),
    ),
  );
  slot("logcount").textContent = lines.length > shown.length ? `newest ${shown.length} of ${lines.length}` : `${lines.length} lines`;
  if (follow_) list.scrollTop = list.scrollHeight;
}

// ---------- Help ----------

function helpCard() {
  const items = [
    "Peak: the highest value in the last 10 seconds. Max: the highest since this page opened (a server restart keeps it; Reset max clears it).",
    "Reset: every accumulated figure starts over — the maxes and peaks, the ten minutes of history behind the charts, the log lines, the finished list.",
    "Slots: one per --max-seqs. Busy slots run a request; warm slots keep a finished chat's context so its next message starts instantly; free slots are empty.",
    "Slots · Requests View: the card switches to all requests — every in-flight and queued row of the snapshot (a queued row carries its wait), then the finished ones as the engine logged them, with queue, prefill and decode splitting the wall-time bar.",
    "Memory bandwidth: measured where the GPU has bandwidth counters (Hopper and newer, via GPM). Elsewhere it is estimated from the bytes Legion's steps read. “Memory busy” is the share of time the memory did anything, not a share of its bandwidth.",
    "Links: RX and TX against the link's speed each way; without a counter one bar shows Legion's own bytes. TP net counts Legion's own frames (no NIC counters).",
    "Hardware cards say n/a when NVML is missing or sees no GPU; unified memory (GB10) has no VRAM of its own.",
    "Access: this page reads /v1/stats/stream and /v1/logs/stream with the server's --admin-key, set in the settings dialog next to the chat's API key; a server without one answers only its own machine.",
  ];
  return h("details", { class: "dv-card wide help" }, h("summary", {}, "How to read this page"), h("ul", {}, items.map((t) => h("li", {}, t))));
}
