// The Dashboard view (#1406): the terminal dashboard's panels (`legion top`, `serve --tui`) in
// the page, from the admin routes. The header's Dashboard button opens it in place of the chat;
// the streams run only while it is open. The admin key is asked here and kept in sessionStorage
// (`legion.adminKey`), apart from the chat key; without one the chat key is sent (a server
// without --admin-key answers local callers with it). Data and rules: dashdata.js; streams:
// adminstream.js; drawing: here, with DOM nodes and SVG (no HTML strings).
import { follow } from "./adminstream.js";
import {
  Dash,
  LEVELS,
  duration,
  fixed,
  gb,
  gpuCell,
  gpuKey,
  gpuLabel,
  gpusTitle,
  layoutOf,
  levelRank,
  loadBand,
  ms,
  pct,
  specDepth,
  stepParts,
  tokens,
} from "./dashdata.js";
import { getSettings } from "./settings.js";

const KEY_STORE = "legion.adminKey";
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
let conn = { state: "idle", text: "" };
let refused = null; // the AdminError that stopped the streams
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

export const adminKey = () => sessionStorage.getItem(KEY_STORE) ?? "";

// ---------- Streams ----------

function start() {
  stop();
  refused = null;
  const ctrl = new AbortController();
  running = ctrl;
  const key = adminKey() || getSettings().apiKey.trim();
  setConn("connecting", "connecting");
  const down = (err, retry) => {
    if (retry == null) {
      refused = err;
      setConn("refused", "needs admin key");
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
  if (sessionStorage.getItem(VIEW_STORE) === "dashboard") open();
}

// ---------- Skeleton ----------
// A web page, not the terminal: a card grid. Headline cards on top, then slots and the
// throughput chart, the engine (KV, speculative, MoE, step), the hardware (GPUs, memory,
// links), the logs. Every card is redrawn per snapshot; chart hover is kept across redraws.

let chartWindow = "minute"; // "minute" (60 s) or "ten" (10 min)
const hover = new Map(); // chart id -> fraction along x, while the pointer is over it
let follow_ = true; // logs follow the tail

const card = (id, title, opts = {}, ...body) =>
  h(
    "section",
    { class: `dv-card ${opts.cls ?? ""}`, "data-card": id },
    title || opts.right ? h("header", {}, title ? h("h3", {}, title) : null, opts.right ?? null) : null,
    ...body,
  );
const setCard = (id, node) => view.querySelector(`[data-card="${id}"]`)?.replaceWith(node);
const chip = (text, cls = "", title) => h("span", { class: `dv-chip ${cls}`, title }, text);
const empty = (text) => h("p", { class: "dv-empty" }, text);
const info = (tip) => h("span", { class: "dv-info", title: tip, tabindex: "0", "aria-label": tip }, "i");

function build() {
  view.replaceChildren(
    h(
      "div",
      { class: "dv-top" },
      h("div", { class: "dv-title", "data-slot": "head" }),
      h(
        "div",
        { class: "dv-actions" },
        h("button", { type: "button", onclick: togglePause, title: "Freeze the numbers (rates start over after it)" }, paused ? "Resume" : "Pause"),
        h("button", { type: "button", onclick: () => (dash.resetMax(), schedule()), title: "Clear every max (the highest value since the page opened)" }, "Reset max"),
        h("button", { type: "button", onclick: showKeyForm }, "Admin key"),
        h("button", { type: "button", class: "dv-close", onclick: close, title: "Back to the chat" }, "Close"),
      ),
    ),
    h("div", { class: "dash-key", "data-slot": "key", hidden: true }),
    h("div", { class: "dv-kpis", "data-slot": "kpis" }),
    h(
      "div",
      { class: "dv-grid" },
      card("slots", "Slots", { cls: "wide" }),
      card("throughput", "Throughput", { cls: "wide" }),
      card("kv", "KV cache"),
      card("spec", "Speculative decoding"),
      card("steps", "Engine step"),
      card("moe", "MoE experts"),
      card("gpus", "GPUs"),
      card("memory", "Memory bandwidth"),
      card("links", "Links"),
      logsCard(),
      helpCard(),
    ),
  );
  logsDirty = logsRedraw = true;
  schedule();
}

function togglePause(e) {
  paused = !paused;
  e.currentTarget.textContent = paused ? "Resume" : "Pause";
  if (!paused) dash.restart(); // rates after a pause would span it
  schedule();
}

function showKeyForm() {
  const box = slot("key");
  const input = h("input", {
    type: "password",
    autocomplete: "off",
    spellcheck: "false",
    placeholder: "Admin key (legion serve --admin-key)",
    "aria-label": "Admin key",
  });
  input.value = adminKey();
  const save = (value) => {
    const v = value.trim();
    if (v) sessionStorage.setItem(KEY_STORE, v);
    else sessionStorage.removeItem(KEY_STORE);
    box.hidden = true;
    start();
  };
  box.replaceChildren(
    h(
      "form",
      { onsubmit: (e) => (e.preventDefault(), save(input.value)) },
      refused
        ? h("p", { class: "dash-refused", role: "alert" }, needsKeyText())
        : h("p", {}, "The stats and logs need the server's admin key when it has one. Kept for this tab only, apart from the chat's API key."),
      h(
        "div",
        { class: "dash-key-row" },
        input,
        h("button", { type: "submit" }, "Connect"),
        h("button", { type: "button", onclick: () => save("") }, "Forget"),
      ),
    ),
  );
  box.hidden = false;
  input.focus();
}

function needsKeyText() {
  const what =
    refused.status === 401
      ? adminKey()
        ? "That admin key was not accepted"
        : "This server needs an admin key"
      : "Not allowed";
  return `${what} (HTTP ${refused.status}: ${refused.message}).`;
}

// ---------- Drawing ----------

function render() {
  frame = 0;
  if (view.hidden) return;
  if (refused && slot("key").hidden) showKeyForm();
  const s = dash.snap;
  drawHead(s);
  drawKpis(s);
  drawSlots(s);
  drawThroughput(s);
  drawKv(s);
  drawSpec(s);
  drawSteps();
  drawMoe(s);
  drawGpus(s);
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
      h("div", { class: "dv-sub" }, refused ? "the stats need the server's admin key" : "waiting for the first snapshot"),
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

/** A line chart with a y grid and hover: `series` = [{ name, cls, data, unit, digits }]. */
function chart(id, series, secondsPerPoint) {
  const W = 600, H = 170, L = 44, R = 8, T = 8, B = 22;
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
    const pts = x.data.map((v, i) => `${px(i + off).toFixed(1)},${py(v).toFixed(1)}`);
    svg.append(
      h("svg:path", { d: `M${px(off)},${py(0)} L${pts.join(" L")} L${px(n - 1)},${py(0)} Z`, class: `area ${x.cls}` }),
      h("svg:polyline", { points: pts.join(" "), class: `line ${x.cls}` }),
    );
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
  const e = s.engine, l = s.latency;
  const dec = dash.series((p) => p.decode).minute;
  const pre = dash.series((p) => p.prefill).minute;
  const pm = (of, d) => `peak ${fixed(dash.peak(of), d)} · max ${fixed(dash.max(of), d)}`;
  slot("kpis").replaceChildren(
    kpi("Decode", fixed(dash.rates?.decodeTokS ?? 0, 1), "tok/s", pm("decode", 1), dec, "decode", "Generated tokens per second, all requests together. Peak: highest in the last 10 s; max: since this page opened."),
    kpi("Prefill", fixed(dash.prefill.tokS, 0), "tok/s", pm("prefill", 0), pre, "prefill", "Prompt tokens per second while prompts are being read."),
    kpi("Requests", String(e.running), "active", `${e.waiting} queued · ${e.prefilling} prefill · ${e.decoding} decode`, null, "reqs"),
    kpi("Time to first token", ms(l.ttft_p50_ms), "p50", `p95 ${ms(l.ttft_p95_ms)} · ITL p50 ${ms(l.itl_p50_ms)}`, null, "lat", `Over the last 5 minutes: ${l.ttft_samples} requests, ${l.itl_samples} tokens.`),
  );
}

/** One row per context slot. Uses the server's slots when it reports them (#1406 r2), else
 *  places the running requests in order and shows the rest free. */
const hasSlots = (s) => Array.isArray(s.slots) && s.slots.length > 0;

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
  const right = h("div", { class: "dv-legend" }, chip(`${count("busy")} busy`, "st-decode"), chip(`${count("warm")} warm`, "st-warm"), chip(`${count("free")} free`, "st-free"));
  setCard(
    "slots",
    card(
      "slots",
      "Slots",
      { cls: "wide", right },
      (() => { const g = h("div", { class: "dv-slots" }, tiles); g.style.setProperty("--n", String(Math.min(tiles.length, 4))); return g; })(),
      queued.length ? h("div", { class: "dv-queue" }, `${queued.length} queued: `, queued.map((q) => chip(`#${q.id} ${duration(q.age_ms / 1e3)}`))) : null,
      hasSlots(s) ? null : h("p", { class: "dv-note" }, "This server does not report its slots yet, so requests are listed in order: the real slot numbers and warm chats appear with the server update."),
    ),
  );
}

function drawThroughput(s) {
  const toggle = h(
    "div",
    { class: "dv-seg", role: "group", "aria-label": "Chart window" },
    [["minute", "60 s"], ["ten", "10 min"]].map(([k, t]) =>
      h("button", { type: "button", "aria-pressed": String(chartWindow === k), onclick: () => ((chartWindow = k), schedule()) }, t),
    ),
  );
  if (!s) return setCard("throughput", card("throughput", "Throughput", { cls: "wide", right: toggle }));
  const dec = dash.series((p) => p.decode)[chartWindow];
  const pre = dash.series((p) => p.prefill)[chartWindow];
  const step = chartWindow === "minute" ? 1 : 10;
  setCard(
    "throughput",
    card(
      "throughput",
      "Throughput",
      { cls: "wide", right: toggle },
      h("div", { class: "dv-chart-legend" }, h("span", {}, h("i", { class: "decode" }), "decode tok/s"), h("span", {}, h("i", { class: "prefill" }), "prefill tok/s")),
      chart("tp-dec", [{ name: "decode", cls: "decode", data: dec, unit: "tok/s", digits: 1 }], step),
      chart("tp-pre", [{ name: "prefill", cls: "prefill", data: pre, unit: "tok/s", digits: 0 }], step),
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
  const live = dash.rates?.acceptedPerStep ?? null;
  const total = sp.steps > 0 ? sp.accepted / sp.steps : null;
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
      h("div", { class: "dv-row big" }, h("b", { class: "decode" }, fixed(live, 2)), h("span", {}, "tokens accepted per step"), h("span", { class: "dim" }, `all ${fixed(total, 2)} · depth ${sp.mean_k.toFixed(1)}`)),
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
            h("div", { class: "dv-stats" }, stat("resident", `${e.expert_cache_slots} slots`, `${e.expert_cache_layers} layers`), stat("streamed", `${gb(r?.expertStreamGbS ?? 0)} GB/s`)),
          ]
        : h("div", { class: "dv-stats" }, stat("resident", "all experts", "no expert cache")),
    ),
  );
}

function drawSteps() {
  const r = dash.rates;
  if (!r) return setCard("steps", card("steps", "Engine step"));
  const parts = stepParts(r.stepUs);
  const total = parts.reduce((a, p) => a + p[1], 0);
  if (!r.stepUs.length || total <= 0) return setCard("steps", card("steps", "Engine step", {}, empty("no steps timed yet")));
  setCard(
    "steps",
    card(
      "steps",
      "Engine step",
      { right: h("span", { class: "dim" }, `${(total / 1000).toFixed(2)} ms per step`) },
      h("div", { class: "dv-stack" }, parts.map(([name, us, cls]) => h("div", { class: `part ${cls}`, style: { flexGrow: us }, title: `${name}: ${us.toFixed(0)} µs (${((us / total) * 100).toFixed(0)}%)` }))),
      h("div", { class: "dv-stack-legend" }, parts.map(([name, us, cls]) => h("span", {}, h("i", { class: cls }), name, h("b", {}, `${((us / total) * 100).toFixed(0)}%`)))),
      h("p", { class: "dv-note" }, "Host time on the engine thread; GPU kernels, attention and the TP exchange sit inside “step”."),
    ),
  );
}

function drawGpus(s) {
  const wide = (s?.gpus.length ?? 1) > 1 ? "wide" : "";
  if (!s) return setCard("gpus", card("gpus", "GPUs", { cls: wide }));
  const why = dash.hwMissing();
  if (why) return setCard("gpus", card("gpus", gpusTitle(s), { cls: wide }, empty(why)));
  const gib = (b) => (b / 2 ** 30).toFixed(1);
  const tiles = s.gpus.map((g) => {
    const k = gpuKey(g);
    const sm = g.sm_busy_pct;
    const vram = g.vram_used != null && g.vram_total != null ? g.vram_used / g.vram_total : null;
    const pk = dash.peak(`sm:${k}`);
    return h(
      "div",
      { class: "dv-gpu" },
      h("div", { class: "head" }, h("b", {}, gpuLabel(g)), h("span", { class: "name", title: g.name }, g.name ?? "")),
      h("div", { class: "dv-row" }, h("span", {}, "compute"), h("b", {}, pct(sm)), h("span", { class: "dim" }, `peak ${fixed(pk, 0)}%`)),
      meter(sm == null ? 0 : sm / 100, { peak: pk == null ? null : pk / 100 }),
      h(
        "div",
        { class: "dv-row" },
        h("span", {}, "VRAM"),
        h("b", {}, vram != null ? `${gib(g.vram_used)} / ${gib(g.vram_total)} GiB` : g.unified ? "unified" : "n/a"),
      ),
      vram != null ? meter(vram, { cls: "vram" }) : null,
      h(
        "div",
        { class: "dv-stats small" },
        stat("power", g.power_w == null ? "n/a" : `${g.power_w.toFixed(0)} W`, `max ${fixed(dash.max(`power:${k}`), 0)} W`),
        stat("memory busy", pct(g.mem_busy_pct), "share of time"),
        stat("clocks", g.sm_clock_mhz == null ? "n/a" : `${g.sm_clock_mhz} MHz`, g.mem_clock_mhz == null ? null : `mem ${g.mem_clock_mhz} MHz`),
      ),
    );
  });
  setCard("gpus", card("gpus", gpusTitle(s), { cls: wide }, h("div", { class: "dv-gpus" }, tiles)));
}

function drawMemory() {
  const s = dash.snap;
  if (!s) return setCard("memory", card("memory", "Memory bandwidth"));
  const why = dash.hwMissing();
  if (why) return setCard("memory", card("memory", "Memory bandwidth", {}, empty(why)));
  const dials = dash.memoryDials();
  if (!dials.length) return setCard("memory", card("memory", "Memory bandwidth", {}, empty("no local GPU")));
  const tiles = dials.map((d) => {
    const v = d.gpm ? d.measured : d.legion;
    const full = d.fullScale;
    const frac = full ? (v ?? 0) / full : null;
    const kind = d.gpm ? "measured (GPM)" : "estimated";
    const tip = d.gpm
      ? "Measured DRAM bandwidth from the GPU's performance counters."
      : `Estimated from the bytes Legion's steps must read (weights, KV) per second. This GPU has no bandwidth counter (NVIDIA exposes it on Hopper and newer).${d.busyPct != null ? ` "Memory busy" is the share of time the memory was doing anything, not how much of its bandwidth was used.` : ""}`;
    return h(
      "div",
      { class: "dv-dial" },
      gauge(frac, gb(v), full ? `of ${gb(full)} GB/s` : "GB/s", d.gpm ? "measured" : "estimate", full && d.peak != null ? d.peak / full : null),
      h("div", { class: "cap" }, h("b", {}, d.title), " ", chip(kind, d.gpm ? "st-decode" : "st-warm"), info(tip)),
      h(
        "div",
        { class: "dim" },
        `peak ${gb(d.peak)} · max ${gb(d.max)} GB/s`,
        !d.gpm && d.busyPct != null ? ` · busy ${d.busyPct.toFixed(0)}% of the time` : "",
        d.gpm ? ` · Legion ${gb(d.legion)}` : "",
      ),
    );
  });
  setCard("memory", card("memory", "Memory bandwidth", {}, h("div", { class: "dv-dials" }, tiles)));
}

function drawLinks() {
  const s = dash.snap;
  if (!s) return setCard("links", card("links", "Links"));
  const why = dash.hwMissing();
  if (why) return setCard("links", card("links", "Links", {}, empty(why)));
  const links = dash.links();
  if (!links.length) return setCard("links", card("links", "Links", {}, empty("no links reported")));
  const dir = (name, cls, v, peak, max, full) =>
    h(
      "div",
      { class: `dv-dir ${cls}` },
      h("span", { class: "d" }, name),
      meter(full ? (v ?? 0) / full : v > 0 ? 1 : 0, { cls: full ? null : "noscale", peak: full && peak != null ? peak / full : null }),
      h("span", { class: "v" }, `${gb(v)} GB/s`),
      h("span", { class: "m", title: "max since the page opened" }, `max ${gb(max)}`),
    );
  const rows = links.map((l) =>
    h(
      "div",
      { class: "dv-link", "data-kind": l.kind },
      h("div", { class: "head" }, h("b", {}, l.name), h("span", { class: "dim" }, l.fullScale == null ? "no full scale" : `${gb(l.fullScale)} GB/s each way`), l.detail ? h("span", { class: "dim" }, l.detail) : null),
      l.rx == null && l.tx == null
        ? [
            l.legion != null ? dir("Legion", "legion", l.legion, l.legionPeak, l.legionMax, l.fullScale) : null,
            h("div", { class: "dv-note" }, `RX/TX n/a: ${l.why}`),
          ]
        : [dir("RX", "rx", l.rx, l.rxPeak, l.rxMax, l.fullScale), dir("TX", "tx", l.tx, l.txPeak, l.txMax, l.fullScale)],
    ),
  );
  setCard("links", card("links", "Links", {}, h("div", { class: "dv-links" }, rows)));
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
    "Slots: one per --max-seqs. Busy slots run a request; warm slots keep a finished chat's context so its next message starts instantly; free slots are empty.",
    "Memory bandwidth: measured where the GPU has bandwidth counters (Hopper and newer, via GPM). Elsewhere it is estimated from the bytes Legion's steps read. “Memory busy” is the share of time the memory did anything, not a share of its bandwidth.",
    "Links: RX and TX against the link's speed each way; without a counter one bar shows Legion's own bytes. TP net counts Legion's own frames (no NIC counters).",
    "Hardware cards say n/a when NVML is missing or sees no GPU; unified memory (GB10) has no VRAM of its own.",
    "Access: this page reads /v1/stats/stream and /v1/logs/stream with the server's --admin-key; a server without one answers only its own machine.",
  ];
  return h("details", { class: "dv-card wide help" }, h("summary", {}, "How to read this page"), h("ul", {}, items.map((t) => h("li", {}, t))));
}
