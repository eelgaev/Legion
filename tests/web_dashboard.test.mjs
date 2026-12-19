// Run with: node --test tests/web_dashboard.test.mjs
// The web dashboard (#1406): its data rules (web/js/dashdata.js, the terminal dashboard's
// semantics: rates, 10 s peaks, maxes, n/a reasons) and its stream reader (web/js/adminstream.js:
// the key in the Authorization header, never in the URL; 401/403 stop, other failures retry).
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { AdminError, BACKOFF_MAX_MS, BACKOFF_START_MS, follow, nextBackoff, readEvents } from "../web/js/adminstream.js";
import { Dash, Hold, PEAK_HOLD_S, duration, gb, loadBand, ms, ratesBetween, stepParts, tokens } from "../web/js/dashdata.js";

const WEB = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "web");

// ---------- Snapshots ----------

const link = (o = {}) => ({
  kind: "pcie",
  detail: "PCIe 4.0 x16",
  full_scale_gb_s: 31.5,
  scale_source: "NVML",
  tx_bytes: 0,
  rx_bytes: 0,
  legion_rx_bytes: 0,
  legion_tx_bytes: 0,
  ...o,
});

const gpu = (o = {}) => ({
  index: 0,
  rank: 0,
  name: "NVIDIA GeForce RTX 4090",
  sm_busy_pct: 50,
  mem_busy_pct: 20,
  vram_used: 2 ** 30,
  vram_total: 24 * 2 ** 30,
  power_w: 200,
  sm_clock_mhz: 2500,
  mem_clock_mhz: 10500,
  unified: false,
  links: [link()],
  memory: { peak_gb_s: 1008, peak_source: "NVML", gpm_dram_pct: null, legion_bytes: 0, legion_seconds: 0 },
  ...o,
});

const phase = () => ({ device: 0, link: 0, experts_streamed: 0, kv_host: 0, seconds: 0, steps: 0 });

function snap(uptime, o = {}) {
  return {
    version: 1,
    uptime_s: uptime,
    time_ms: 0,
    header: {
      model: "m",
      quant: null,
      gpus: 1,
      tp: 0,
      stages: 1,
      devices: [],
      ctx_size: 4096,
      max_seqs: 4,
      spec: "none",
      spec_k: 0,
      kv_types: null,
      kv_device_tokens: 0,
      kv_host_tokens: 0,
      expert_mode: null,
      version: "0.1.0",
    },
    engine: {
      running: 0,
      prefilling: 0,
      decoding: 0,
      waiting: 0,
      prompt_tokens: 0,
      generated_tokens: 0,
      kv_blocks_used: 0,
      kv_blocks_total: 0,
      prefix_cache_hit_tokens: 0,
      expert_cache_hits: 0,
      expert_cache_misses: 0,
      expert_cache_slots: 0,
      expert_cache_layers: 0,
      spec: { drafted: 0, accepted: 0, steps: 0, mean_k: 0, by_position: [] },
      prefill: phase(),
      decode: phase(),
      draft: phase(),
      stages: [],
      step_phases: [],
      steps: 0,
      ...o.engine,
    },
    requests: [],
    latency: { ttft_p50_ms: null, ttft_p95_ms: null, ttft_samples: 0, itl_p50_ms: null, itl_p95_ms: null, itl_samples: 0 },
    hw: { sampling: true, reason: null },
    gpus: [gpu()],
    network: null,
    ranks: [],
    ...Object.fromEntries(Object.entries(o).filter(([k]) => k !== "engine")),
  };
}

// ---------- dashdata.js ----------

test("Hold keeps the highest value for 10 s, then lets a lower one through", () => {
  const h = new Hold();
  h.update(5, 0);
  h.update(9, 1);
  h.update(3, 2);
  assert.equal(h.value, 9);
  h.update(4, 1 + PEAK_HOLD_S); // 9 is exactly 10 s old: still held
  assert.equal(h.value, 9);
  h.update(2, 1.5 + PEAK_HOLD_S); // now older than 10 s: the next highest (4) takes over
  assert.equal(h.value, 4);
  h.update(12, 20);
  assert.equal(h.value, 12); // a higher value takes over at once
});

test("rates between snapshots: decode, links in GB/s, a missing counter stays null", () => {
  const a = snap(10, { engine: { generated_tokens: 100 }, gpus: [gpu({ links: [link({ rx_bytes: 0, tx_bytes: 0 }), link({ kind: "c2c", rx_bytes: null, tx_bytes: null })] })] });
  const b = snap(12, {
    engine: { generated_tokens: 300 },
    gpus: [gpu({ links: [link({ rx_bytes: 4e9, tx_bytes: 2e9, legion_rx_bytes: 1e9 }), link({ kind: "c2c", rx_bytes: null, tx_bytes: null, legion_rx_bytes: 2e9 })] })],
  });
  const r = ratesBetween(a, b);
  assert.equal(r.decodeTokS, 100);
  assert.deepEqual([r.links[0][0].rx, r.links[0][0].tx, r.links[0][0].legion], [2, 1, 0.5]);
  assert.equal(r.links[0][1].rx, null);
  assert.equal(r.links[0][1].legion, 1);
});

test("counters that go backwards read 0", () => {
  const r = ratesBetween(snap(10, { engine: { generated_tokens: 500 } }), snap(11, { engine: { generated_tokens: 10 } }));
  assert.equal(r.decodeTokS, 0);
});

test("prefill is prompt tokens over the engine's prefill time, held while a prompt runs", () => {
  const d = new Dash();
  const pre = (uptime, prompt, secs, prefilling) =>
    snap(uptime, { engine: { prompt_tokens: prompt, prefilling, prefill: { ...phase(), seconds: secs } } });
  d.push(pre(1, 0, 0, 1));
  d.push(pre(1.25, 2048, 0.5, 1)); // one chunk in 0.5 s of prefill
  assert.equal(d.prefill.tokS, 4096);
  d.push(pre(1.5, 2048, 0.5, 1)); // no new chunk yet: kept
  assert.equal(d.prefill.tokS, 4096);
  d.push(pre(1.75, 2048, 0.5, 0)); // idle
  assert.equal(d.prefill.tokS, 0);
  assert.equal(d.max("prefill"), 4096);
});

test("a server restart clears peaks and history but keeps the maxes; Reset max clears them", () => {
  const d = new Dash();
  d.push(snap(10, { engine: { generated_tokens: 0 } }));
  d.push(snap(11, { engine: { generated_tokens: 50 } }));
  assert.equal(d.peak("decode"), 50);
  assert.equal(d.history.length, 1);
  d.push(snap(0.5)); // uptime went back
  assert.equal(d.peak("decode"), null);
  assert.equal(d.history.length, 0);
  assert.equal(d.max("decode"), 50);
  d.resetMax();
  assert.equal(d.max("decode"), null);
});

test("no NVML: the hardware panels say why, and nothing is made up", () => {
  const d = new Dash();
  d.push(snap(1, { hw: { sampling: false, reason: "NVML: library not found" }, gpus: [] }));
  assert.equal(d.hwMissing(), "hardware counters n/a: NVML: library not found");
  assert.deepEqual(d.links(), []);
  assert.deepEqual(d.memoryDials(), []);
  const e = new Dash();
  e.push(snap(1, { gpus: [] }));
  assert.equal(e.hwMissing(), "no GPU sampled");
});

test("links without a counter show Legion's bytes and the reason; peer links no Legion bytes", () => {
  const d = new Dash();
  const g = gpu({
    links: [link({ kind: "c2c", rx_bytes: null, tx_bytes: null }), link({ kind: "nvlink_cpu", rx_bytes: null, tx_bytes: null }), link({ kind: "nvlink_peer" })],
  });
  d.push(snap(1, { gpus: [g] }));
  const [c2c, cpu, peer] = d.links();
  assert.equal(c2c.why, "no C2C counter");
  assert.equal(c2c.rx, null);
  assert.equal(c2c.legion, 0);
  assert.equal(cpu.why, "no NVML counter");
  assert.equal(cpu.name, "GPU0 NVLink CPU");
  assert.equal(peer.legion, null);
  assert.equal(peer.rx, 0);
});

test("TP net sits between rank 0's GPUs and the other ranks', named by the ranks", () => {
  const d = new Dash();
  d.push(
    snap(1, {
      gpus: [gpu(), gpu({ rank: 1 })],
      network: link({ kind: "network", detail: "RoCE 200G", rx_bytes: null, tx_bytes: null }),
      ranks: [
        { rank: 0, host: "a", hw: { sampling: true, reason: null } },
        { rank: 1, host: "b", hw: { sampling: true, reason: null } },
      ],
    }),
  );
  const names = d.links().map((l) => l.name);
  assert.deepEqual(names, ["GPU0 PCIe", "TP net r0-r1", "r1 GPU0 PCIe"]);
  // Another rank's links: no Legion bytes (rank 0's engine counts them).
  assert.equal(d.links()[2].legion, null);
});

test("memory dials: GPM measured, else an estimate from Legion's bytes; other ranks only with GPM", () => {
  const d = new Dash();
  const gpm = gpu({ memory: { peak_gb_s: 3350, peak_source: "spec", gpm_dram_pct: 50, legion_bytes: 0, legion_seconds: 0 } });
  const uni = gpu({ index: 1, unified: true, mem_busy_pct: null, vram_used: null, vram_total: null });
  const busy = gpu({ index: 2, mem_busy_pct: 55 });
  const remote = gpu({ index: 0, rank: 1 });
  d.push(snap(1, { gpus: [gpm, uni, busy, remote] }));
  const [a, b, c, ...rest] = d.memoryDials();
  assert.equal(rest.length, 0);
  assert.equal(a.gpm, true);
  assert.equal(a.note, null);
  assert.equal(b.gpm, false);
  assert.equal(b.unified, true);
  assert.equal(b.note, "no GPM");
  assert.equal(b.measured, null);
  assert.equal(c.gpm, false);
  assert.equal(c.busyPct, 55);
  assert.equal(c.note, "busy 55%");
});

test("the step bar groups the engine phases as the terminal does", () => {
  const parts = stepParts([["exec", 900], ["device", 50], ["sample", 20], ["loop", 5], ["plan", 3], ["pack", 1], ["finish", 1]]);
  assert.deepEqual(parts.map((p) => [p[0], p[1]]), [["step", 900], ["draft+verify", 50], ["sampling", 20], ["host gaps", 10]]);
});

test("logs: level filter, search over message and target, a reset starts over", () => {
  const d = new Dash();
  const line = (seq, level, target, message) => ({ seq, time_ms: 0, level, target, message });
  d.pushLogs([line(1, "ERROR", "legion::server", "boom"), line(2, "INFO", "legion::engine", "loaded"), line(3, "DEBUG", "legion::kv", "blocks")], true);
  assert.equal(d.visibleLogs(3, "").length, 2);
  assert.equal(d.visibleLogs(5, "").length, 3);
  assert.deepEqual(d.visibleLogs(5, "ENGINE").map((l) => l.seq), [2]);
  d.pushLogs([line(4, "WARN", "x", "y")], true);
  assert.equal(d.logs.length, 1);
});

test("formatting matches the terminal's", () => {
  assert.equal(duration(3725), "1h02m");
  assert.equal(duration(185), "3m05s");
  assert.equal(ms(null), "n/a");
  assert.equal(ms(1240), "1.24 s");
  assert.equal(ms(5), "5.0 ms");
  assert.equal(tokens(131072), "131k");
  assert.equal(gb(0.42), "0.42");
  assert.equal(gb(450.2), "450");
  assert.deepEqual(loadBand(0.3), { from: "ok", to: "warn", t: 0.5 });
  assert.equal(loadBand(2).to, "full");
});

// ---------- adminstream.js ----------

function sseResponse(events, { status = 200, body = null } = {}) {
  if (status !== 200) return new Response(JSON.stringify(body ?? { error: { message: "nope" } }), { status });
  const enc = new TextEncoder();
  const stream = new ReadableStream({
    start(c) {
      for (const e of events) c.enqueue(enc.encode(`data: ${JSON.stringify(e)}\n\n`));
      c.close();
    },
  });
  return new Response(stream, { status: 200, headers: { "content-type": "text/event-stream" } });
}

test("readEvents sends the key as Bearer and never in the URL", async () => {
  const seen = [];
  globalThis.fetch = async (url, init) => {
    seen.push({ url, init });
    return sseResponse([{ a: 1 }, { a: 2 }]);
  };
  const got = [];
  for await (const v of readEvents("/v1/stats/stream?interval_ms=250", "sk-admin", undefined)) got.push(v);
  assert.deepEqual(got, [{ a: 1 }, { a: 2 }]);
  assert.equal(seen[0].init.headers.authorization, "Bearer sk-admin");
  assert.ok(!seen[0].url.includes("sk-admin"));
  // No key: no header at all.
  for await (const _ of readEvents("/v1/logs/stream", "", undefined));
  assert.equal(seen[1].init.headers.authorization, undefined);
});

test("readEvents turns a 403 into an AdminError with the server's message", async () => {
  globalThis.fetch = async () => sseResponse([], { status: 403, body: { error: { message: "start it with --admin-key" } } });
  await assert.rejects(
    (async () => {
      for await (const _ of readEvents("/v1/stats", "k", undefined));
    })(),
    (e) => e instanceof AdminError && e.status === 403 && e.needsKey && /--admin-key/.test(e.message),
  );
});

test("follow stops on 401/403 and retries other failures with a doubling backoff", async () => {
  globalThis.fetch = async () => sseResponse([], { status: 401 });
  const ctrl = new AbortController();
  const downs = [];
  await follow("/v1/stats/stream", { key: "", signal: ctrl.signal, onEvent: () => {}, onDown: (e, r) => downs.push([e.status, r]) });
  assert.deepEqual(downs, [[401, null]]);

  let calls = 0;
  globalThis.fetch = async () => {
    calls++;
    if (calls < 3) throw new TypeError("Failed to fetch");
    return sseResponse([{ n: 1 }]);
  };
  const waits = [];
  const events = [];
  let opens = 0;
  const ctrl2 = new AbortController();
  await follow("/v1/logs/stream", {
    key: "k",
    signal: ctrl2.signal,
    onOpen: () => opens++,
    onEvent: (v) => events.push(v),
    onDown: () => {},
    sleep: async (ms) => {
      waits.push(ms);
      if (waits.length === 3) ctrl2.abort(); // after the stream that worked ended
    },
  });
  assert.deepEqual(waits, [BACKOFF_START_MS, BACKOFF_START_MS * 2, BACKOFF_START_MS * 4]);
  assert.deepEqual(events, [{ n: 1 }]);
  assert.equal(opens, 1);
  assert.equal(nextBackoff(BACKOFF_MAX_MS), BACKOFF_MAX_MS);
});

// ---------- Rules for web/ ----------

test("only api.js and adminstream.js call fetch, and the dashboard puts no key in a URL", () => {
  for (const name of readdirSync(path.join(WEB, "js"))) {
    if (!name.endsWith(".js")) continue;
    const src = readFileSync(path.join(WEB, "js", name), "utf8");
    if (/\bfetch\(/.test(src)) assert.ok(["api.js", "adminstream.js"].includes(name), `${name} calls fetch`);
  }
  const dash = readFileSync(path.join(WEB, "js", "dashboard.js"), "utf8");
  assert.ok(!/[?&](key|api_key|token)=/.test(dash));
  assert.ok(!dash.includes("localStorage"), "the admin key is kept in sessionStorage only");
  const html = readFileSync(path.join(WEB, "index.html"), "utf8");
  assert.ok(html.includes('id="dashboard"') && html.includes('id="dashboard-button"'));
});
