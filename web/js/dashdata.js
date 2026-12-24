// The web dashboard's data (#1406): the same state as the terminal dashboard (`legion top`,
// src/dashboard/ui.rs) over the `/v1/stats` snapshots: rates between two snapshots, the prefill
// rate over the engine's prefill time, 10 s peaks and maxes since the page opened, ten minutes
// of one-second history, the log lines. No DOM here: tested by
// `node --test tests/web_dashboard.test.mjs`; dashboard.js draws it.

/** One finished request's wall time in seconds: engine seconds from admission, plus the
 *  queue the request waited before it (the engine's `seconds` starts at admission). */
export const wallSeconds = (r) =>
  r.seconds == null ? null : r.seconds + (r.queue_ms ?? 0) / 1e3;

/** A peak holds this long (seconds of server time). */
export const PEAK_HOLD_S = 10;
/** One-second history points kept: ten minutes. */
export const HISTORY = 600;
/** Log lines kept (the server's ring size). */
export const LOG_LINES = 2000;
/** Finished requests kept for the Recent requests card. */
export const RECENT_KEEP = 24;
export const LEVELS = ["ERROR", "WARN", "INFO", "DEBUG", "TRACE"];

/** The engine's `request done` line into a row, or null. Fields arrive as `key=value` after
 *  the message (src/dashboard/logs.rs); values may be quoted. */
export function parseRequestDone(message) {
  if (!message.startsWith("request done")) return null;
  const f = {};
  for (const m of message.matchAll(/(\w+)=("[^"]*"|[^\s]+)/g)) f[m[1]] = m[2].replace(/^"|"$/g, "");
  const num = (k) => (f[k] === undefined || f[k] === "null" ? null : Number(f[k]));
  const prompt = num("prompt_tokens");
  if (prompt == null || !Number.isFinite(prompt)) return null;
  return {
    id: num("id"),
    prompt,
    cached: num("cached_tokens") ?? 0,
    generated: num("completion_tokens"),
    queue_ms: num("queue_ms"),
    seconds: num("seconds"),
    prefill_s: num("prefill_seconds"),
    tg: num("decode_tok_s"),
  };
}

/** A level's rank: 1 = ERROR ... 5 = TRACE. */
export function levelRank(level) {
  const i = { ERROR: 1, WARN: 2, WARNING: 2, INFO: 3, DEBUG: 4 }[String(level).toUpperCase()];
  return i ?? 5;
}

/** The maximum over the last PEAK_HOLD_S: a higher value takes over at once, a lower one once
 *  every higher sample is PEAK_HOLD_S old. */
export class Hold {
  q = []; // [at, v], v falling from front to back
  update(v, now) {
    while (this.q.length && this.q[this.q.length - 1][1] <= v) this.q.pop();
    this.q.push([now, v]);
    while (this.q.length && now - this.q[0][0] > PEAK_HOLD_S) this.q.shift();
  }
  get value() {
    return this.q.length ? this.q[0][1] : null;
  }
}

const rate = (now, before, seconds) => (seconds <= 0 ? 0 : Math.max(now - before, 0) / seconds);
/** A GPU's key among every rank's: its rank and its NVML index. */
export const gpuKey = (g) => ((g.rank ?? 0) << 16) | g.index;

/** `seconds` the measured bytes were counted over, `legionSeconds` the steps' time for Legion's. */
function linkRate(cur, prev, seconds, legionSeconds) {
  const gb = (now, before) => {
    if (now == null) return null;
    if (before == null) return 0; // the link's first snapshot: no rate yet
    return rate(now, before, seconds) / 1e9;
  };
  const lrx = prev ? rate(cur.legion_rx_bytes, prev.legion_rx_bytes, legionSeconds) / 1e9 : 0;
  const ltx = prev ? rate(cur.legion_tx_bytes, prev.legion_tx_bytes, legionSeconds) / 1e9 : 0;
  return {
    tx: gb(cur.tx_bytes, prev?.tx_bytes),
    rx: gb(cur.rx_bytes, prev?.rx_bytes),
    legion: lrx + ltx,
    legionRx: lrx,
    legionTx: ltx,
  };
}

/** The rates from `prev` to `cur` (Rates::between in src/dashboard/snapshot.rs). */
export function ratesBetween(prev, cur) {
  const seconds = Math.max(cur.uptime_s - prev.uptime_s, 0);
  const e = cur.engine;
  const p = prev.engine;
  const dSteps = Math.max(e.spec.steps - p.spec.steps, 0);
  const hits = Math.max(e.expert_cache_hits - p.expert_cache_hits, 0);
  const misses = Math.max(e.expert_cache_misses - p.expert_cache_misses, 0);
  // The drafts put before the verifier and the accepts it gave, over this interval: the
  // acceptance rate is the number that says whether the draft head is paying for itself.
  // A position the previous snapshot did not have starts at its current count (no delta).
  const posDelta = (pick) => e.spec.by_position.reduce((s, x, i) => s + Math.max(x[pick] - (p.spec.by_position[i]?.[pick] ?? x[pick]), 0), 0);
  const dDrafted = posDelta(0);
  const dAccepts = posDelta(1);
  const streamed = (s) => s.prefill.experts_streamed + s.decode.experts_streamed + s.draft.experts_streamed;
  const stepS = (s) => s.prefill.seconds + s.decode.seconds + s.draft.seconds;
  const links = cur.gpus.map((g) => {
    const pg = prev.gpus.find((x) => gpuKey(x) === gpuKey(g));
    // The sampler runs on its own clock: between two snapshots it may have read the counters
    // twice or not at all.
    const sampled = g.sampled_s != null && pg?.sampled_s != null ? g.sampled_s - pg.sampled_s : seconds;
    const stepped = pg ? g.memory.legion_seconds - pg.memory.legion_seconds : 0;
    return g.links.map((l, i) => {
      const pl = pg?.links[i];
      return linkRate(l, pl && pl.kind === l.kind ? pl : null, sampled, stepped);
    });
  });
  const memory = cur.gpus.map((g) => {
    const pg = prev.gpus.find((x) => gpuKey(x) === gpuKey(g));
    const m = g.memory;
    const measured = m.gpm_dram_pct != null && m.peak_gb_s != null ? (m.gpm_dram_pct / 100) * m.peak_gb_s : null;
    let legion = 0;
    if (pg) {
      const dt = m.legion_seconds - pg.memory.legion_seconds;
      if (dt > 0) legion = Math.max(m.legion_bytes - pg.memory.legion_bytes, 0) / dt / 1e9;
    }
    return { measured, legion };
  });
  const conv = cur.engine.conv_tier
    ? (() => {
        // Rates::between's conv closure: the tier's first snapshot reports gauges, zero rates.
        const c = cur.engine.conv_tier;
        // With no earlier tier the current counters stand as their own baseline, so a lifetime
        // total never reads as one interval of traffic.
        const b = prev.engine.conv_tier ?? c;
        const dWalks = Math.max((c.walks ?? 0) - (b.walks ?? 0), 0);
        const dHit = Math.max((c.state_cache_hit ?? 0) - (b.state_cache_hit ?? 0), 0);
        const dMiss = Math.max((c.state_cache_miss ?? 0) - (b.state_cache_miss ?? 0), 0);
        const dBytes = Math.max((c.bytes_hydrated ?? 0) - (b.bytes_hydrated ?? 0), 0);
        return {
          hydrateBytesPerWalk: dWalks > 0 ? dBytes / dWalks : null,
          hydrateGbS: rate(c.bytes_hydrated, b.bytes_hydrated ?? 0, seconds) / 1e9,
          // The whole disk's kernel counters: what every writer put on the media, which is
          // what asks whether the tier's flush contends with the decode window. A null
          // counter means the tier has no good sample yet (Rates::between's None): the card
          // shows n/a rather than a rate, and the first good sample stands as its baseline.
          diskReadGbS: c.disk_read_bytes == null ? null : rate(c.disk_read_bytes, b.disk_read_bytes ?? c.disk_read_bytes, seconds) / 1e9,
          diskWriteGbS: c.disk_write_bytes == null ? null : rate(c.disk_write_bytes, b.disk_write_bytes ?? c.disk_write_bytes, seconds) / 1e9,
          stateCacheHitRate: dHit + dMiss > 0 ? dHit / (dHit + dMiss) : null,
          stateCacheGiB: (c.state_cache_bytes ?? 0) / 2 ** 30,
          capFrac: c.cap_bytes > 0 ? (c.held_bytes ?? 0) / c.cap_bytes : null,
          heldGiB: (c.held_bytes ?? 0) / 2 ** 30,
          capGiB: (c.cap_bytes ?? 0) / 2 ** 30,
        };
      })()
    : null;
  const dPhase = Math.max(e.steps - p.steps, 0);
  const stepUs = e.step_phases.map((ph) => {
    const before = p.step_phases.find((x) => x.name === ph.name)?.us ?? 0;
    return [ph.name, dPhase > 0 ? Math.max(ph.us - before, 0) / dPhase : 0];
  });
  return {
    seconds,
    prefillTokS: rate(e.prompt_tokens, p.prompt_tokens, seconds),
    decodeTokS: rate(e.generated_tokens, p.generated_tokens, seconds),
    acceptedPerStep: dSteps > 0 ? Math.max(e.spec.accepted - p.spec.accepted, 0) / dSteps : null,
    draftedPerStep: dSteps > 0 ? Math.max(e.spec.drafted - p.spec.drafted, 0) / dSteps : null,
    acceptRate: dDrafted > 0 ? Math.min(dAccepts / dDrafted, 1) : null,
    expertHitRate: hits + misses > 0 ? hits / (hits + misses) : null,
    expertStreamGbS: rate(streamed(e), streamed(p), stepS(e) - stepS(p)) / 1e9,
    links,
    network: cur.network ? linkRate(cur.network, prev.network, seconds, seconds) : null,
    memory,
    stepUs,
    conv,
  };
}

/** The rates to show at `cur`: ratesBetween, and where nothing new was counted since `prev` (no
 *  new hardware sample, no step ended) the `last` ones, those shown at `prev` (Rates::after). */
export function ratesAfter(last, prev, cur) {
  const r = ratesBetween(prev, cur);
  if (!last) return r;
  const running = cur.engine.running > 0;
  cur.gpus.forEach((g, gi) => {
    const pi = prev.gpus.findIndex((x) => gpuKey(x) === gpuKey(g));
    if (pi < 0) return;
    const pg = prev.gpus[pi];
    const sameSample = g.sampled_s != null && g.sampled_s === pg.sampled_s;
    const sameStep = running && g.memory.legion_seconds === pg.memory.legion_seconds;
    r.links[gi].forEach((l, i) => {
      const was = last.links[pi]?.[i];
      if (!was || pg.links[i]?.kind !== g.links[i].kind) return;
      if (sameSample) Object.assign(l, { tx: was.tx, rx: was.rx });
      if (sameStep) Object.assign(l, { legion: was.legion, legionRx: was.legionRx, legionTx: was.legionTx });
    });
    if (sameStep && last.memory[pi]) r.memory[gi].legion = last.memory[pi].legion;
  });
  const e = cur.engine;
  const p = prev.engine;
  const modelSteps = (s) => s.prefill.steps + s.decode.steps + s.draft.steps;
  if (running && modelSteps(e) === modelSteps(p)) r.expertStreamGbS = last.expertStreamGbS;
  if (running && e.spec.steps === p.spec.steps) {
    r.acceptedPerStep = last.acceptedPerStep;
    r.draftedPerStep = last.draftedPerStep;
    r.acceptRate = last.acceptRate;
  }
  if (e.steps === p.steps) r.stepUs = last.stepUs;
  return r;
}

/** The decode rate looks back at least this far (seconds of server time). */
export const DECODE_WINDOW_S = 1;

/** Generated tokens per second of wall time, from one landing of tokens to another at least
 *  DECODE_WINDOW_S later: a step's tokens land together, and next to a long prompt a step takes
 *  seconds, so tokens per interval read 0 or a spike (DecodeRate in src/dashboard/ui.rs). */
export class DecodeRate {
  landed = []; // [uptime, generated]; empty after attaching inside a step
  seen = 0;
  tokS = 0;
  update(s, first) {
    const now = s.uptime_s;
    const n = s.engine.generated_tokens;
    const was = this.seen;
    this.seen = n;
    if (first || n < was) this.landed = [];
    if (!first && n > was) {
      this.landed.push([now, n]);
      while (this.landed.length > 2 && now - this.landed[1][0] >= DECODE_WINDOW_S) this.landed.shift();
    } else if (s.engine.decoding === 0) this.landed = [[now, n]];
    if (!this.landed.length) {
      this.tokS = 0;
      return;
    }
    const [t0, n0] = this.landed[0];
    const [t1, n1] = this.landed[this.landed.length - 1];
    const seconds = Math.max(t1 - t0, now - t1);
    this.tokS = n1 > n0 && seconds > 0 ? (n1 - n0) / seconds : 0;
  }
}

/** Prefill tokens over the engine's prefill time: a long prompt lands one chunk per step, so
 *  tokens per interval read 0 or a spike; the ratio since the last change is the rate. */
export class PrefillRate {
  prompt = 0;
  seconds = 0;
  tokS = 0;
  update(s, first) {
    const prompt = s.engine.prompt_tokens;
    const seconds = s.engine.prefill.seconds;
    if (first || prompt < this.prompt || seconds < this.seconds) {
      Object.assign(this, { prompt, seconds, tokS: 0 });
      return;
    }
    const dp = prompt - this.prompt;
    const ds = seconds - this.seconds;
    if (dp > 0 && ds > 0) Object.assign(this, { prompt, seconds, tokS: dp / ds });
    else if (s.engine.prefilling === 0 && dp === 0) this.tokS = 0; // idle
  }
}

const KIND = {
  pcie: "PCIe",
  nvlink_cpu: "NVLink CPU",
  nvlink_peer: "NVLink peer",
  c2c: "C2C",
  network: "TP net",
};
export const kindLabel = (k) => KIND[k] ?? k;
export const gpuLabel = (g) => (g.rank > 0 ? `r${g.rank} GPU${g.index}` : `GPU${g.index}`);
/** The GPU table's first cell: `1:0` for rank 1's GPU 0. */
export const gpuCell = (g) => (g.rank > 0 ? `${g.rank}:${g.index}` : String(g.index));

/** The dashboard's state: one per page, fed by the two streams. */
export class Dash {
  snap = null;
  rates = null;
  prefill = new PrefillRate();
  decode = new DecodeRate();
  anchor = null;
  history = [];
  peaks = new Map();
  maxes = new Map();
  logs = [];
  /** Finished requests (`request done` lines), oldest first. */
  recent = [];
  /** The latest per-GPU bandwidth sample, keyed for the history rows: `mem` by gpuKey,
   *  `lk` by `gpuKey:linkIndex` (plus `network` for the TP net). A remote rank's link with
   *  no hardware counter samples `null` rather than Legion's zeros: the rank attributes no
   *  model bytes to it, so a line there would be the same false floor the gauges avoid. */
  sample = { mem: {}, lk: {} };

  /** A new snapshot. A server restart (uptime going back) clears rates, history and peaks,
   *  not the maxes. */
  push(snap) {
    if (this.snap && snap.uptime_s < this.snap.uptime_s) {
      this.history = [];
      this.peaks.clear();
      this.anchor = null;
      this.snap = null;
      this.rates = null;
      this.sample = { mem: {}, lk: {} };
      this.recent = [];
    }
    const now = snap.uptime_s;
    if (this.snap) {
      const r = ratesAfter(this.rates, this.snap, snap);
      snap.gpus.forEach((g, gi) => {
        r.links[gi].forEach((l, i) => {
          this.hold(`rx:${gpuKey(g)}:${i}`, l.rx, now);
          this.hold(`tx:${gpuKey(g)}:${i}`, l.tx, now);
          // Legion's own bytes stand only on rank 0 and never on peer copies - the same
          // bound the link gauges draw with, so a remote GPU without hardware counters
          // reads as a gap in the history instead of a real zero line.
          const legion = g.rank > 0 || g.links[i].kind === "nvlink_peer" ? null : l.legion;
          this.hold(`legion:${gpuKey(g)}:${i}`, legion, now);
          this.sample.lk[`${gpuKey(g)}:${i}`] =
            l.rx == null && l.tx == null ? legion : (l.rx ?? 0) + (l.tx ?? 0);
        });
        this.hold(`memMeasured:${gpuKey(g)}`, r.memory[gi].measured, now);
        this.hold(`memLegion:${gpuKey(g)}`, r.memory[gi].legion, now);
        this.sample.mem[gpuKey(g)] = r.memory[gi].measured ?? r.memory[gi].legion;
      });
      if (r.network) {
        this.hold("netRx", r.network.legionRx, now);
        this.hold("netTx", r.network.legionTx, now);
        this.sample.lk.network = (r.network.legionRx ?? 0) + (r.network.legionTx ?? 0);
      }
      this.rates = r;
    }
    this.prefill.update(snap, this.snap === null);
    this.decode.update(snap, this.snap === null);
    if (this.snap) this.hold("decode", this.decode.tokS, now);
    this.hold("prefill", this.prefill.tokS, now);
    for (const g of snap.gpus) {
      this.hold(`sm:${gpuKey(g)}`, g.sm_busy_pct, now);
      this.hold(`power:${gpuKey(g)}`, g.power_w, now);
    }
    const cur = {
      uptime: now,
      prompt: snap.engine.prompt_tokens,
      generated: snap.engine.generated_tokens,
      accepted: snap.engine.spec.accepted,
      steps: snap.engine.spec.steps,
    };
    const a = this.anchor;
    if (!a) this.anchor = cur;
    else if (cur.uptime - a.uptime >= 1) {
      const dt = cur.uptime - a.uptime;
      const dSteps = Math.max(cur.steps - a.steps, 0);
      this.history.push({
        prefill: Math.max(cur.prompt - a.prompt, 0) / dt,
        decode: Math.max(cur.generated - a.generated, 0) / dt,
        accepted: dSteps > 0 ? Math.max(cur.accepted - a.accepted, 0) / dSteps : null,
        mem: { ...this.sample.mem },
        lk: { ...this.sample.lk },
      });
      if (this.history.length > HISTORY) this.history.splice(0, this.history.length - HISTORY);
      this.anchor = cur;
    }
    this.snap = snap;
  }

  hold(of, v, now) {
    if (v == null || !Number.isFinite(v)) return;
    if (!this.peaks.has(of)) this.peaks.set(of, new Hold());
    this.peaks.get(of).update(v, now);
    this.maxes.set(of, Math.max(this.maxes.get(of) ?? v, v));
  }

  /** `of`'s peak over the last 10 s; null before its first value. */
  peak(of) {
    return this.peaks.get(of)?.value ?? null;
  }

  /** `of`'s highest value since the page opened or "Reset max"; it never decays. */
  max(of) {
    return this.maxes.get(of) ?? null;
  }

  resetMax() {
    this.maxes.clear();
  }

  /** "Reset": every accumulated figure starts over — the maxes and 10 s peaks, the history
   *  behind the series, the log lines, the finished requests. The live snapshot stays, so the
   *  panels refill from the next one rather than going blank. */
  reset() {
    this.resetMax();
    this.peaks.clear();
    this.history = [];
    this.anchor = null;
    this.logs = [];
    this.recent = [];
  }

  /** Paused and resumed: rates after a pause span it, so they start over. */
  restart() {
    this.snap = null;
    this.rates = null;
    this.anchor = null;
    this.sample = { mem: {}, lk: {} };
  }

  /** The last 60 s and the last 10 min (10-second means) of `f` over the history. */
  series(f) {
    const all = this.history.map(f);
    const minute = all.slice(-60);
    const ten = [];
    for (let i = 0; i < all.length; i += 10) {
      const c = all.slice(i, i + 10).filter((v) => v != null);
      ten.push(c.length ? c.reduce((s, v) => s + v, 0) / c.length : null);
    }
    return { minute, ten };
  }

  /** Why the hardware panels are empty, or null. */
  hwMissing() {
    const s = this.snap;
    if (!s) return null;
    if (!s.hw.sampling) return `hardware counters n/a: ${s.hw.reason ?? "not started"}`;
    return s.gpus.length === 0 ? "no GPU sampled" : null;
  }

  /** Every link gauge, in the snapshot's order; TP net between rank 0's GPUs and the others'. */
  links() {
    const s = this.snap;
    if (!s) return [];
    const out = [];
    let network = s.network;
    s.gpus.forEach((g, gi) => {
      if (g.rank > 0 && network) {
        out.push(this.networkGauge(network, s));
        network = null;
      }
      g.links.forEach((l, i) => {
        const r = this.rates?.links[gi]?.[i];
        const measured = l.tx_bytes != null || l.rx_bytes != null;
        const k = gpuKey(g);
        out.push({
          kind: l.kind,
          key: `${k}:${i}`,
          name: `${gpuLabel(g)} ${kindLabel(l.kind)}`,
          fullScale: l.full_scale_gb_s,
          rx: measured ? (r?.rx ?? 0) : null,
          tx: measured ? (r?.tx ?? 0) : null,
          // Peer copies are not in Legion's model bytes; other ranks' bytes are not counted.
          legion: l.kind !== "nvlink_peer" && !(g.rank > 0) ? (r?.legion ?? 0) : null,
          rxPeak: this.peak(`rx:${k}:${i}`),
          txPeak: this.peak(`tx:${k}:${i}`),
          legionPeak: this.peak(`legion:${k}:${i}`),
          rxMax: this.max(`rx:${k}:${i}`),
          txMax: this.max(`tx:${k}:${i}`),
          legionMax: this.max(`legion:${k}:${i}`),
          why: measured ? null : l.kind === "c2c" ? "no C2C counter" : "no NVML counter",
          detail: l.detail || null,
        });
      });
    });
    if (network) out.push(this.networkGauge(network, s));
    return out;
  }

  networkGauge(n, s) {
    const r = this.rates?.network;
    const ranks = s.ranks.length > 1 ? ` r0-r${s.ranks.length - 1}` : "";
    return {
      kind: "network",
      key: "network",
      name: `TP net${ranks}`,
      fullScale: n.full_scale_gb_s,
      // No NIC counter: Legion's own frames each way.
      rx: r?.legionRx ?? 0,
      tx: r?.legionTx ?? 0,
      legion: r?.legion ?? 0,
      rxPeak: this.peak("netRx"),
      txPeak: this.peak("netTx"),
      legionPeak: null,
      rxMax: this.max("netRx"),
      txMax: this.max("netTx"),
      legionMax: null,
      why: null,
      detail: n.detail || null,
    };
  }

  /** The memory dials: GPUs with GPM, or rank 0's unified memory (Legion's bytes). */
  memoryDials() {
    const s = this.snap;
    if (!s) return [];
    const out = [];
    s.gpus.forEach((g, gi) => {
      const m = g.memory;
      const gpm = m.gpm_dram_pct != null;
      // Every local GPU gets a dial: measured with GPM, else an estimate from Legion's bytes.
      if (g.rank > 0 && !gpm) return;
      const mr = this.rates?.memory[gi];
      const of = `${gpm ? "memMeasured" : "memLegion"}:${gpuKey(g)}`;
      out.push({
        key: gpuKey(g),
        title: gpuLabel(g),
        gpm,
        unified: !!g.unified,
        busyPct: g.mem_busy_pct ?? null,
        name: g.name ?? "",
        fullScale: m.peak_gb_s,
        measured: mr?.measured ?? null,
        legion: mr?.legion ?? 0,
        // The ticks follow the measured needle, or Legion's where nothing measures.
        peak: this.peak(of),
        max: this.max(of),
        note: gpm ? null : g.mem_busy_pct != null ? `busy ${g.mem_busy_pct.toFixed(0)}%` : "no GPM",
      });
    });
    return out;
  }

  /** New log lines (`reset`: the stream sent its whole ring again). */
  pushLogs(lines, reset) {
    if (reset) {
      this.logs = [];
      this.recent = [];
    }
    this.logs.push(...lines);
    if (this.logs.length > LOG_LINES) this.logs.splice(0, this.logs.length - LOG_LINES);
    for (const l of lines) {
      const r = parseRequestDone(l.message);
      if (r) {
        this.recent.push({ time_ms: l.time_ms, ...r });
        if (this.recent.length > RECENT_KEEP) this.recent.splice(0, this.recent.length - RECENT_KEEP);
      }
    }
  }

  /** The lines at `level` (1-5) and above whose message or target holds `search`. */
  visibleLogs(level, search) {
    const q = search.toLowerCase();
    return this.logs.filter(
      (l) =>
        levelRank(l.level) <= level &&
        (!q || l.message.toLowerCase().includes(q) || l.target.toLowerCase().includes(q)),
    );
  }
}

/** The step bar's parts: the engine thread's phases grouped as the terminal shows them. */
export function stepParts(stepUs) {
  const get = (n) => stepUs.find(([name]) => name === n)?.[1] ?? 0;
  return [
    ["step", get("exec"), "step"],
    ["draft+verify", get("device"), "device"],
    ["sampling", get("sample"), "sample"],
    ["host gaps", get("loop") + get("plan") + get("pack") + get("finish"), "host"],
  ];
}

// ---------- Formatting (the terminal's) ----------

/** `1h02m`, `3m05s`, `2d04h`. */
export function duration(s) {
  s = Math.floor(Math.max(s, 0));
  const two = (n) => String(n).padStart(2, "0");
  if (s >= 86400) return `${Math.floor(s / 86400)}d${two(Math.floor((s % 86400) / 3600))}h`;
  if (s >= 3600) return `${Math.floor(s / 3600)}h${two(Math.floor((s % 3600) / 60))}m`;
  if (s >= 60) return `${Math.floor(s / 60)}m${two(s % 60)}s`;
  return `${s}s`;
}

/** `850 ms`, `1.24 s`, `n/a`. */
export function ms(v) {
  if (v == null) return "n/a";
  if (v >= 1000) return `${(v / 1e3).toFixed(2)} s`;
  if (v >= 10) return `${v.toFixed(0)} ms`;
  return `${v.toFixed(1)} ms`;
}

/** The same split into number and unit: { n: "4.82", u: "s" }, so a headline can
 *  set the number in its own face and keep the unit in the muted one. */
export function msParts(v) {
  if (v == null) return { n: "n/a", u: "" };
  if (v >= 1000) return { n: (v / 1e3).toFixed(2), u: "s" };
  if (v >= 10) return { n: v.toFixed(0), u: "ms" };
  return { n: v.toFixed(1), u: "ms" };
}

/** `12k`, `1.5M`. */
export function tokens(n) {
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 10000) return `${Math.floor(n / 1000)}k`;
  return String(n);
}

/** A GB/s figure, short: `0.42`, `12.3`, `450`. */
export function gb(v) {
  if (v == null) return "n/a";
  if (v >= 100) return v.toFixed(0);
  if (v >= 10) return v.toFixed(1);
  return v.toFixed(2);
}

export const pct = (v) => (v == null ? "n/a" : `${v.toFixed(0)}%`);
export const fixed = (v, d) => (v == null ? "n/a" : v.toFixed(d));
export const specDepth = (k) => (k === 0 ? "k default" : `k${k}`);

/** The load gradient's band for a bar at `ratio` of its full scale: green, yellow at 60%,
 *  orange at 80%, red at 100%. Returns the two colour stops and how far between them. */
export function loadBand(ratio) {
  const stops = [
    [0, "ok"],
    [0.6, "warn"],
    [0.8, "high"],
    [1, "full"],
  ];
  const r = Math.min(Math.max(ratio, 0), 1);
  for (let i = 1; i < stops.length; i++) {
    if (r <= stops[i][0]) {
      const [a, from] = stops[i - 1];
      const [b, to] = stops[i];
      return { from, to, t: (r - a) / (b - a) };
    }
  }
  return { from: "full", to: "full", t: 0 };
}

/** The header's layout cell: `TP2`, `2 stages`, `1 stage`. */
export function layoutOf(h) {
  if (h.tp > 1) return `TP${h.tp}`;
  if (h.stages > 1) return `${h.stages} stages`;
  return "1 stage";
}

/** The GPU panel's title: every rank's host under tensor parallelism over machines. */
export function gpusTitle(s) {
  let t = "GPUs";
  for (const r of s?.ranks ?? []) {
    t += `  r${r.rank}`;
    if (r.host) t += ` ${r.host}`;
    if (!r.hw.sampling) t += " n/a";
  }
  return t;
}
