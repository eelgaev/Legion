// The admin routes' event streams (#1406): `/v1/stats/stream` and `/v1/logs/stream` read with
// fetch() + ReadableStream, the admin key in the Authorization header (never in the URL). The
// only file the dashboard fetches through; another transport (WebSocket) would replace this file
// alone. Reconnects as `legion top` does: 0.5 s doubling to 10 s, reset by a connection that
// lasted; a 401/403 stops until the key changes. Tested by `node --test tests/web_dashboard.test.mjs`.
import { parseSse } from "./sse.js";

export const BACKOFF_START_MS = 500;
export const BACKOFF_MAX_MS = 10000;
/** A connection that lasted this long resets the backoff. */
const LASTED_MS = 5000;

/** The next backoff after `ms`. */
export const nextBackoff = (ms) => Math.min(ms * 2, BACKOFF_MAX_MS);

/** A refused stream: 401 (no or wrong key) or 403 (a chat key, or a remote caller without
 *  --admin-key on the server); `message` is the server's own. */
export class AdminError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
  get needsKey() {
    return this.status === 401 || this.status === 403;
  }
}

/** Async generator of the JSON events of `path`. Throws AdminError for a refused request and
 *  Error for a dropped or unreachable server. */
export async function* readEvents(path, key, signal) {
  const headers = { accept: "text/event-stream" };
  if (key) headers.authorization = `Bearer ${key}`;
  let res;
  try {
    res = await fetch(path, { headers, signal, cache: "no-store" });
  } catch (err) {
    if (err.name === "AbortError") throw err;
    throw new Error(`cannot reach the server (${err.message})`);
  }
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      msg = (await res.json())?.error?.message || msg;
    } catch {
      // not JSON
    }
    throw new AdminError(res.status, msg);
  }
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  async function* text() {
    for (;;) {
      const part = await reader.read();
      if (part.done) return;
      yield part.value;
    }
  }
  try {
    yield* parseSse(text());
  } finally {
    reader.cancel().catch(() => {});
  }
}

/**
 * Follows `path` until `signal` aborts. Callbacks: `onOpen()` before the first event of each
 * connection, `onEvent(value)`, `onDown(error, retryMs)` (retryMs null: refused, no retry).
 * `silenceMs`: no event for that long ends the connection (the stats stream sends one per
 * interval).
 */
export async function follow(path, { key, signal, onOpen, onEvent, onDown, silenceMs = 0, sleep = wait }) {
  let backoff = BACKOFF_START_MS;
  while (!signal.aborted) {
    const started = Date.now();
    const conn = new AbortController();
    const stop = () => conn.abort();
    signal.addEventListener("abort", stop, { once: true });
    let timer = null;
    let silent = false;
    const arm = () => {
      if (!silenceMs) return;
      clearTimeout(timer);
      timer = setTimeout(() => {
        silent = true;
        conn.abort();
      }, silenceMs);
    };
    let error;
    try {
      arm();
      let first = true;
      for await (const v of readEvents(path, key, conn.signal)) {
        arm();
        if (first) {
          first = false;
          onOpen?.();
        }
        onEvent(v);
      }
      error = new Error("the server closed the stream");
    } catch (err) {
      error = silent ? new Error(`no data for ${silenceMs / 1000} s`) : err;
    } finally {
      clearTimeout(timer);
      signal.removeEventListener("abort", stop);
    }
    if (signal.aborted) return;
    if (error instanceof AdminError && error.needsKey) {
      onDown?.(error, null);
      return;
    }
    if (Date.now() - started > LASTED_MS) backoff = BACKOFF_START_MS;
    onDown?.(error, backoff);
    await sleep(backoff, signal);
    backoff = nextBackoff(backoff);
  }
}

function wait(ms, signal) {
  return new Promise((resolve) => {
    const t = setTimeout(resolve, ms);
    signal.addEventListener("abort", () => (clearTimeout(t), resolve()), { once: true });
  });
}
