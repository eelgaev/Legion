// Run with: node --test tests/web_waiting.test.mjs
// The phases and clock of web/js/waiting.js, and web/js/upload.js against a scripted XMLHttpRequest.
import assert from "node:assert/strict";
import test from "node:test";
import { postWithUpload } from "../web/js/upload.js";
import { QUIET_MS, answeredMessage, waitPhases } from "../web/js/waiting.js";

// A wait under mocked timers: `lines` is what it showed, `run(ms)` lets time pass.
function wait(t, hasPictures) {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  let clock = 0;
  const lines = [];
  const phases = waitPhases(hasPictures, (s) => lines.push(`${s.text} ${s.detail}`.trim()), () => clock);
  const run = (ms) => {
    for (let i = 0; i < ms; i += 10) {
      clock += 10;
      t.mock.timers.tick(10);
    }
  };
  return { ...phases, lines, run };
}

test("answeredMessage is the last user message, not an older one with pictures", () => {
  const older = { role: "user", images: [{}] };
  const last = { role: "user", images: [] };
  assert.equal(answeredMessage([older, { role: "assistant" }, last, { role: "assistant" }]), last);
  assert.equal(answeredMessage([{ role: "assistant" }]), null);
});

test("pictures: uploading at once, processing only when sent, seconds from then", (t) => {
  const w = wait(t, true);
  w.run(10);
  assert.deepEqual(w.lines, ["Uploading…"]);
  w.run(5000); // time alone never ends the upload
  w.progress(0.426);
  w.progress(0.429); // same percent: no redraw
  w.progress(1); // 100% is what sent() says
  assert.deepEqual(w.lines, ["Uploading…", "Uploading… 42%"]);
  w.sent();
  w.run(2000);
  assert.deepEqual(w.lines.slice(2), ["Processing…", "Processing… 1 s", "Processing… 2 s"]);
  w.progress(0.5); // a late event changes nothing
  w.sent();
  assert.equal(w.lines.length, 5);
});

test("no pictures: nothing for the first half second, then processing since the click", (t) => {
  const w = wait(t, false);
  w.run(QUIET_MS - 10);
  assert.deepEqual(w.lines, []);
  w.run(510);
  assert.deepEqual(w.lines, ["Processing…", "Processing… 1 s"]);
});

test("stop leaves no timer, in any phase", (t) => {
  for (const setup of [() => {}, (w) => w.run(100), (w) => (w.sent(), w.run(1500))]) {
    const w = wait(t, true);
    setup(w);
    const shown = w.lines.length;
    w.stop();
    w.run(5000);
    w.progress(0.5);
    w.sent();
    w.run(5000);
    assert.equal(w.lines.length, shown);
    t.mock.timers.reset();
  }
  const quick = wait(t, false);
  quick.run(200);
  quick.stop();
  quick.run(5000);
  assert.deepEqual(quick.lines, []);
});

class FakeXhr {
  static last;
  upload = {};
  readyState = 0;
  responseText = "";
  status = 200;
  statusText = "OK";
  headers = {};
  aborted = false;
  constructor() { FakeXhr.last = this; }
  open(method, url) { this.request = `${method} ${url}`; }
  setRequestHeader(name, value) { this.headers[name] = value; }
  send(body) { this.body = body; }
  abort() { this.aborted = true; this.onabort(); }
  answer() { this.readyState = 2; this.onreadystatechange(); }
  receive(text) { this.responseText += text; this.onprogress(); }
}

function post(t) {
  const before = globalThis.XMLHttpRequest;
  globalThis.XMLHttpRequest = FakeXhr;
  t.after(() => (globalThis.XMLHttpRequest = before));
  const events = [];
  const stop = new AbortController();
  const res = postWithUpload("/x", {
    headers: { a: "b" }, body: "data", signal: stop.signal,
    onProgress: (f) => events.push(f), onSent: () => events.push("sent"),
  });
  return { res, events, stop, xhr: FakeXhr.last };
}

test("postWithUpload reports the upload and streams the reply", async (t) => {
  const { res, events, xhr } = post(t);
  assert.deepEqual([xhr.request, xhr.body, xhr.headers], ["POST /x", "data", { a: "b" }]);
  xhr.upload.onprogress({ lengthComputable: true, loaded: 1, total: 4 });
  xhr.upload.onload();
  assert.deepEqual(events, [0.25, "sent"]);
  xhr.answer();
  const reader = (await res).body.pipeThrough(new TextDecoderStream()).getReader();
  xhr.receive("data: é");
  assert.equal((await reader.read()).value, "data: é");
  xhr.receive("\n\n");
  assert.equal((await reader.read()).value, "\n\n");
  xhr.onload();
  assert.equal((await reader.read()).done, true);
});

test("postWithUpload: Stop aborts before and after the headers", async (t) => {
  const early = post(t);
  early.stop.abort();
  assert.equal(early.xhr.aborted, true);
  await assert.rejects(early.res, { name: "AbortError" });
  const late = post(t);
  late.xhr.answer();
  const reader = (await late.res).body.getReader();
  late.stop.abort();
  await assert.rejects(reader.read(), { name: "AbortError" });
});

test("postWithUpload: errors, a dropped connection and a cancelled reader", async (t) => {
  const refused = post(t);
  refused.xhr.status = 400;
  refused.xhr.answer();
  refused.xhr.receive('{"error":{"message":"no"}}');
  refused.xhr.onload();
  const res = await refused.res;
  assert.equal(res.ok, false);
  assert.equal((await res.json()).error.message, "no");
  const dropped = post(t);
  dropped.xhr.onerror();
  await assert.rejects(dropped.res, { name: "TypeError", message: "network error" });
  const cancelled = post(t);
  cancelled.xhr.answer();
  await (await cancelled.res).body.cancel();
  assert.equal(cancelled.xhr.aborted, true);
});
