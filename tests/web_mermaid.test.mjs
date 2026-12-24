// Run with: node --test tests/web_mermaid.test.mjs
// The pure parts of mermaid.js and optional.js (URL checks, the stored choice, script
// attributes) and the open-fence flag markdown.js puts on code blocks. Drawing needs a browser
// and the CDN script.
import assert from "node:assert/strict";
import test from "node:test";
import { parse } from "../web/js/markdown.js";
import { DEFAULT_SRI, DEFAULT_URL, MERMAID_VERSION } from "../web/js/mermaid.js";
import { hostOf, readChoice as readStored, scriptAttrs as attrsFor, scriptUrl } from "../web/js/optional.js";

const readChoice = (raw) => readStored(raw, DEFAULT_URL);
const scriptAttrs = (url) => attrsFor(url, DEFAULT_URL, DEFAULT_SRI);

test("the default is the pinned cdnjs file with a sha512 SRI hash", () => {
  assert.equal(DEFAULT_URL, `https://cdnjs.cloudflare.com/ajax/libs/mermaid/${MERMAID_VERSION}/mermaid.min.js`);
  assert.match(DEFAULT_SRI, /^sha512-[A-Za-z0-9+/]{86}==$/);
  assert.equal(hostOf(DEFAULT_URL), "cdnjs.cloudflare.com");
});

test("only the default URL carries the integrity check", () => {
  assert.deepEqual(scriptAttrs(DEFAULT_URL), { src: DEFAULT_URL, integrity: DEFAULT_SRI, crossorigin: "anonymous" });
  const other = "https://cdn.jsdelivr.net/npm/mermaid@12.4.1/dist/mermaid.min.js";
  assert.deepEqual(scriptAttrs(other), { src: other });
});

test("script URLs must be http(s); relative ones resolve against the page", () => {
  const base = "http://192.0.2.7:8080/";
  assert.equal(scriptUrl(" https://mirror.example/m.js ", base), "https://mirror.example/m.js");
  assert.equal(scriptUrl("/static/mermaid.min.js", base), "http://192.0.2.7:8080/static/mermaid.min.js");
  assert.equal(scriptUrl("javascript:alert(1)", base), null);
  assert.equal(scriptUrl("data:text/javascript,1", base), null);
  assert.equal(scriptUrl("http://[bad", base), null);
});

test("the stored choice: yes/no with the URL, anything else asks again", () => {
  assert.deepEqual(readChoice('{"choice":"yes","url":null}'), { choice: "yes", url: DEFAULT_URL });
  assert.deepEqual(readChoice('{"choice":"no"}'), { choice: "no", url: DEFAULT_URL });
  assert.deepEqual(readChoice('{"choice":"yes","url":"https://m.example/x.js"}'), {
    choice: "yes",
    url: "https://m.example/x.js",
  });
  assert.equal(readChoice(null), null);
  assert.equal(readChoice("not json"), null);
  assert.equal(readChoice('{"choice":"maybe"}'), null);
});

test("code fences: a still-open fence is flagged, a closed one is not", () => {
  const [closed] = parse("```mermaid\nflowchart LR\n  A --> B\n```\n");
  assert.deepEqual(closed, { type: "code", lang: "mermaid", text: "flowchart LR\n  A --> B" });
  const [open] = parse("```mermaid\nflowchart LR\n  A -->");
  assert.equal(open.open, true);
  assert.equal(open.text, "flowchart LR\n  A -->");
});
