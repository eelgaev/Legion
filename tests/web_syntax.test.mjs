// Run with: node --test tests/web_syntax.test.mjs
// The pure parts of syntax.js (which fences get colours, highlight.js scope classes) and its
// pinned CDN file. Colouring needs a browser and the CDN script.
import assert from "node:assert/strict";
import test from "node:test";
import { DEFAULT_SRI as MERMAID_SRI } from "../web/js/mermaid.js";
import { readChoice, scriptAttrs } from "../web/js/optional.js";
import { DEFAULT_SRI, DEFAULT_URL, HLJS_VERSION, languageFor, scopeClass, wantsColour } from "../web/js/syntax.js";

test("the default is the pinned cdnjs common bundle with its own sha512 SRI hash", () => {
  assert.equal(DEFAULT_URL, `https://cdnjs.cloudflare.com/ajax/libs/highlight.js/${HLJS_VERSION}/highlight.min.js`);
  assert.match(DEFAULT_SRI, /^sha512-[A-Za-z0-9+/]{86}==$/);
  assert.notEqual(DEFAULT_SRI, MERMAID_SRI);
  assert.deepEqual(scriptAttrs(DEFAULT_URL, DEFAULT_URL, DEFAULT_SRI), {
    src: DEFAULT_URL,
    integrity: DEFAULT_SRI,
    crossorigin: "anonymous",
  });
  const mirror = "http://192.0.2.7/hljs/highlight.min.js";
  assert.deepEqual(scriptAttrs(mirror, DEFAULT_URL, DEFAULT_SRI), { src: mirror });
  assert.deepEqual(readChoice('{"choice":"no","url":null}', DEFAULT_URL), { choice: "no", url: DEFAULT_URL });
});

// The languages of highlight.js's common bundle (cdnjs highlight.min.js 11.x), with aliases.
const BUNDLE = new Set(
  "rust rs python py c h cpp cc javascript js typescript ts bash sh shell console json yaml yml sql go golang xml html diff".split(" "),
);
const known = (name) => BUNDLE.has(name);

test("fences in the required languages map to a bundled grammar", () => {
  for (const lang of ["rust", "python", "c", "cpp", "javascript", "js", "typescript", "ts", "bash", "sh", "json", "yaml", "sql", "go"])
    assert.equal(languageFor(lang, known), lang, lang);
  for (const lang of ["cuda", "cu", "cuh"]) assert.equal(languageFor(lang, known), "cpp", lang); // CUDA is C++
  assert.equal(languageFor("jsonl", known), "json");
});

test("no language, plain text or an unknown language stays plain (no auto-detect)", () => {
  for (const lang of ["", "text", "txt", "plaintext", "output"]) {
    assert.equal(wantsColour(lang), false, lang);
    assert.equal(languageFor(lang, () => true), null, lang);
  }
  assert.equal(wantsColour("cobol"), true); // asked about: the bundle is not known before it loads
  assert.equal(languageFor("cobol", known), null);
});

test("scope classes match highlight.js's own", () => {
  assert.equal(scopeClass("keyword"), "hljs-keyword");
  assert.equal(scopeClass("title.function"), "hljs-title function_");
  assert.equal(scopeClass("title.class.inherited"), "hljs-title class_ inherited__");
  assert.equal(scopeClass("language:css"), "language-css");
});
