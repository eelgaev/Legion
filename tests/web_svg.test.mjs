// Run with: node --test tests/web_svg.test.mjs
// The SVG sanitizer in svg.js (pure: our own XML reader, no DOM) and the markdown hooks that
// hand drawings to it. Showing the drawing needs a browser.
import assert from "node:assert/strict";
import test from "node:test";
import { parse } from "../web/js/markdown.js";
import { decodeEntities, isSvgCode, safeCss, sanitizeSvg, svgDataUrl } from "../web/js/svg.js";

const clean = (s) => sanitizeSvg(s).svg;

test("a plain drawing survives, with the SVG namespace set", () => {
  const src = '<svg viewBox="0 0 10 10" width="10" height="10"><circle cx="5" cy="5" r="4" fill="red"/></svg>';
  assert.equal(
    clean(src),
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10" width="10" height="10"><circle cx="5" cy="5" r="4" fill="red"/></svg>',
  );
  assert.deepEqual(sanitizeSvg(src).removed, []);
});

test("scripts, foreignObject and unknown elements are dropped with their content", () => {
  const { svg, removed } = sanitizeSvg(
    '<svg><script>alert(1)</script><foreignObject><div onclick="x()">hi</div></foreignObject><iframe src="//e.x"/><rect/></svg>',
  );
  assert.equal(svg, '<svg xmlns="http://www.w3.org/2000/svg"><rect/></svg>');
  assert.deepEqual(removed, ["<script>", "<foreignObject>", "<iframe>"]);
  assert.ok(!clean("<svg><SCRIPT>alert(1)</SCRIPT></svg>").includes("alert"));
  assert.ok(!clean("<svg><feImage href='https://e.x/a.png'/></svg>").includes("e.x"));
});

test("event handlers are dropped, whatever their case", () => {
  const svg = clean('<svg onload="alert(1)"><rect OnClick="x()" onMouseOver=\'y()\' width="3"/></svg>');
  assert.equal(svg, '<svg xmlns="http://www.w3.org/2000/svg"><rect width="3"/></svg>');
});

test("links stay inside the drawing", () => {
  const svg = clean(
    '<svg xmlns:xlink="http://www.w3.org/1999/xlink"><defs><path id="p" d="M0 0"/></defs>' +
      '<use href="#p"/><use xlink:href="#p"/><use href="https://e.x/s.svg#p"/><use xlink:href="other.svg#p"/>' +
      '<a href="javascript:alert(1)"><text>t</text></a></svg>',
  );
  assert.ok(svg.includes('<use href="#p"/>'));
  assert.ok(svg.includes('<use xlink:href="#p"/>'));
  assert.ok(svg.includes('xmlns:xlink="http://www.w3.org/1999/xlink"'));
  assert.ok(!svg.includes("e.x") && !svg.includes("other.svg") && !svg.includes("javascript"));
  assert.ok(svg.includes("<g><text>t</text></g>")); // <a> becomes a group: an image has no links
});

test("images: data: rasters only", () => {
  const ok = "data:image/png;base64,iVBORw0KGgo=";
  assert.ok(clean(`<svg><image href="${ok}"/></svg>`).includes(ok));
  assert.ok(!clean('<svg><image href="https://e.x/a.png"/></svg>').includes("e.x"));
  assert.ok(!clean('<svg><image href="data:image/svg+xml,<svg/>"/></svg>').includes("data:"));
  assert.ok(!clean('<svg><rect fill="data:x"/></svg>').includes("data:"));
});

test("url() only to ids in the drawing; CSS can't import or escape", () => {
  const svg = clean(
    '<svg><rect fill="url(#g)" stroke="url(\'#h\')"/><rect fill="url(https://e.x/f.svg#g)"/>' +
      '<rect style="fill:red;stroke:url(#g)"/><rect style="background:url(//e.x/a)"/>' +
      '<style>@import url(https://e.x/a.css); rect{fill:red}</style><style>.a{fill:blue}</style></svg>',
  );
  assert.ok(svg.includes('fill="url(#g)"') && svg.includes("stroke=\"url('#h')\""));
  assert.ok(svg.includes('style="fill:red;stroke:url(#g)"'));
  assert.ok(!svg.includes("e.x"));
  assert.ok(svg.includes("<style>.a{fill:blue}</style>"));
  assert.equal(safeCss("fill:red"), true);
  assert.equal(safeCss("fill:u\\72l(x)"), false); // CSS escapes could hide url()
  assert.equal(safeCss("@IMPORT 'x'"), false);
  assert.equal(safeCss("src: URL( x )"), false);
});

test("animations may not rewrite links or handlers", () => {
  const svg = clean(
    '<svg><a><set attributeName="href" to="javascript:alert(1)"/><animate attributeName="xlink:href" values="javascript:x"/>' +
      '<animate attributeName="opacity" values="0;1" dur="1s"/></a></svg>',
  );
  assert.ok(!svg.includes("javascript"));
  assert.ok(svg.includes('<animate attributeName="opacity" values="0;1" dur="1s"/>'));
});

test("XML details: entities, CDATA, comments, DOCTYPE, case, escaping, duplicates", () => {
  assert.equal(decodeEntities("&lt;&#65;&#x42;&amp;&nbsp;&foo;"), "<AB& &foo;");
  const svg = clean(
    '<?xml version="1.0"?><!DOCTYPE svg [<!ENTITY x "boom">]><!-- c --><SVG><text>a &lt; b &amp;x;</text>' +
      '<text><![CDATA[<script>1</script>]]></text><linearGradient id="g"/><lineargradient id="h"/>' +
      '<rect width="1" width="2" title="&quot;q&quot;"/></SVG>',
  );
  assert.ok(svg.startsWith('<svg xmlns="http://www.w3.org/2000/svg">'));
  assert.ok(svg.includes("<text>a &lt; b &amp;x;</text>")); // no custom entities
  assert.ok(svg.includes("<text>&lt;script&gt;1&lt;/script&gt;</text>")); // CDATA is text
  assert.ok(svg.includes('<linearGradient id="g"/><linearGradient id="h"/>'));
  assert.ok(svg.includes('<rect width="1" title="&quot;q&quot;"/>'));
  assert.ok(!svg.includes("boom") && !svg.includes("<!"));
});

test("a viewBox-only or 100% drawing gets the viewBox size", () => {
  assert.ok(clean('<svg viewBox="0 0 200 100"/>').includes('width="200" height="100"'));
  assert.ok(clean('<svg width="100%" viewBox="0,0,64,32"/>').includes('width="64" height="32"'));
  assert.ok(!clean('<svg width="100%" viewBox="0,0,64,32"/>').includes("100%"));
  assert.ok(clean('<svg width="50" viewBox="0 0 64 32"/>').includes('width="50"'));
});

test("unclosed tags close at the end; no <svg> root is an error", () => {
  assert.equal(clean("<svg><g><rect>"), '<svg xmlns="http://www.w3.org/2000/svg"><g><rect/></g></svg>');
  assert.throws(() => sanitizeSvg("<div><svg/></div>"), /no <svg> element/);
  assert.throws(() => sanitizeSvg("just text"), /no <svg> element/);
  assert.throws(() => sanitizeSvg("<svg>" + "x".repeat(600 * 1024) + "</svg>"), /larger than/);
});

test("the data: URL encodes the whole drawing", () => {
  const url = svgDataUrl('<svg xmlns="http://www.w3.org/2000/svg"><text>#1 & 100%</text></svg>');
  assert.ok(url.startsWith("data:image/svg+xml;charset=utf-8,%3Csvg"));
  assert.ok(!/[#<>"\s]/.test(url.slice(5)));
});

test("which code blocks are drawings", () => {
  assert.equal(isSvgCode("svg", "anything"), true);
  assert.equal(isSvgCode("xml", '<?xml version="1.0"?>\n<svg width="1"></svg>'), true);
  assert.equal(isSvgCode("html", "<svg>\n</svg>\n"), true);
  assert.equal(isSvgCode("", "<svg></svg>"), true);
  assert.equal(isSvgCode("html", "<div><svg></svg></div>"), false);
  assert.equal(isSvgCode("xml", "<svg>"), false); // not the whole block
  assert.equal(isSvgCode("js", "<svg></svg>"), false);
});

test("raw <svg> lines in a reply become an svg code block", () => {
  const blocks = parse('Here:\n<svg viewBox="0 0 1 1">\n  <svg><rect/></svg>\n</svg>\nDone.');
  assert.deepEqual(
    blocks.map((b) => b.type),
    ["paragraph", "code", "paragraph"],
  );
  assert.deepEqual(blocks[1], { type: "code", lang: "svg", text: '<svg viewBox="0 0 1 1">\n  <svg><rect/></svg>\n</svg>' });
  const [open] = parse("<svg>\n<rect"); // still streaming
  assert.equal(open.open, true);
  const [p] = parse("an <svg> mid-line stays text");
  assert.equal(p.type, "paragraph");
});

test("a self-closing <svg/>, even over several lines, keeps the rest of the reply out", () => {
  for (const src of ['<svg width="4"/>\nAfter.', '<svg\n  width="4"\n/>\nAfter.']) {
    const blocks = parse(src);
    assert.deepEqual(blocks.map((b) => [b.type, b.open ?? false]), [["code", false], ["paragraph", false]], src);
  }
});

test('a "/>" inside a quoted value does not close the drawing', () => {
  const blocks = parse('<svg aria-label="a/>b">\n<rect/>\n</svg>\nAfter.');
  assert.deepEqual(blocks.map((b) => b.type), ["code", "paragraph"]);
  assert.equal(blocks[0].text, '<svg aria-label="a/>b">\n<rect/>\n</svg>');
});

test("comments and text with quotes or > don't throw the depth off", () => {
  const blocks = parse("<svg>\n<!-- don't </svg> -->\n<text>a > b's</text>\n</svg>\nAfter.");
  assert.deepEqual(blocks.map((b) => b.type), ["code", "paragraph"]);
});

test("CDATA with an apostrophe or a fake </svg> stays inside the drawing", () => {
  const blocks = parse("<svg>\n<style><![CDATA[\n.a::after { content: 'it's </svg>'; }\n]]></style>\n</svg>\nAfter.");
  assert.deepEqual(blocks.map((b) => [b.type, b.open ?? false]), [["code", false], ["paragraph", false]]);
});
