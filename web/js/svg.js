// SVG drawings in replies, with no third-party code. A ```svg block (or ```xml / ```html / a
// bare fence holding one <svg> element, or a raw <svg> at the start of a line, see `rawSvg`)
// is shown as a drawing with a Source/Drawing toggle. The source goes through our own small
// XML reader and is rebuilt from an allowlist: known SVG elements only (no <script>, no
// <foreignObject>, no unknown tags), no on* handlers, no href/xlink:href or url() that points
// outside the drawing, no @import or escapes in CSS. The result is shown as an <img> from a
// data: URL, where the browser runs no script and fetches nothing, so even a sanitizer bug
// cannot run code or leak data. The model text is never parsed as HTML by the page.

const MAX_SOURCE = 512 * 1024; // characters
const MAX_NODES = 20000;
const SVG_NS = "http://www.w3.org/2000/svg";
const XLINK_NS = "http://www.w3.org/1999/xlink";

const ALLOWED = [
  "svg", "g", "defs", "title", "desc", "symbol", "use", "switch", "view", "style",
  "path", "rect", "circle", "ellipse", "line", "polyline", "polygon", "image",
  "text", "tspan", "textPath", "marker", "pattern", "clipPath", "mask",
  "linearGradient", "radialGradient", "stop", "filter", "feBlend", "feColorMatrix",
  "feComponentTransfer", "feComposite", "feConvolveMatrix", "feDiffuseLighting",
  "feDisplacementMap", "feDistantLight", "feDropShadow", "feFlood", "feFuncA", "feFuncB",
  "feFuncG", "feFuncR", "feGaussianBlur", "feMerge", "feMergeNode", "feMorphology",
  "feOffset", "fePointLight", "feSpecularLighting", "feSpotLight", "feTile", "feTurbulence",
  "animate", "animateMotion", "animateTransform", "set", "mpath",
];
// Lower-case name -> the SVG spelling (models write lineargradient too).
const CANON = new Map(ALLOWED.map((n) => [n.toLowerCase(), n]));
const ANIMATIONS = new Set(["animate", "set", "animateTransform", "animateMotion"]);
const PREFIXED = new Set(["xlink:href", "xlink:title", "xml:space", "xml:lang"]);
const LOCAL_REF = /^#[\w.:-]+$/;
const DATA_IMAGE = /^data:image\/(png|jpeg|gif|webp);base64,[A-Za-z0-9+/=\s]+$/i;
const LOCAL_URL = /url\(\s*(["']?)#[\w.:-]+\1\s*\)/gi;
const ENTITIES = { lt: "<", gt: ">", amp: "&", quot: '"', apos: "'", nbsp: " " };

/** XML character and entity references to text; unknown named ones stay as written. */
export function decodeEntities(s) {
  return s.replace(/&(#x[0-9a-f]+|#\d+|[a-z]+);/gi, (m, e) => {
    if (e[0] !== "#") return ENTITIES[e] ?? m;
    const n = e[1] === "x" || e[1] === "X" ? parseInt(e.slice(2), 16) : parseInt(e.slice(1), 10);
    return n > 0 && n <= 0x10ffff && !(n >= 0xd800 && n <= 0xdfff) ? String.fromCodePoint(n) : "\ufffd";
  });
}

const ATTR = /\s*([^\s=/>]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+)))?/y;

// A small XML reader: a tree of {name, attrs: [[name, value]], kids} and text strings.
// Comments, processing instructions and DOCTYPEs (with any internal subset, so no custom
// entities) are skipped; CDATA is text. Mismatched end tags close up to their match.
function readXml(s) {
  const top = { name: "#root", attrs: [], kids: [] };
  const stack = [top];
  let nodes = 0;
  let i = 0;
  const text = (t) => t && stack.at(-1).kids.push(t);
  const skipTo = (end, from) => {
    const j = s.indexOf(end, from);
    return j === -1 ? s.length : j + end.length;
  };
  while (i < s.length) {
    const lt = s.indexOf("<", i);
    if (lt === -1) {
      text(decodeEntities(s.slice(i)));
      break;
    }
    text(decodeEntities(s.slice(i, lt)));
    if (s.startsWith("<!--", lt)) i = skipTo("-->", lt + 4);
    else if (s.startsWith("<![CDATA[", lt)) {
      const end = s.indexOf("]]>", lt);
      text(s.slice(lt + 9, end === -1 ? s.length : end));
      i = end === -1 ? s.length : end + 3;
    } else if (s.startsWith("<?", lt)) i = skipTo("?>", lt + 2);
    else if (s.startsWith("<!", lt)) {
      const gt = s.indexOf(">", lt);
      const bracket = s.indexOf("[", lt);
      i = bracket !== -1 && (gt === -1 || bracket < gt) ? skipTo("]>", bracket) : skipTo(">", lt);
    } else if (s[lt + 1] === "/") {
      const m = /^<\/([^\s>]+)\s*>/.exec(s.slice(lt, lt + 200));
      const name = m?.[1].toLowerCase();
      const at = m ? stack.findLastIndex((n) => n.name.toLowerCase() === name) : -1;
      if (at > 0) stack.length = at;
      i = m ? lt + m[0].length : lt + 2;
    } else {
      const m = /^<([A-Za-z_][\w.:-]*)/.exec(s.slice(lt, lt + 200));
      if (!m) {
        text("<");
        i = lt + 1;
        continue;
      }
      if (++nodes > MAX_NODES) throw new Error(`more than ${MAX_NODES} elements`);
      const node = { name: m[1], attrs: [], kids: [] };
      let j = lt + m[0].length;
      for (;;) {
        ATTR.lastIndex = j;
        const a = ATTR.exec(s);
        if (!a || a[0].trim() === "") break;
        node.attrs.push([a[1], decodeEntities(a[2] ?? a[3] ?? a[4] ?? "")]);
        j = ATTR.lastIndex;
      }
      while (/\s/.test(s[j] ?? "")) j++;
      const selfClose = s[j] === "/";
      if (selfClose) j++;
      if (s[j] === ">") j++;
      stack.at(-1).kids.push(node);
      if (!selfClose) stack.push(node);
      i = j;
    }
  }
  return top;
}

/** CSS (a style attribute or a <style> element) that loads nothing and has no escapes. */
export function safeCss(css) {
  if (/[\\]|@import|@font-face|expression\s*\(|javascript:|-moz-binding|behavior\s*:/i.test(css)) return false;
  return !/url\s*\(/i.test(css.replace(LOCAL_URL, ""));
}

// One attribute: the [name, value] to keep, or null (and why, in `removed`).
function cleanAttr(el, name, value, removed) {
  const lower = name.toLowerCase();
  if (lower.startsWith("on")) return removed.add("event handlers"), null;
  if (lower === "xmlns" || lower.startsWith("xmlns:")) return null; // set again on output
  if (name.includes(":") && !PREFIXED.has(lower)) return removed.add("foreign attributes"), null;
  if (!/^[A-Za-z_][\w.:-]*$/.test(name)) return null;
  const v = value.trim();
  if (lower === "href" || lower === "xlink:href") {
    if (LOCAL_REF.test(v) || (el === "image" && DATA_IMAGE.test(v))) return [lower, v];
    return removed.add("external links"), null;
  }
  if (lower === "style" ? !safeCss(value) : /url\s*\(/i.test(value.replace(LOCAL_URL, ""))) {
    return removed.add("external references"), null;
  }
  if (/(java|vb)script:|data:/i.test(value)) return removed.add("script URLs"), null;
  return [name, value];
}

function cleanNode(node, removed) {
  if (typeof node === "string") return node;
  const name = CANON.get(node.name.toLowerCase()) ?? (node.name.toLowerCase() === "a" ? "g" : null);
  if (!name) {
    removed.add(`<${node.name}>`);
    return null;
  }
  if (ANIMATIONS.has(name)) {
    const target = node.attrs.find(([n]) => n.toLowerCase() === "attributename")?.[1] ?? "";
    if (/href|^\s*on/i.test(target)) return removed.add("animated links"), null;
  }
  const seen = new Set(); // a repeated attribute is an XML error: keep the first
  const attrs = node.attrs
    .map(([n, v]) => cleanAttr(name, n, v, removed))
    .filter((a) => a && !seen.has(a[0].toLowerCase()) && seen.add(a[0].toLowerCase()));
  let kids = node.kids.map((k) => cleanNode(k, removed)).filter((k) => k !== null);
  if (name === "style") {
    const css = kids.filter((k) => typeof k === "string").join("");
    kids = safeCss(css) ? [css] : (removed.add("unsafe CSS"), []);
  }
  return { name, attrs, kids };
}

const escapeText = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
const escapeAttr = (s) => escapeText(s).replace(/"/g, "&quot;");

function write(node) {
  if (typeof node === "string") return escapeText(node);
  const attrs = node.attrs.map(([n, v]) => ` ${n}="${escapeAttr(v)}"`).join("");
  const kids = node.kids.map(write).join("");
  return kids ? `<${node.name}${attrs}>${kids}</${node.name}>` : `<${node.name}${attrs}/>`;
}

// An <img> sizes an SVG from its width/height; a viewBox-only or "100%" drawing gets the
// viewBox size instead of the browser's 300x150 default.
function sizeRoot(root) {
  const get = (n) => root.attrs.find(([a]) => a.toLowerCase() === n)?.[1];
  const box = get("viewbox")?.trim().split(/[\s,]+/).map(Number);
  if (!box || box.length !== 4 || !(box[2] > 0 && box[3] > 0)) return;
  const fixed = (v) => v !== undefined && !/%/.test(v);
  if (fixed(get("width")) || fixed(get("height"))) return;
  root.attrs = root.attrs.filter(([a]) => !["width", "height"].includes(a.toLowerCase()));
  root.attrs.push(["width", String(box[2])], ["height", String(box[3])]);
}

/**
 * The SVG text to show for `source`, rebuilt from the allowlist:
 * `{svg, removed}` where `removed` lists what was taken out. Throws if there is no <svg> root.
 */
export function sanitizeSvg(source) {
  if (source.length > MAX_SOURCE) throw new Error(`the SVG is larger than ${MAX_SOURCE / 1024} KiB`);
  const top = readXml(source);
  const raw = top.kids.find((k) => typeof k !== "string");
  if (!raw || raw.name.toLowerCase() !== "svg") throw new Error("no <svg> element");
  const removed = new Set();
  const root = cleanNode(raw, removed);
  sizeRoot(root);
  root.attrs.unshift(["xmlns", SVG_NS]);
  if (JSON.stringify(root).includes('"xlink:')) root.attrs.splice(1, 0, ["xmlns:xlink", XLINK_NS]);
  return { svg: write(root), removed: [...removed] };
}

/** A data: URL for an <img>. */
export const svgDataUrl = (svg) => "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg);

/** Whether a fenced code block is a drawing: ```svg, or one <svg> element in xml/html/no lang. */
export function isSvgCode(lang, text) {
  if (lang === "svg") return true;
  if (!["", "xml", "html"].includes(lang)) return false;
  return /^\s*(<\?xml[^>]*>\s*)?<svg[\s>]/i.test(text) && /<\/svg\s*>\s*$/i.test(text);
}

/** A raw <svg> at the start of a line (markdown.js shows it as a drawing). */
export const SVG_START = /^ {0,3}<svg(?=[\s>]|$)/i;

/** The lines from `start` (an SVG_START line) to its closing </svg>: [code block, next line].
 *  Tags are scanned across lines with their quoted values, so `<svg .../>` (even split over lines)
 *  opens nothing and a "/>" inside an attribute value doesn't close one; comments and CDATA are skipped. */
export function rawSvg(lines, start) {
  let depth = 0;
  let tag = null; // inside a tag: "open" (<svg), "close" (</svg), "other"
  let quote = null; // the quote char of the attribute value we're in
  let last = ""; // last non-space char of the tag outside quotes
  let skip = null; // inside <!-- --> or <![CDATA[ ]]>: the text that ends it
  let i = start;
  for (; i < lines.length; i++) {
    const l = lines[i];
    for (let j = 0; j < l.length; j++) {
      const c = l[j];
      if (skip) {
        if (l.startsWith(skip, j)) (j += skip.length - 1), (skip = null);
      } else if (tag) {
        if (quote) {
          if (c === quote) quote = null;
        } else if (c === '"' || c === "'") quote = c;
        else if (c === ">") {
          if (tag === "open" && last !== "/") depth++;
          tag = null;
        } else if (!/\s/.test(c)) last = c;
      } else if (c === "<") {
        if (l.startsWith("<!--", j)) (skip = "-->"), (j += 3);
        else if (l.startsWith("<![CDATA[", j)) (skip = "]]>"), (j += 8);
        else if (/^<svg(?=[\s>/]|$)/i.test(l.slice(j))) (tag = "open"), (last = ""), (j += 3);
        else if (/^<\/svg(?=[\s>]|$)/i.test(l.slice(j))) (tag = "close"), depth--, (j += 4);
        else if (/^<[a-z!?/]/i.test(l.slice(j, j + 2))) (tag = "other"), (last = "");
      }
    }
    if (!tag && !skip && depth <= 0) break;
  }
  const block = { type: "code", lang: "svg", text: lines.slice(start, i + 1).join("\n").trim() };
  return [i >= lines.length ? { ...block, open: true } : block, i + 1];
}

// ---------- browser only ----------

const cache = new Map(); // source -> {url, removed} or an Error; kept across re-renders
const showSource = new Set(); // sources the user toggled to their text
const flipped = new Set(); // sources shown on the other theme's background

function view(source) {
  let r = cache.get(source);
  if (!r) {
    try {
      const { svg, removed } = sanitizeSvg(source);
      r = { url: svgDataUrl(svg), removed };
    } catch (e) {
      r = e instanceof Error ? e : new Error(String(e));
    }
    if (cache.size >= 200) cache.delete(cache.keys().next().value);
    cache.set(source, r);
  }
  return r;
}

const el = (tag, props = {}, ...kids) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...kids);
  return node;
};

/** Turns the code block `node` built by markdown.js into a drawing with a source toggle. */
export function svgBlock(node, source, open) {
  if (open) return node; // still streaming: the source until the block is complete
  node.classList.add("svg-block");
  const r = view(source);
  if (r instanceof Error) {
    node.append(el("p", { className: "svg-note", textContent: `Not drawn: ${r.message}.` }));
    return node;
  }
  const pre = node.querySelector("pre");
  const toggle = el("button", { type: "button", className: "svg-view" });
  const bg = el("button", { type: "button", className: "svg-bg", textContent: "Background", title: "Light or dark background" });
  const img = el("img", { src: r.url, alt: "SVG drawing from the reply" });
  const drawing = el("div", { className: "svg-drawing" }, img);
  img.addEventListener("error", () => {
    if (img.isConnected) drawing.replaceChildren(el("p", { className: "svg-note", textContent: "The browser could not draw this SVG." }));
  });
  const update = () => {
    const src = showSource.has(source);
    pre.hidden = !src;
    drawing.hidden = src;
    bg.hidden = src;
    toggle.textContent = src ? "Drawing" : "Source";
    node.classList.toggle("svg-flip", flipped.has(source));
  };
  toggle.addEventListener("click", () => {
    if (!showSource.delete(source)) showSource.add(source);
    update();
  });
  bg.addEventListener("click", () => {
    if (!flipped.delete(source)) flipped.add(source);
    update();
  });
  node.querySelector(".copy-code").before(toggle, bg);
  pre.after(drawing);
  if (r.removed.length) node.append(el("p", { className: "svg-note", textContent: `Removed for safety: ${r.removed.join(", ")}.` }));
  update();
  return node;
}
