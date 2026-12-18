#!/usr/bin/env python3
"""Compare the generated blog posts with the hand-written HTML they replaced: structure, text, charts, pixels.

    python3 compare.py OLD NEW [--shots DIR] [--browser PATH] [--report FILE] [--only NAME ...]

OLD and NEW are site directories (OLD: e.g. `git archive website site` of the last hand-written version;
NEW: a `publish.sh --out` preview). For every post OLD/blog/2026-*.html with a NEW counterpart:

  structure  the body as a normalized element tree (whitespace collapsed, <b> = <strong>, bar widths as
             numbers, the new tag chips <span class="post-tags"> left out) must be equal
  text       the visible text (normalized whitespace, chips left out)
  charts     every bar's label, value text and width

With --shots, a headless Chrome (--browser, default chrome-headless-shell or chromium on PATH) takes a
full-page screenshot of the old and the new page at 1280 and 390 px wide, light and dark
(prefers-color-scheme), twice for the new page: as published, and with the tag chips hidden
(.post-tags { display: none }). Old and new are diffed pixel by pixel in the browser (canvas): % of pixels
that differ and the bounding boxes of the differing regions (16 px cells, joined). Side-by-side PNGs
(old | new | diff in red) go to DIR for every pair that differs. Network access is blocked except the two
local servers, so the GitHub-stars badge is missing on both sides alike. Standard library only.
"""

import argparse
import base64
import functools
import http.server
import json
import os
import pathlib
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from html.parser import HTMLParser

# ---------------------------------------------------------------- structure

VOID = {"br", "img", "meta", "link", "hr", "input", "source", "wbr", "use", "path", "rect"}
BLOCK = {"html", "head", "body", "main", "article", "header", "footer", "nav", "section", "p", "h1", "h2", "h3",
         "h4", "ul", "ol", "li", "div", "figure", "table", "thead", "tbody", "tr", "th", "td", "pre", "svg",
         "symbol", "g", "script", "title", "meta", "link", "style"}


class Node:
    def __init__(self, tag, attrs, parent):
        self.tag, self.attrs, self.parent, self.kids = tag, dict(attrs), parent, []


class Parser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Node("#root", {}, None)
        self.cur = self.root

    def handle_starttag(self, tag, attrs):
        n = Node(tag, attrs, self.cur)
        self.cur.kids.append(n)
        if tag not in VOID:
            self.cur = n

    def handle_startendtag(self, tag, attrs):
        self.cur.kids.append(Node(tag, attrs, self.cur))

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        n = self.cur
        while n is not None and n.tag != tag:
            n = n.parent
        if n is not None:
            self.cur = n.parent

    def handle_data(self, data):
        self.cur.kids.append(data)


def parse(text):
    p = Parser()
    p.feed(text)
    p.close()
    return p.root


def find(node, pred):
    if isinstance(node, str):
        return None
    if pred(node):
        return node
    for k in node.kids:
        r = find(k, pred)
        if r:
            return r


def tokens(node, out, in_pre=False):
    """Normalized token stream of an element tree."""
    for k in node.kids:
        if isinstance(k, str):
            out.append(("text", k if in_pre else re.sub(r"\s+", " ", k)))
            continue
        cls = k.attrs.get("class", "")
        if k.tag == "span" and cls == "post-tags":
            continue  # the new tag chips
        if k.tag == "small" and not any(isinstance(x, str) and x.strip() or not isinstance(x, str) for x in k.kids):
            continue  # an empty <small> draws nothing
        tag = "strong" if k.tag == "b" and "stat" not in (k.parent.attrs.get("class", "")) else k.tag
        attrs = {a: v for a, v in k.attrs.items()}
        if tag == "code" and attrs.get("class", "").startswith("language-"):
            del attrs["class"]
        if "style" in attrs:
            m = re.fullmatch(r"width:\s*([\d.]+)%", attrs["style"])
            if m:
                attrs["style"] = f"width:{float(m.group(1)):g}%"
        out.append(("open", tag, tuple(sorted(attrs.items()))))
        if tag not in VOID:
            tokens(k, out, in_pre or tag == "pre")
            out.append(("close", tag))
    return out


def normalize(toks):
    """Drop whitespace that cannot render: at block boundaries."""
    def block(t):
        return t[0] in ("open", "close") and t[1] in BLOCK
    out = []
    for i, t in enumerate(toks):
        if t[0] == "text":
            s = t[1]
            if i > 0 and block(toks[i - 1]):
                s = s.lstrip(" ")
            if i + 1 < len(toks) and block(toks[i + 1]):
                s = s.rstrip(" ")
            if s:
                out.append(("text", s))
        else:
            out.append(t)
    # merge adjacent text
    merged = []
    for t in out:
        if t[0] == "text" and merged and merged[-1][0] == "text":
            merged[-1] = ("text", merged[-1][1] + t[1])
        else:
            merged.append(t)
    return merged


def norm_pre(node):
    """Tokens, but text inside <pre> keeps its exact whitespace (normalize() only trims spaces at block edges,
    and a <pre>'s own text never touches a block edge except its first/last character, compared raw here)."""
    return normalize(tokens(node, []))


def show(t):
    if t[0] == "text":
        return repr(t[1][:80])
    if t[0] == "open":
        return "<" + t[1] + "".join(f' {a}="{v}"' for a, v in t[2]) + ">"
    return f"</{t[1]}>"


def visible_text(node):
    toks = norm_pre(node)
    text = "".join(t[1] if t[0] == "text" else " " for t in toks if not (t[0] == "open" and t[1] in ("script",)))
    return re.sub(r"\s+", " ", text).strip()


def charts(node):
    out = []
    for fig in iter_nodes(node, lambda n: n.tag == "figure"):
        rows = []
        for row in iter_nodes(fig, lambda n: n.attrs.get("class") == "bar-row"):
            lab = visible_text(row.kids[[i for i, k in enumerate(row.kids) if not isinstance(k, str)][0]])
            bars = []
            for b in iter_nodes(row, lambda n: n.attrs.get("class") in ("b", "b after")):
                i = find(b, lambda n: n.tag == "i")
                w = float(re.search(r"([\d.]+)%", i.attrs["style"]).group(1))
                bars.append((b.attrs["class"], visible_text(find(b, lambda n: n.tag == "span")), round(w, 2)))
            rows.append((lab, bars))
        out.append(rows)
    return out


def iter_nodes(node, pred):
    for k in node.kids:
        if isinstance(k, str):
            continue
        if pred(k):
            yield k
        yield from iter_nodes(k, pred)


def head_fields(root):
    def meta(attr, name):
        m = find(root, lambda n: n.tag == "meta" and n.attrs.get(attr) == name)
        return m.attrs.get("content") if m else None
    t = find(root, lambda n: n.tag == "title")
    return {"title": "".join(x for x in t.kids if isinstance(x, str)) if t else None,
            "description": meta("name", "description"), "og:title": meta("property", "og:title"),
            "og:description": meta("property", "og:description")}


def compare_structure(old_text, new_text):
    """-> (problems, notes). Problems break visual equality; notes are expected head differences."""
    old, new = parse(old_text), parse(new_text)
    problems, notes = [], []
    ho, hn = head_fields(old), head_fields(new)
    for k in ho:
        if ho[k] != hn[k]:
            notes.append(f"head {k}: {ho[k]!r} -> {hn[k]!r}")
    bo = find(old, lambda n: n.tag == "body")
    bn = find(new, lambda n: n.tag == "body")
    to, tn = norm_pre(bo), norm_pre(bn)
    if to != tn:
        i = next((i for i, (a, b) in enumerate(zip(to, tn)) if a != b), min(len(to), len(tn)))
        ctx_o = " ".join(show(t) for t in to[max(0, i - 3):i + 3])
        ctx_n = " ".join(show(t) for t in tn[max(0, i - 3):i + 3])
        problems.append(f"element tree differs at token {i}:\n      old: {ctx_o}\n      new: {ctx_n}")
    if visible_text(bo) != visible_text(bn):
        problems.append("visible text differs")
    co, cn = charts(bo), charts(bn)
    if co != cn:
        for k, (a, b) in enumerate(zip(co, cn)):
            if a != b:
                problems.append(f"chart {k + 1} differs: old {a} new {b}")
        if len(co) != len(cn):
            problems.append(f"{len(co)} charts old, {len(cn)} new")
    nbars = sum(len(bars) for c in co for _, bars in c)
    return problems, notes, len(co), nbars


# ---------------------------------------------------------------- browser (CDP over a raw WebSocket)

class WS:
    def __init__(self, url):
        m = re.match(r"ws://([^/:]+):(\d+)(/.*)", url)
        self.sock = socket.create_connection((m.group(1), int(m.group(2))))
        key = base64.b64encode(os.urandom(16)).decode()
        self.sock.sendall((f"GET {m.group(3)} HTTP/1.1\r\nHost: {m.group(1)}:{m.group(2)}\r\nUpgrade: websocket\r\n"
                           f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            buf += self.sock.recv(4096)
        if b" 101 " not in buf.split(b"\r\n")[0]:
            raise RuntimeError(buf[:200])
        self.rest = buf.split(b"\r\n\r\n", 1)[1]
        self.next_id = 0

    def _read(self, n):
        while len(self.rest) < n:
            chunk = self.sock.recv(1 << 20)
            if not chunk:
                raise RuntimeError("websocket closed")
            self.rest += chunk
        out, self.rest = self.rest[:n], self.rest[n:]
        return out

    def recv(self):
        data = b""
        while True:
            b0, b1 = self._read(2)
            n = b1 & 0x7F
            if n == 126:
                n = struct.unpack(">H", self._read(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self._read(8))[0]
            data += self._read(n)
            if b0 & 0x80:
                return json.loads(data)

    def send(self, obj):
        payload = json.dumps(obj).encode()
        mask = os.urandom(4)
        n = len(payload)
        head = bytes([0x81]) + (bytes([0x80 | n]) if n < 126 else
                                bytes([0x80 | 126]) + struct.pack(">H", n) if n < 65536 else
                                bytes([0x80 | 127]) + struct.pack(">Q", n))
        self.sock.sendall(head + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload)))

    def call(self, method, **params):
        self.next_id += 1
        self.send({"id": self.next_id, "method": method, "params": params})
        while True:
            msg = self.recv()
            if msg.get("id") == self.next_id:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})


class Browser:
    def __init__(self, exe):
        self.profile = tempfile.mkdtemp(prefix="cmp-chrome-")
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        self.proc = subprocess.Popen(
            [exe, "--headless", "--no-sandbox", "--disable-gpu", "--hide-scrollbars", f"--remote-debugging-port={port}",
             f"--user-data-dir={self.profile}", "--font-render-hinting=none", "--force-color-profile=srgb",
             "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(100):
            try:
                pages = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list"))
                page = next(p for p in pages if p["type"] == "page")
                break
            except Exception:
                time.sleep(0.1)
        else:
            raise RuntimeError("the browser did not start")
        self.ws = WS(page["webSocketDebuggerUrl"])
        self.ws.call("Page.enable")
        self.ws.call("Network.enable")
        self.ws.call("Emulation.setTimezoneOverride", timezoneId="UTC")

    def eval(self, expr, promise=False):
        r = self.ws.call("Runtime.evaluate", expression=expr, awaitPromise=promise, returnByValue=True)
        if "exceptionDetails" in r:
            raise RuntimeError(f"{expr[:60]}: {r['exceptionDetails']}")
        return r["result"].get("value")

    def shot(self, url, width, dark, hide_chips=False):
        self.ws.call("Network.setBlockedURLs", urls=["*shields.io*", "*githubusercontent*", "*github.com/*.png"])
        self.ws.call("Emulation.setDeviceMetricsOverride", width=width, height=900, deviceScaleFactor=1,
                     mobile=width < 600)
        self.ws.call("Emulation.setEmulatedMedia", media="screen", features=[
            {"name": "prefers-color-scheme", "value": "dark" if dark else "light"},
            {"name": "prefers-reduced-motion", "value": "reduce"}])
        self.ws.call("Page.navigate", url=url)
        for _ in range(200):
            time.sleep(0.05)
            try:
                if self.eval("document.readyState") == "complete" and self.eval("location.href") == url:
                    break
            except RuntimeError:
                pass
        if hide_chips:
            self.eval("document.head.insertAdjacentHTML('beforeend','<style>.post-tags{display:none!important}</style>')")
        self.eval("document.fonts.ready.then(() => 1)", promise=True)
        h = self.eval("Math.ceil(document.documentElement.getBoundingClientRect().height)")
        r = self.ws.call("Page.captureScreenshot", format="png", captureBeyondViewport=True,
                         clip={"x": 0, "y": 0, "width": width, "height": h, "scale": 1})
        return base64.b64decode(r["data"])

    def diff(self, url_a, url_b, want_png):
        """Pixel diff in a canvas on the comparison server's diff.html."""
        self.ws.call("Emulation.clearDeviceMetricsOverride")
        self.ws.call("Page.navigate", url=DIFF_PAGE_URL[0])
        for _ in range(100):
            time.sleep(0.05)
            if self.eval("document.readyState") == "complete" and self.eval("typeof diff") == "function":
                break
        return self.eval(f"diff({json.dumps(url_a)}, {json.dumps(url_b)}, {json.dumps(want_png)})", promise=True)

    def close(self):
        self.proc.terminate()
        self.proc.wait()
        shutil.rmtree(self.profile, ignore_errors=True)


DIFF_PAGE_URL = [None]
DIFF_JS = r"""<!doctype html><meta charset="utf-8"><body><script>
async function img(u) { const i = new Image(); i.src = u; await i.decode(); return i; }
function data(i, w, h) {
  const c = new OffscreenCanvas(w, h), x = c.getContext("2d", { willReadFrequently: true });
  x.drawImage(i, 0, 0); return x.getImageData(0, 0, w, h).data;
}
async function diff(ua, ub, wantPng) {
  const a = await img(ua), b = await img(ub);
  const W = Math.max(a.width, b.width), H = Math.max(a.height, b.height);
  const da = data(a, W, H), db = data(b, W, H);
  const C = 16, gw = Math.ceil(W / C), gh = Math.ceil(H / C), grid = new Uint8Array(gw * gh);
  let n = 0;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const k = (y * W + x) * 4;
    if (da[k] !== db[k] || da[k + 1] !== db[k + 1] || da[k + 2] !== db[k + 2] || da[k + 3] !== db[k + 3]) {
      n++; grid[((y / C) | 0) * gw + ((x / C) | 0)] = 1;
    }
  }
  const boxes = [], seen = new Uint8Array(gw * gh);
  for (let s = 0; s < grid.length; s++) {
    if (!grid[s] || seen[s]) continue;
    let x0 = 1e9, y0 = 1e9, x1 = -1, y1 = -1; const st = [s]; seen[s] = 1;
    while (st.length) {
      const c = st.pop(), cx = c % gw, cy = (c / gw) | 0;
      x0 = Math.min(x0, cx); x1 = Math.max(x1, cx); y0 = Math.min(y0, cy); y1 = Math.max(y1, cy);
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const nx = cx + dx, ny = cy + dy;
        if (nx < 0 || ny < 0 || nx >= gw || ny >= gh) continue;
        const t = ny * gw + nx; if (grid[t] && !seen[t]) { seen[t] = 1; st.push(t); }
      }
    }
    boxes.push([x0 * C, y0 * C, Math.min(W, (x1 + 1) * C) - x0 * C, Math.min(H, (y1 + 1) * C) - y0 * C]);
  }
  boxes.sort((p, q) => q[2] * q[3] - p[2] * p[3]);
  const out = { w: W, h: H, ha: a.height, hb: b.height, n, pct: 100 * n / (W * H), boxes: boxes.slice(0, 12), nboxes: boxes.length };
  if (wantPng && n) {
    const g = 12, c = new OffscreenCanvas(W * 3 + 2 * g, H), x = c.getContext("2d");
    x.fillStyle = "#808080"; x.fillRect(0, 0, c.width, H);
    x.drawImage(a, 0, 0); x.drawImage(b, W + g, 0);
    x.globalAlpha = 0.35; x.drawImage(b, 2 * (W + g), 0); x.globalAlpha = 1;
    const d = x.getImageData(2 * (W + g), 0, W, H);
    for (let y = 0; y < H; y++) for (let xx = 0; xx < W; xx++) {
      const k = (y * W + xx) * 4;
      if (da[k] !== db[k] || da[k + 1] !== db[k + 1] || da[k + 2] !== db[k + 2]) { d.data[k] = 255; d.data[k + 1] = 0; d.data[k + 2] = 0; d.data[k + 3] = 255; }
    }
    x.putImageData(d, 2 * (W + g), 0);
    x.strokeStyle = "#ff00ff"; x.lineWidth = 2;
    for (const [bx, by, bw, bh] of out.boxes) { x.strokeRect(bx, by, bw, bh); x.strokeRect(W + g + bx, by, bw, bh); }
    const blob = await c.convertToBlob({ type: "image/png" });
    const buf = new Uint8Array(await blob.arrayBuffer());
    let s = ""; for (let i = 0; i < buf.length; i += 0x8000) s += String.fromCharCode.apply(null, buf.subarray(i, i + 0x8000));
    out.png = btoa(s);
  }
  return out;
}
</script>"""


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


def serve(directory):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(directory)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/"


def find_browser(given):
    for c in [given, os.path.expanduser("~/.cache/chrome-headless-shell/chrome-headless-shell-linux64/chrome-headless-shell"),
              shutil.which("chrome-headless-shell"), shutil.which("chromium"), shutil.which("chromium-browser"),
              shutil.which("google-chrome")]:
        if c and os.path.exists(c):
            return c
    sys.exit("compare.py: no headless browser found; pass --browser")


# ---------------------------------------------------------------- main

VARIANTS = [(1280, False), (1280, True), (390, False), (390, True)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--shots")
    ap.add_argument("--browser")
    ap.add_argument("--report")
    ap.add_argument("--keep", nargs="*", default=[], help="posts whose side-by-sides are saved even if identical")
    ap.add_argument("--extra", nargs="*", default=[], help="other pages to shoot (paths in NEW, old too if present)")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    old, new = pathlib.Path(a.old), pathlib.Path(a.new)
    posts = sorted(p.name for p in (old / "blog").glob("2026-*.html"))
    if a.only:
        posts = [p for p in posts if any(o in p for o in a.only)]
    lines, all_ok = [], True
    results = {}
    for name in posts:
        if not (new / "blog" / name).exists():
            lines.append(f"{name}: MISSING in new")
            all_ok = False
            continue
        problems, notes, ncharts, nbars = compare_structure((old / "blog" / name).read_text(),
                                                            (new / "blog" / name).read_text())
        results[name] = {"problems": problems, "notes": notes, "charts": ncharts, "bars": nbars, "shots": {}}
        all_ok &= not problems
        print(f"{name}: structure {'identical' if not problems else 'DIFFERS'} ({ncharts} charts, {nbars} bars)",
              flush=True)
        for p in problems:
            print("   ", p)

    if a.shots:
        outdir = pathlib.Path(a.shots)
        outdir.mkdir(parents=True, exist_ok=True)
        work = pathlib.Path(tempfile.mkdtemp(prefix="cmp-shots-"))
        (work / "diff.html").write_text(DIFF_JS)
        so, uo = serve(old)
        sn, un = serve(new)
        sw, uw = serve(work)
        DIFF_PAGE_URL[0] = uw + "diff.html"
        br = Browser(find_browser(a.browser))
        try:
            pages = [f"blog/{n}" for n in posts if n in results] + a.extra
            for page in pages:
                name = page.split("/")[-1]
                entry = results.setdefault(name, {"problems": [], "notes": [], "charts": 0, "bars": 0, "shots": {}})
                for width, dark in VARIANTS:
                    tag = f"{width}-{'dark' if dark else 'light'}"
                    base = page.replace("/", "_").removesuffix(".html")
                    have_old = (old / page).exists()
                    (work / f"{base}.{tag}.new.png").write_bytes(br.shot(un + page, width, dark))
                    if not have_old:
                        shutil.copy(work / f"{base}.{tag}.new.png", outdir / f"{base}.{tag}.new.png")
                        entry["shots"][tag] = None
                        continue
                    (work / f"{base}.{tag}.old.png").write_bytes(br.shot(uo + page, width, dark))
                    (work / f"{base}.{tag}.nochips.png").write_bytes(br.shot(un + page, width, dark, hide_chips=True))
                    keep = any(k in page for k in a.keep)
                    d1 = br.diff(uw + f"{base}.{tag}.old.png", uw + f"{base}.{tag}.nochips.png", True)
                    d2 = br.diff(uw + f"{base}.{tag}.old.png", uw + f"{base}.{tag}.new.png", keep or page in a.extra)
                    for d, kind in ((d1, "nochips"), (d2, "published")):
                        png = d.pop("png", None)
                        if png and ((kind == "published" and (keep or page in a.extra)) or (kind == "nochips" and d["n"])):
                            (outdir / f"{base}.{tag}.{kind}.side-by-side.png").write_bytes(base64.b64decode(png))
                    entry["shots"][tag] = {"nochips": d1, "published": d2}
                    print(f"  {page} {tag}: chips hidden {d1['pct']:.4f}% ({d1['n']} px, {d1['nboxes']} regions), "
                          f"published {d2['pct']:.3f}% ({d2['nboxes']} regions; height {d2['ha']} -> {d2['hb']})",
                          flush=True)
                    all_ok &= d1["n"] == 0 or page in a.extra
        finally:
            br.close()
            so.shutdown()
            sn.shutdown()
            sw.shutdown()
            shutil.rmtree(work, ignore_errors=True)

    # report
    out = [f"Old (hand-written) vs new (generated from .md) blog pages: {len(posts)} posts.", ""]
    for name, r in results.items():
        if not r["charts"] and not r["bars"] and not r["problems"] and r["shots"] and name not in posts:
            out.append(f"{name}: changed on purpose (tag bar, chips); structure not compared, pixels below")
            for tag, s in r["shots"].items():
                if s is None:
                    out.append(f"    {tag}: new page only (no old counterpart)")
                else:
                    d = s["published"]
                    out.append(f"    {tag}: {d['pct']:.3f}% differ (height {d['ha']} -> {d['hb']} px)")
            continue
        verdict = "identical structure" if not r["problems"] else "STRUCTURE DIFFERS"
        out.append(f"{name}: {verdict}; {r['charts']} charts, {r['bars']} bars same labels/values/widths"
                   if not r["problems"] else f"{name}: {verdict}")
        out += [f"    {p}" for p in r["problems"]]
        out += [f"    note: {n}" for n in r["notes"]]
        for tag, s in r["shots"].items():
            if s is None:
                out.append(f"    {tag}: new page only (no old counterpart)")
                continue
            d1, d2 = s["nochips"], s["published"]
            v1 = "pixel-identical" if not d1["n"] else f"{d1['pct']:.4f}% differ, regions {d1['boxes']}"
            if d1["n"] and name.endswith("index.html"):
                v1 += " (intended: the tag bar and the cards' chips, which are not .post-tags)"
            out.append(f"    {tag}: chips hidden: {v1}; as published: {d2['pct']:.3f}% differ"
                       f" (height {d2['ha']} -> {d2['hb']} px; tag chips)")
    out.append("")
    out.append("RESULT: " + ("all posts identical apart from the tag chips" if all_ok else "differences found"))
    text = "\n".join(out) + "\n"
    if a.report:
        pathlib.Path(a.report).write_text(text)
    print(text)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
