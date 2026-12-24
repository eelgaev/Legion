#!/usr/bin/env python3
"""Build the blog from its Markdown sources, in place on a site directory.

    python3 blog.py <site dir>            build: posts, both post lists, tag pages, feed; then check
    python3 blog.py --render <post.md>    print one post's HTML (for a quick look)
    python3 blog.py --self-test <site>    check the chart kinds on blog/_template.md's examples (publish.sh --check)

Sources (in <site>/blog):
  YYYY-MM-DD-slug.md   one post: a header between two "---" lines, then Markdown (see site/README.md)
  tags.txt             the allowed tags: "slug  Display name" per line
  _template.md         a sample post; files starting with "_" are never published
The page around each post is tools/post_page.html.

Output (in <site>): blog/YYYY-MM-DD-slug.html per post, the cards in <ul class="post-list"> of blog/index.html
and index.html (newest first), the tag bar on blog/index.html, blog/tag/<slug>.html per tag, blog/feed.xml.
The .md sources, tags.txt and _template.* are removed from the site directory afterwards, so run it on a
staged copy (publish.sh does). Drafts (draft: true) are left out everywhere. Any error stops the build.
Python standard library only.
"""

import datetime
import hashlib
import html
import math
import pathlib
import re
import sys

TOOLS = pathlib.Path(__file__).resolve().parent
SITE_URL = "https://eelgaev.github.io/Legion/"
REPO = "https://github.com/eelgaev/Legion"
PR_URL = REPO + "/pull/"

# A post's title names the model it is about, unless its header says general: true.
MODELS = [
    "Qwen4-35B-A3B", "Qwen4", "Qwen3.8-Flash-Next", "Flash-Next", "Qwen3.8-27B", "Gemma 4", "GLM-5.3-Flash",
    "GLM", "Fara", "Muse", "DeepSeek", "Kimi", "NemoChonk",
]

# Nothing private on a public page: host names, addresses, local paths, the issue tracker's host.
PRIVACY = [
    (re.compile(r"(?<![\w/-])spark2?(?![\w/-])"), "host name (lower-case spark)"),
    (re.compile(r"(?<![\w-])nas\d*(?![\w-])"), "host name"),
    (re.compile(r"(?<![\w.])/(home|root|mnt)/"), "local path"),
    (re.compile(r"\b(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})\b"), "IP address"),
]
# On the Benchmarks pages, whose texts other people write, these are ordinary words ("two of my spark boxes").
ORDINARY = {"spark", "nas"}
# Private host names (and the issue tracker's host), kept as hashes so that this public file does not name
# them: sha256 of the lower-case word, first 16 hex digits. Add one with
#   python3 -c 'import hashlib,sys; print(hashlib.sha256(sys.argv[1].encode()).hexdigest()[:16])' NAME
PRIVATE_WORDS = {'8e7803c9679acd8b', 'db88950fe9856966', '34659fd61a72a852', '8c190a885d3e67b3'}
# Addresses that are fine: localhost, any-address and the RFC 5737 documentation ranges.
IP_OK = re.compile(r"^(127\.0\.0\.1|0\.0\.0\.0|192\.0\.2\.\d+|198\.51\.100\.\d+|203\.0\.113\.\d+)$")
# Our own repository's URLs may contain words like "spark" (docs/run/spark/...).
OWN_URL = re.compile(r'(href|src)="https://(github\.com/eelgaev/Legion|eelgaev\.github\.io/Legion)[^"]*"')


class BuildError(Exception):
    pass


def fail(where, msg):
    raise BuildError(f"{where}: {msg}")


# ---------------------------------------------------------------- inline Markdown

INLINE_TAGS = re.compile(r"</?(br|sub|sup|kbd|small|span|abbr|mark|b|i|em|strong|code|a)(\s[^<>]*)?/?>")
ENTITY = re.compile(r"&(#\d+|#x[0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]*);")
PUNCT = set("\\`*_{}[]()#+-.!|<>&\"'~:@$%^=;,/?")


def esc(text):
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def inline(src, where):
    """Inline Markdown: `code`, **bold**, *italic*, [text](url), <url>, \\-escapes, entities, a few inline tags."""
    out = []
    stack = []  # open ** / * markers
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c == "\\" and i + 1 < n and src[i + 1] in PUNCT:
            out.append(esc(src[i + 1]))
            i += 2
        elif c == "`":
            j = i
            while j < n and src[j] == "`":
                j += 1
            ticks = src[i:j]
            end = src.find(ticks, j)
            while end != -1 and end + len(ticks) < n and src[end + len(ticks)] == "`":
                end = src.find(ticks, end + len(ticks) + 1)
            if end == -1:
                fail(where, f"unclosed code span: {src[i:i + 40]!r}")
            code = src[j:end].replace("\n", " ")
            if len(code) > 1 and code[0] == " " and code[-1] == " " and code.strip():
                code = code[1:-1]
            out.append(f"<code>{esc(code)}</code>")
            i = end + len(ticks)
        elif src.startswith("**", i):
            if stack and stack[-1] == "**":
                stack.pop()
                out.append("</strong>")
            else:
                stack.append("**")
                out.append("<strong>")
            i += 2
        elif c == "*":
            if stack and stack[-1] == "*":
                stack.pop()
                out.append("</em>")
            else:
                stack.append("*")
                out.append("<em>")
            i += 1
        elif c == "[":
            j, depth = i + 1, 1
            while j < n and depth:
                if src[j] == "\\":
                    j += 2
                    continue
                depth += {"[": 1, "]": -1}.get(src[j], 0)
                j += 1
            if depth == 0 and j < n and src[j] == "(":
                k = src.find(")", j)
                if k == -1:
                    fail(where, f"unclosed link target: {src[i:i + 60]!r}")
                url = src[j + 1:k].strip()
                if not url or " " in url:
                    fail(where, f"bad link target {url!r}")
                out.append(f'<a href="{html.escape(url)}">{inline(src[i + 1:j - 1], where)}</a>')
                i = k + 1
            else:
                out.append("[")
                i += 1
        elif c == "<":
            m = re.match(r"<(https?://[^\s<>]+)>", src[i:])
            t = INLINE_TAGS.match(src, i)
            if m:
                url = m.group(1)
                out.append(f'<a href="{html.escape(url)}">{esc(url)}</a>')
                i += m.end()
            elif t:
                out.append(t.group(0))
                i = t.end()
            elif i + 1 < n and (src[i + 1].isalpha() or src[i + 1] in "/!?"):
                fail(where, f"unknown inline HTML {src[i:i + 30]!r} (write \\< for a literal <)")
            else:
                out.append("&lt;")
                i += 1
        elif c == "&":
            m = ENTITY.match(src, i)
            if m:
                if html.unescape(m.group(0)) == m.group(0):
                    fail(where, f"unknown entity {m.group(0)}")
                out.append(m.group(0))
                i = m.end()
            else:
                out.append("&amp;")
                i += 1
        elif c == ">":
            out.append("&gt;")
            i += 1
        else:
            out.append(c)
            i += 1
    if stack:
        fail(where, f"unclosed {' '.join(stack)} in {src[:60]!r} (write \\* for a literal *)")
    return "".join(out)


# ---------------------------------------------------------------- charts

NUMBER = re.compile(r"^\s*([-−]?[\d,]*\.?\d+)")
DIRECTIVE = re.compile(r"^(title|note|series|hardware|max|widths):\s?(.*)$")
CLI = re.compile(r"^cli ([^:,]+)(,[^:]*)?:\s?(.*)$")


def fmt_width(w, whole):
    if whole:
        return str(round(w))
    w = round(w, 1)
    return "100" if w == 100 else f"{w:.1f}"


def chart(lines, where, strict):
    """A ```chart block -> <figure class="chart">. Fixed layout: title, notes, legend, bars, Hardware, CLI."""
    if any(re.match(r"^kind:", l) for l in lines):
        return chart_kind(lines, where, strict)
    parts, rows, scale, whole = [], [], None, False
    seen = {"hardware": False, "cli": False, "title": False}
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        i += 1
        if not line.strip():
            continue
        m, c = DIRECTIVE.match(line), CLI.match(line)
        if c:
            cmd = [c.group(3)]
            while cmd[-1].endswith("\\") and i < len(lines):
                cmd.append(lines[i].rstrip())
                i += 1
            if not cmd[0].strip():
                fail(where, "cli line without a command")
            label = f"CLI ({esc(c.group(1).strip())}){esc(c.group(2) or '')}:"
            parts.append((5, f'<p class="note">{label}</p>\n<pre><code>{code_html(chr(10).join(cmd), "sh")}</code></pre>'))
            seen["cli"] = True
        elif m:
            key, val = m.group(1), m.group(2).strip()
            if key == "title":
                parts.append((0, f"<h3>{inline(val, where)}</h3>"))
                seen["title"] = True
            elif key == "note":
                parts.append((1, f'<p class="note">{inline(val, where)}</p>'))
            elif key == "hardware":
                if not val:
                    fail(where, "empty hardware:")
                parts.append((4, f'<p class="note">Hardware: {inline(val, where)}</p>'))
                seen["hardware"] = True
            elif key == "series":
                names = [s.strip() for s in split_cells(val)]
                if len(names) != 2:
                    fail(where, f"series: needs two names (before | after), got {val!r}")
                parts.append((2, '<div class="legend"><span><i></i>%s</span><span><i class="after"></i>%s</span></div>'
                             % (inline(names[0], where), inline(names[1], where))))
            elif key == "max":
                scale = "row" if val == "row" else float(val.replace(",", ""))
            elif key == "widths":
                if val not in ("whole", "tenths"):
                    fail(where, f"widths: is whole or tenths, not {val!r}")
                whole = val == "whole"
        elif "|" in line:
            cells = [s.strip() for s in split_cells(line)]
            if len(cells) not in (3, 4):
                fail(where, f"a chart row is 'label | small | before | after', got {line!r}")
            if not rows:
                parts.append((3, None))
            rows.append(cells)
        else:
            fail(where, f"unknown chart line {line!r}")
    for slot, what in ((0, "title:"), (2, "series:")):
        if sum(p[0] == slot for p in parts) > 1:
            fail(where, f"a chart has one {what}")
    if not seen["title"]:
        fail(where, "chart without title:")
    if not rows:
        fail(where, "chart without data rows")
    if strict and not (seen["hardware"] and seen["cli"]):
        fail(where, "a chart needs a hardware: line and at least one cli <Engine>: line")

    bars = []
    for cells in rows:
        for cell in cells[2:]:
            if cell != "-":
                v = NUMBER.match(cell)
                if not v:
                    fail(where, f"bar value must start with a number: {cell!r}")
                bars.append(float(v.group(1).replace(",", "").replace("−", "-")))
    top = scale if scale is not None else max(bars)
    if min(bars) < 0 or (top != "row" and top <= 0):
        fail(where, "chart values must be >= 0 with a positive maximum")

    out = []
    for cells in rows:
        label, small, vals = cells[0], cells[1], cells[2:]
        row_top = top
        if top == "row":
            row_top = max(float(NUMBER.match(c).group(1).replace(",", "").replace("−", "-")) for c in vals if c != "-")
            if row_top <= 0:
                fail(where, f"row {label!r} has no positive value")
        lab = inline(label, where) + (f"<small>{inline(small, where)}</small>" if small else "")
        track = []
        for k, cell in enumerate(vals):
            if cell == "-":
                continue
            o = re.search(r"\s+@([\d.]+)%?$", cell)
            text = cell[:o.start()] if o else cell
            v = float(NUMBER.match(text).group(1).replace(",", "").replace("−", "-"))
            w = float(o.group(1)) if o else v / row_top * 100
            if w > 100.05:
                fail(where, f"bar {text!r} is over the chart maximum {top}")
            cls = "b" if k == 0 and len(vals) == 2 else "b after"
            wtxt = o.group(1) if o else fmt_width(w, whole)
            track.append(f'      <div class="{cls}"><i style="width:{wtxt}%"></i><span>{inline(text, where)}</span></div>')
        out.append('  <div class="bar-row">\n'
                   f'    <div class="lab">{lab}</div>\n'
                   '    <div class="track">\n' + "\n".join(track) + "\n    </div>\n  </div>")
    bars_html = '<div class="bars">\n' + "\n".join(out) + "\n</div>"
    # Always the same layout, whatever the line order: title, notes, legend, bars, then Hardware and CLI
    # under the bars (a stable sort keeps lines of one kind in the order written).
    parts.sort(key=lambda p: p[0])
    body = "\n".join(bars_html if p is None else p for _, p in parts)
    return '<figure class="chart">\n' + indent(body, 2) + "\n</figure>"


# ---------------------------------------------------------------- chart kinds: lines, ranked, heatmap
#
# A ```chart block with a "kind:" line is one of these; without one it is the before/after bars above,
# unchanged. Everything a chart shows comes from its block (site/README.md documents the syntax): series
# with an optional colour slot (--c1 to --c8 in style.css, in that order by default), labels, units, axis
# ranges (or auto), ghost values ("was") and partial markers. The output is static HTML and inline SVG.

KINDS = ("lines", "ranked", "heatmap")
KIND_KEYS = re.compile(r"^(kind|title|note|hardware|unit|series|ghost|partial|x|y|y-label|columns|scale|panel|"
                       r"order|cli-fold|cli-ref)(?: ([^:|]+?))?:\s?(.*)$")
NUM = r"[-−]?[\d,]*\.?\d+"
COLOURS = 8


def num(text):
    return float(text.replace(",", "").replace("−", "-"))


def cell(text, where):
    """'value; detail; was V detail; partial' -> dict, or None for '-'."""
    text = text.strip()
    if text in ("", "-"):
        return None
    fields = [f.strip() for f in text.split(";")]
    if not re.fullmatch(NUM, fields[0]):
        fail(where, f"a chart value starts with a number: {text!r}")
    out = {"v": num(fields[0]), "text": fields[0], "detail": "", "was": None, "was_text": "", "was_detail": "",
           "partial": False}
    for f in fields[1:]:
        if f == "partial":
            out["partial"] = True
        elif f.startswith("was "):
            m = re.fullmatch(rf"({NUM})\s*(.*)", f[4:].strip())
            if not m:
                fail(where, f"'was' takes a number: {f!r}")
            out["was"], out["was_text"], out["was_detail"] = num(m.group(1)), m.group(1), m.group(2).strip()
        elif f:
            if out["detail"]:
                fail(where, f"a chart value has one detail field: {text!r}")
            out["detail"] = f
    return out


def with_unit(text, unit):
    if not unit:
        return text
    return f"{text} {unit}" if unit[0].isalnum() else text + unit


def bound(text, where):
    text = text.strip()
    if text in ("", "auto"):
        return None
    if not re.fullmatch(NUM, text):
        fail(where, f"an axis bound is a number or auto, not {text!r}")
    return num(text)


def parse_kind(lines, where, strict):
    c = {"kind": None, "title": None, "notes": [], "hardware": [], "cli": [], "fold": None, "ref": None,
         "unit": "", "series": {}, "rows": [], "ghost": None, "partial": None, "x": None, "y": (None, None),
         "ylabel": None, "columns": None, "scale": (None, None), "colscale": {}, "panels": [], "sort": True}
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        i += 1
        if not line.strip():
            continue
        cl, m = CLI.match(line), KIND_KEYS.match(line)
        if cl:
            cmd = [cl.group(3)]
            while cmd[-1].endswith("\\") and i < len(lines):
                cmd.append(lines[i].rstrip())
                i += 1
            if not cmd[0].strip():
                fail(where, "cli line without a command")
            label = f"CLI ({esc(cl.group(1).strip())}){esc(cl.group(2) or '')}:"
            c["cli"].append(f'<p class="note">{label}</p>\n<pre><code>{code_html(chr(10).join(cmd), "sh")}</code></pre>')
            continue
        if not m:
            if "|" not in line:
                fail(where, f"unknown chart line {line!r}")
            cells = split_cells(line)
            key = cells[0].strip()
            if key not in c["series"]:
                fail(where, f"chart row {key!r} names no series: line")
            row = (key, [cell(x, where) for x in cells[1:]])
            (c["panels"][-1]["rows"] if c["kind"] == "ranked" and c["panels"] else c["rows"]).append(row)
            continue
        key, arg, val = m.group(1), m.group(2), m.group(3).strip()
        if arg is not None and key != "scale":
            fail(where, f"unknown chart line {line!r}")
        if key == "kind":
            if val not in KINDS:
                fail(where, f"kind: is one of {', '.join(KINDS)}, not {val!r}")
            if c["kind"]:
                fail(where, "a chart has one kind:")
            c["kind"] = val
        elif key == "title":
            if c["title"]:
                fail(where, "a chart has one title:")
            c["title"] = inline(val, where)
        elif key == "note":
            c["notes"].append(inline(val, where))
        elif key == "hardware":
            if not val:
                fail(where, "empty hardware:")
            c["hardware"].append(inline(val, where))
        elif key == "unit":
            c["unit"] = "" if val == "none" else val
        elif key in ("ghost", "partial"):
            c[key] = inline(val, where)
        elif key == "series":
            f = [s.strip() for s in split_cells(val)]
            if len(f) < 2 or len(f) > 4 or not f[0] or not f[1]:
                fail(where, f"series: is 'key | short label | full name | colour', got {val!r}")
            if f[0] in c["series"]:
                fail(where, f"series {f[0]!r} twice")
            colour = f[3] if len(f) > 3 and f[3] else str(len(c["series"]) + 1)
            if not colour.isdigit() or not 1 <= int(colour) <= COLOURS:
                fail(where, f"series {f[0]!r}: colour is 1 to {COLOURS} (style.css --c1 to --c{COLOURS}); "
                     "more series than colours need small multiples, not new colours")
            c["series"][f[0]] = {"key": f[0], "short": f[1], "full": (f[2] if len(f) > 2 and f[2] else f[1]),
                                 "colour": int(colour)}
        elif key == "x":
            c["x"] = [s.strip() for s in split_cells(val)]
        elif key == "y":
            f = split_cells(val)
            if len(f) != 2:
                fail(where, f"y: is 'min | max' (numbers or auto), got {val!r}")
            c["y"] = (bound(f[0], where), bound(f[1], where))
        elif key == "y-label":
            c["ylabel"] = val
        elif key == "columns":
            c["columns"] = [s.strip() for s in split_cells(val)]
        elif key == "scale":
            f = split_cells(val)
            if len(f) != 2:
                fail(where, f"scale: is 'min | max' (numbers or auto), got {val!r}")
            if arg is None:
                c["scale"] = (bound(f[0], where), bound(f[1], where))
            else:
                c["colscale"][arg.strip()] = (bound(f[0], where), bound(f[1], where))
        elif key == "panel":
            f = [s.strip() for s in split_cells(val)] + ["", "", ""]
            if not f[0]:
                fail(where, "panel: needs a name")
            c["panels"].append({"name": inline(f[0], where), "unit": f[1] or None, "min": bound(f[2], where),
                                "max": bound(f[3], where), "rows": []})
        elif key == "order":
            if val not in ("value", "as written"):
                fail(where, f"order: is value or as written, not {val!r}")
            c["sort"] = val == "value"
        elif key == "cli-fold":
            mm = re.fullmatch(r"(?:#([\w-]+)\s+)?(.+)", val)
            if not mm:
                fail(where, "cli-fold: needs a summary text")
            c["fold"] = (mm.group(1), inline(mm.group(2), where))
        elif key == "cli-ref":
            mm = re.fullmatch(r"#([\w-]+)(?:\s+(.+))?", val)
            if not mm:
                fail(where, f"cli-ref: is '#anchor link text', got {val!r}")
            c["ref"] = (mm.group(1), inline(mm.group(2) or "the commands", where))
    if not c["title"]:
        fail(where, "chart without title:")
    if not c["series"]:
        fail(where, "chart without series: lines")
    if strict and not (c["hardware"] and (c["cli"] or c["ref"])):
        fail(where, "a chart needs a hardware: line and at least one cli <Engine>: line (or a cli-ref: #anchor)")
    if c["fold"] and not c["cli"]:
        fail(where, "cli-fold: without cli lines")
    if c["ref"] and c["cli"]:
        fail(where, "a chart has cli lines or a cli-ref:, not both")
    return c


def check_rows(c, rows, n, what, where):
    if not rows:
        fail(where, "chart without data rows")
    for key, cells in rows:
        if len(cells) != n:
            fail(where, f"row {key!r} has {len(cells)} values, the chart's {what} has {n}")
    if all(x is None for _, cells in rows for x in cells):
        fail(where, "chart without values")


def tip(*parts):
    return html.escape(" · ".join(p for p in parts if p), quote=True)


def cell_tip(c, s, label, x, unit):
    if x is None:
        return tip(s["full"], label, "no value")
    val = with_unit(x["text"], unit) + (f" ({x['detail']})" if x["detail"] else "")
    was = ""
    if x["was"] is not None:
        was = f"{c['ghost_word']} {with_unit(x['was_text'], unit)}" + (f" ({x['was_detail']})" if x["was_detail"] else "")
    return tip(s["full"], label, val, was, "partial" if x["partial"] else "")


def nice_ticks(lo, hi, want=5):
    span = hi - lo
    raw = span / max(want, 1)
    mag = 10 ** math.floor(math.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10)), key=lambda s: abs(span / s - want))
    first = math.ceil(lo / step - 1e-9) * step
    out, t = [], first
    while t <= hi + 1e-9:
        out.append(round(t, 10))
        t += step
    return out


def auto_range(vals, lo, hi):
    """An axis from the data where y: or scale: says auto: whole tick steps around the values."""
    vmin, vmax = min(vals), max(vals)
    a = vmin if lo is None else lo
    b = vmax if hi is None else hi
    if b <= a:
        b = a + (abs(a) or 1)
    ticks = nice_ticks(a, b)
    step = ticks[1] - ticks[0] if len(ticks) > 1 else (b - a)
    if lo is None:
        lo = math.floor(vmin / step + 1e-9) * step
    if hi is None:
        hi = math.ceil(vmax / step - 1e-9) * step
    if hi <= lo:
        hi = lo + step
    return lo, hi


def fmt_tick(t):
    return f"{t:,.0f}" if abs(t - round(t)) < 1e-9 else f"{t:,.10g}"


def text_w(s, fs, bold=False):
    """Rough width of system-UI text: wide enough not to collide, the layout keeps a margin."""
    w = 0
    for ch in s:
        w += 0.3 if ch in "il.,:;|!'() " else 0.62 if ch.isupper() or ch in "mwMW%" else 0.56
    return w * fs * (1.06 if bold else 1)


def spread(ideal, gap, lo, hi):
    """Label positions near their ideal y, at least gap apart, inside [lo, hi] (order kept)."""
    order = sorted(range(len(ideal)), key=lambda k: ideal[k])
    blocks = []  # [first index into order, count]; a block's labels sit gap apart around their mean ideal

    def centre(b):
        return sum(ideal[order[j]] for j in range(b[0], b[0] + b[1])) / b[1]

    for n in range(len(order)):
        blocks.append([n, 1])
        while len(blocks) > 1:
            a, b = blocks[-2], blocks[-1]
            if (centre(b) - (b[1] - 1) * gap / 2) - (centre(a) + (a[1] - 1) * gap / 2) >= gap:
                break
            blocks[-2:] = [[a[0], a[1] + b[1]]]
    seq = []
    for b in blocks:
        start = centre(b) - (b[1] - 1) * gap / 2
        seq += [start + j * gap for j in range(b[1])]
    for j in range(len(seq)):  # inside the bounds, pushing neighbours along
        seq[j] = max(seq[j], lo if j == 0 else seq[j - 1] + gap)
    for j in range(len(seq) - 1, -1, -1):
        seq[j] = min(seq[j], hi if j == len(seq) - 1 else seq[j + 1] - gap)
    pos = [0.0] * len(ideal)
    for j, k in enumerate(order):
        pos[k] = seq[j]
    return pos


def f1(v):
    return f"{v:.1f}".rstrip("0").rstrip(".")


def svg_lines(c, layout):
    """One SVG for the lines chart; layout 'wide' or 'narrow' (a phone), each with its own text size."""
    wide = layout == "wide"
    W, H, fs = (720, 380, 12.5) if wide else (340, 400, 12)
    xs_lab, rows, unit, ser = c["x"], c["rows"], c["unit"], c["series"]
    vals = [x["v"] for _, cs in rows for x in cs if x] + [x["was"] for _, cs in rows for x in cs if x and x["was"] is not None]
    lo, hi = auto_range(vals, *c["y"])
    if min(vals) < lo - 1e-9 or max(vals) > hi + 1e-9:
        fail(c["where"], f"a value is outside y: {fmt_tick(lo)} to {fmt_tick(hi)}")
    ticks = [t for t in nice_ticks(lo, hi, 6 if wide else 5) if lo - 1e-9 <= t <= hi + 1e-9]
    # End labels: "value name" after each series' last point.
    labels = []
    for key, cs in rows:
        last = max((k for k, x in enumerate(cs) if x), default=None)
        if last is None:
            continue
        x = cs[last]
        labels.append((key, last, with_unit(x["text"], unit), ser[key]["short"]))
    # Wide: "value name" on one line. Narrow: the value over the name, so the plot keeps its width.
    if wide:
        lab_w = max(text_w(v + " ", fs, True) + text_w(n, fs) for _, _, v, n in labels)
    else:
        lab_w = max(max(text_w(v, fs, True), text_w(n, fs * 0.92)) for _, _, v, n in labels)
    tick_w = max(text_w(with_unit(fmt_tick(t), unit), fs * 0.92) for t in ticks)
    L, R = tick_w + 12, lab_w + 22
    T = fs * 2.4 if c["ylabel"] else fs
    B = fs * 2.6
    pw, ph = W - L - R, H - T - B
    pad = 22 if wide else 12
    n = len(xs_lab)
    xpos = [L + pw / 2] if n == 1 else [L + pad + k * (pw - 2 * pad) / (n - 1) for k in range(n)]

    def ypos(v):
        return T + (hi - v) / (hi - lo) * ph

    o = [f'<svg class="lines-svg {layout}" viewBox="0 0 {W} {H:g}" role="img" aria-label="{tip(re.sub("<[^>]+>", "", c["title"]))}">',
         f'<g class="ax" font-size="{fs * 0.92:g}">']
    if c["ylabel"]:
        o.append(f'<text x="2" y="{fs * 1.1:.1f}" class="axl">{esc(c["ylabel"])}</text>')
    for t in ticks:
        y = ypos(t)
        o.append(f'<line class="grid" x1="{L:.1f}" x2="{W - R + 8:.1f}" y1="{y:.1f}" y2="{y:.1f}"/>')
        o.append(f'<text x="{L - 8:.1f}" y="{y + fs * 0.32:.1f}" text-anchor="end">{esc(with_unit(fmt_tick(t), unit))}</text>')
    for k, lab in enumerate(xs_lab):
        o.append(f'<text class="xl" x="{xpos[k]:.1f}" y="{H - B + fs * 1.6:.1f}" text-anchor="middle">{esc(lab)}</text>')
    o.append("</g>")
    word = c["ghost_word"]
    # Ghosts with the same value at the same x sit side by side instead of on top of each other.
    shift, same = {}, {}
    for key, cs in rows:
        for k, x in enumerate(cs):
            if x and x["was"] is not None and abs(x["was"] - x["v"]) > 1e-9:
                same.setdefault((k, round(x["was"], 6)), []).append(key)
    for (k, _), keys in same.items():
        for j, key in enumerate(keys):
            shift[(key, k)] = (j - (len(keys) - 1) / 2) * 9
    # Ghosts first (under everything), then each series' line and points.
    for key, cs in rows:
        s = ser[key]
        g = [f'<g class="s" style="--s:var(--c{s["colour"]})">']
        for k, x in enumerate(cs):
            if x and x["was"] is not None and abs(x["was"] - x["v"]) > 1e-9:
                g.append(f'<circle class="ghost" cx="{xpos[k] + shift[(key, k)]:.1f}" cy="{ypos(x["was"]):.1f}" r="4"><title>'
                         + tip(s["full"], xs_lab[k], f'{word} {with_unit(x["was_text"], unit)}'
                               + (f' ({x["was_detail"]})' if x["was_detail"] else "")) + "</title></circle>")
        for k in range(1, n):
            a, b = cs[k - 1], cs[k]
            if a and b:
                dash = a["partial"] or b["partial"]
                x1, y1, x2, y2 = xpos[k - 1], ypos(a["v"]), xpos[k], ypos(b["v"])
                g.append(f'<line class="ln{" dash" if dash else ""}" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}"/>')
                if b["partial"]:
                    ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
                    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
                    g.append(f'<text class="pl" font-size="{fs * 0.85:g}" text-anchor="middle" '
                             f'transform="translate({mx:.1f} {my:.1f}) rotate({ang:.1f})" y="-6">partial</text>')
        for k, x in enumerate(cs):
            if x:
                g.append(f'<g class="pt"><title>{cell_tip(c, s, xs_lab[k], x, unit)}</title>'
                         f'<circle class="hit" cx="{xpos[k]:.1f}" cy="{ypos(x["v"]):.1f}" r="11"/>'
                         f'<circle class="dot{" open" if x["partial"] else ""}" cx="{xpos[k]:.1f}" cy="{ypos(x["v"]):.1f}" r="4.5"/></g>')
                if x["partial"] and (k == 0 or not cs[k - 1]):
                    g.append(f'<text class="pl" font-size="{fs * 0.85:g}" text-anchor="middle" x="{xpos[k]:.1f}" '
                             f'y="{ypos(x["v"]) - 9:.1f}">partial</text>')
        g.append("</g>")
        o.extend(g)
    # End labels, nudged apart so that none collide.
    lx = xpos[-1] + 14
    ideal = [ypos(rows_get(rows, key)[last]["v"]) for key, last, _, _ in labels]
    gap = fs * 1.32 if wide else fs * 2.3
    pos = spread(ideal, gap, T - fs * 0.3 + (0 if wide else fs * 0.5), H - B + fs * 0.2)
    for (key, last, vtxt, name), y0, y in zip(labels, ideal, pos):
        s = ser[key]
        px = xpos[last]
        o.append(f'<g class="end" style="--s:var(--c{s["colour"]})"><title>{cell_tip(c, s, xs_lab[last], rows_get(rows, key)[last], unit)}</title>')
        if abs(y - y0) > 1.5 or last != n - 1:
            o.append(f'<polyline class="lead" points="{px + 6:.1f},{y0:.1f} {lx - 8:.1f},{y:.1f} {lx - 3:.1f},{y:.1f}"/>')
        if wide:
            o.append(f'<text x="{lx:.1f}" y="{y + fs * 0.35:.1f}" font-size="{fs:g}"><tspan class="v">{esc(vtxt)}</tspan> {esc(name)}</text></g>')
        else:
            o.append(f'<text x="{lx:.1f}" y="{y - fs * 0.2:.1f}" font-size="{fs:g}"><tspan class="v">{esc(vtxt)}</tspan>'
                     f'<tspan x="{lx:.1f}" dy="{fs * 1.05:.1f}" font-size="{fs * 0.92:g}">{esc(name)}</tspan></text></g>')
    o.append("</svg>")
    return "\n".join(o)


def rows_get(rows, key):
    for k, cs in rows:
        if k == key:
            return cs


def key_line(c, marks):
    """The chart's mark key (not a series legend: series are labelled where they are drawn)."""
    items = []
    if "dot" in marks:
        items.append('<span><svg viewBox="0 0 12 12" aria-hidden="true"><circle cx="6" cy="6" r="4.5" class="k-dot"/></svg>final</span>')
    if c["ghost"]:
        shape = ('<svg viewBox="0 0 12 12" aria-hidden="true"><circle cx="6" cy="6" r="4" class="k-ghost"/></svg>'
                 if "dot" in marks else '<i class="k-gbar"></i>')
        items.append(f"<span>{shape}{c['ghost']}</span>")
    if c["partial"]:
        shape = ('<svg viewBox="0 0 22 12" aria-hidden="true"><line x1="1" y1="6" x2="21" y2="6" class="k-dash"/></svg>'
                 if "dot" in marks else '<i class="k-pbar"></i>' if "bar" in marks else '<i class="k-pcell"></i>')
        items.append(f"<span>{shape}partial: {c['partial']}</span>")
    return '<div class="mark-key">' + "".join(items) + "</div>" if items else ""


def ranked_html(c, where):
    out = []
    for p in c["panels"]:
        unit = c["unit"] if p["unit"] is None else ("" if p["unit"] == "none" else p["unit"])
        rows = [(k, cs[0]) for k, cs in p["rows"]]
        for k, cs in p["rows"]:
            if len(cs) != 1:
                fail(where, f"a ranked row is 'key | value', got {len(cs)} values for {k!r}")
        rows = [(k, x) for k, x in rows if x]
        if not rows:
            fail(where, "a panel without values")
        vals = [x["v"] for _, x in rows] + [x["was"] for _, x in rows if x["was"] is not None]
        lo = 0.0 if p["min"] is None else p["min"]
        hi = p["max"] if p["max"] is not None else max(vals)
        if hi <= lo or min(vals) < lo - 1e-9 or max(vals) > hi + 1e-9:
            fail(where, f"panel values must lie inside {fmt_tick(lo)} to {fmt_tick(hi)}")
        if c["sort"]:
            rows.sort(key=lambda r: -r[1]["v"])  # stable: ties keep the written order

        def w(v):
            return f1((v - lo) / (hi - lo) * 100)

        lis = []
        for key, x in rows:
            s = c["series"][key]
            ghost = ""
            if x["was"] is not None and abs(x["was"] - x["v"]) > 1e-9:
                ghost = f'<b class="g" style="width:{w(x["was"])}%"></b>'
            small = x["detail"] + (" · partial" if x["partial"] else "")
            lis.append(f'<li style="--s:var(--c{s["colour"]})" title="{cell_tip(c, s, re.sub("<[^>]+>", "", p["name"]), x, unit)}">'
                       f'<span class="lab">{esc(s["short"])}</span>'
                       f'<span class="trk">{ghost}<b class="v{" partial" if x["partial"] else ""}" style="width:{w(x["v"])}%"></b></span>'
                       f'<span class="val">{esc(with_unit(x["text"], unit))}'
                       + (f"<small>{esc(small)}</small>" if small else "") + "</span></li>")
        scale = f"{fmt_tick(lo)} to {with_unit(fmt_tick(hi), unit)}"
        out.append(f'<section class="rk-panel">\n<h4>{p["name"]} <small>{esc(scale)}</small></h4>\n<ol class="rk">\n'
                   + "\n".join(lis) + "\n</ol>\n</section>")
    return '<div class="ranked">\n' + "\n".join(out) + "\n</div>"


def heat_class(t):
    mix = 6 + 86 * t
    return f"h{min(9, int(mix // 10))}", f1(mix)


def heatmap_html(c, where):
    cols_all = c["columns"]
    if not cols_all:
        fail(where, "a heatmap needs columns:")
    cols = [k for k in cols_all if k]
    gap_before = set()
    j = 0
    for k in cols_all:
        if not k:
            gap_before.add(j)
        else:
            j += 1
    check_rows(c, c["rows"], len(cols), "columns:", where)
    for name in c["colscale"]:
        if name not in cols:
            fail(where, f"scale {name}: names no column")
    shared = [x["v"] for _, cs in c["rows"] for k, x in enumerate(cs) if x and cols[k] not in c["colscale"]]
    lo, hi = c["scale"]
    if shared:
        lo = min(shared) if lo is None else lo
        hi = max(shared) if hi is None else hi
    ranges = {}
    for k, name in enumerate(cols):
        if name in c["colscale"]:
            a, b = c["colscale"][name]
            colv = [cs[k]["v"] for _, cs in c["rows"] if cs[k]]
            ranges[k] = (min(colv) if a is None else a, max(colv) if b is None else b)
        else:
            ranges[k] = (lo, hi)
    unit = c["unit"]

    def td(key, k, x, mark_gap):
        s = c["series"][key]
        g = " gap" if mark_gap and k in gap_before else ""
        if not x:
            return f'<td class="none{g}" title="{cell_tip(c, s, cols[k], x, unit)}">-</td>'
        a, b = ranges[k]
        if x["v"] < a - 1e-9 or x["v"] > b + 1e-9:
            fail(where, f"heatmap value {x['text']} in column {cols[k]!r} is outside its scale {fmt_tick(a)} to {fmt_tick(b)}")
        t = 1.0 if b == a else (x["v"] - a) / (b - a)
        cls, mix = heat_class(t)
        if x["partial"]:
            cls += " partial"
        cls += g
        return f'<td class="{cls}" style="--t:{mix}%" title="{cell_tip(c, s, cols[k], x, unit)}">{esc(x["text"])}</td>'

    def gap(k):
        return ' class="gap"' if k in gap_before else ""

    # Column labels are inline Markdown (so "Instruc&shy;tions" can hyphenate); tooltips get plain text.
    heads = [inline(n, where) for n in cols]
    cols = [html.unescape(re.sub(r"<[^>]+>", "", h)).replace("\xad", "") for h in heads]

    wide = ['<table class="heat wide">', "<thead><tr><th></th>" + "".join(
        f'<th scope="col"{gap(k)}>{h}</th>' for k, h in enumerate(heads)) + "</tr></thead>", "<tbody>"]
    for key, cs in c["rows"]:
        s = c["series"][key]
        tds = "".join(td(key, k, x, True) for k, x in enumerate(cs))
        wide.append(f'<tr><th scope="row" title="{tip(s["full"])}"><i style="--s:var(--c{s["colour"]})"></i>{esc(s["short"])}</th>{tds}</tr>')
    wide.append("</tbody></table>")
    narrow = ['<table class="heat narrow">', "<thead><tr><th></th>" + "".join(
        f'<th scope="col" title="{tip(c["series"][key]["full"])}"><span><i style="--s:var(--c{c["series"][key]["colour"]})"></i>'
        f'{esc(c["series"][key]["short"])}</span></th>' for key, _ in c["rows"]) + "</tr></thead>", "<tbody>"]
    for k, name in enumerate(cols):
        narrow.append(f'<tr{gap(k)}><th scope="row">{heads[k]}</th>' + "".join(td(key, k, cs[k], False) for key, cs in c["rows"]) + "</tr>")
    narrow.append("</tbody></table>")
    return "\n".join(wide) + "\n" + "\n".join(narrow)


def chart_kind(lines, where, strict):
    c = parse_kind(lines, where, strict)
    c["where"] = where
    # A ghost value's word in tooltips: the ghost: line's first words ("as-run, before ..." -> "as-run").
    c["ghost_word"] = re.split(r"[,(;]", re.sub(r"<[^>]+>", "", c["ghost"]))[0].strip() if c["ghost"] else "was"
    kind = c["kind"]
    if kind == "lines":
        if not c["x"]:
            fail(where, "a lines chart needs x: labels")
        check_rows(c, c["rows"], len(c["x"]), "x:", where)
        body = (f'<div class="plot">\n{svg_lines(c, "wide")}\n{svg_lines(c, "narrow")}\n</div>')
        marks = {"dot"}
    elif kind == "ranked":
        if not c["panels"]:
            fail(where, "a ranked chart needs at least one panel:")
        if c["rows"]:
            fail(where, "ranked rows go under a panel: line")
        body = ranked_html(c, where)
        marks = {"bar"}
    else:
        if c["panels"] or c["x"]:
            fail(where, "a heatmap has columns:, not x: or panel:")
        body = heatmap_html(c, where)
        marks = {"cell"}
    parts = [f"<h3>{c['title']}</h3>"] + [f'<p class="note">{n}</p>' for n in c["notes"]]
    key = key_line(c, marks)
    if key:
        parts.append(key)
    parts.append(body)
    parts += [f'<p class="note">Hardware: {h}</p>' for h in c["hardware"]]
    if c["cli"]:
        if c["fold"]:
            anchor, summary = c["fold"]
            ident = f' id="{anchor}"' if anchor else ""
            parts.append(f'<details class="cli"{ident}>\n<summary>{summary}</summary>\n' + "\n".join(c["cli"]) + "\n</details>")
        else:
            parts += c["cli"]
    if c["ref"]:
        parts.append(f'<p class="note">CLI: <a class="cli-ref" href="#{c["ref"][0]}">{c["ref"][1]}</a></p>')
    return f'<figure class="chart kind-{kind}">\n' + indent("\n".join(parts), 2) + "\n</figure>"


def split_cells(line):
    """Split a | row (outer pipes optional, \\| for a literal pipe)."""
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|") and not line.endswith("\\|"):
        line = line[:-1]
    cells, cur, i = [], "", 0
    while i < len(line):
        if line[i] == "\\" and i + 1 < len(line) and line[i + 1] == "|":
            cur += "\\|"
            i += 2
            continue
        if line[i] == "|":
            cells.append(cur)
            cur = ""
        else:
            cur += line[i]
        i += 1
    cells.append(cur)
    return cells


def indent(text, n):
    pad = " " * n
    out, in_pre = [], False
    for line in text.split("\n"):
        out.append(line if in_pre or not line else pad + line)
        if "<pre>" in line and "</pre>" not in line:
            in_pre = True
        elif "</pre>" in line:
            in_pre = False
    return "\n".join(out)


# ---------------------------------------------------------------- code colours

# Per language: (class, pattern) in order, the first that matches wins; the rest of the text stays plain. The colours are
# in style.css (.k-*). Done here at build time: no script on the page, and the text of a block never changes.
STR = r'"(?:\\.|[^"\\\n])*"'
CODE = {
    "json": [("key", STR + r"(?=\s*:)"), ("str", STR), ("num", r"-?\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b"),
             ("lit", r"\b(?:true|false|null)\b"), ("dim", r"[{}\[\],:]")],
    "sh": [("com", r"(?:(?<=\s)|^)#[^\n]*"), ("str", STR + r"|'[^']*'"), ("lit", r"\$\{?\w+\}?"),
           ("key", r"(?:(?<=\s)|^)--?[A-Za-z][\w-]*"), ("num", r"(?<=\s)\d+(?:\.\d+)?(?=\s|$)"),
           ("cmd", r"(?:^|(?<=\| )|(?<=&& ))[a-z][\w./-]*"), ("dim", r"\\$")],
    "python": [("com", r"#[^\n]*"), ("str", r'"""[\s\S]*?"""|[frb]?' + STR + r"|[frb]?'(?:\\.|[^'\\\n])*'"),
               ("cmd", r"\b(?:and|as|assert|async|await|break|class|continue|def|del|elif|else|except|finally|for|from|if|import|"
                       r"in|is|lambda|not|or|pass|raise|return|try|while|with|yield)\b"),
               ("lit", r"\b(?:True|False|None)\b"), ("num", r"\b\d+(?:\.\d+)?\b"), ("key", r"\b\w+(?==[^=])")],
}
CODE["bash"] = CODE["sh"]
CODE_RE = {k: re.compile("|".join(f"(?P<{c}>{p})" for c, p in v), re.M) for k, v in CODE.items()}


def code_html(text, lang):
    """A code block's text as HTML, with its parts in <span class="k-..."> where the language is known."""
    if lang not in CODE_RE:
        return esc(text)
    out, at = [], 0
    for m in CODE_RE[lang].finditer(text):
        if m.end() > m.start():
            out.append(esc(text[at:m.start()]) + f'<span class="k-{m.lastgroup}">{esc(m.group())}</span>')
            at = m.end()
    return "".join(out) + esc(text[at:])


# ---------------------------------------------------------------- block Markdown

RAW_BLOCK = re.compile(r"^<(div|p|figure|table|details|section|aside|ul|ol|pre|blockquote|hr|img|iframe|nav|!--)[\s>/]")
LIST_ITEM = re.compile(r"^([-*]|\d+\.) +(.*)$")


def markdown(text, where, strict):
    lines = text.split("\n")
    blocks, i, first_p = [], 0, True
    while i < len(lines):
        line = lines[i]
        at = f"{where}:{i + 1 + HEADER_LINES.get(where, 0)}"
        s = line.strip()
        if not s:
            i += 1
            continue
        if line.startswith("```"):
            info = line[3:].strip()
            j = i + 1
            while j < len(lines) and lines[j].rstrip() != "```":
                j += 1
            if j == len(lines):
                fail(at, "unclosed ``` block")
            body = lines[i + 1:j]
            if info == "chart":
                blocks.append(chart(body, at, strict))
            elif re.fullmatch(r"[\w+-]*", info):
                cls = f' class="language-{info}"' if info else ""
                blocks.append(f"<pre><code{cls}>{code_html(chr(10).join(body), info)}</code></pre>")
            else:
                fail(at, f"bad code block info {info!r}")
            i = j + 1
            continue
        if line.startswith("#"):
            m = re.match(r"^(#{2,4}) (.+)$", line)
            if not m:
                fail(at, "headings are ## to #### (the title is the header's title:)")
            k = len(m.group(1))
            blocks.append(f"<h{k}>{inline(m.group(2).strip(), at)}</h{k}>")
            i += 1
            continue
        if RAW_BLOCK.match(line):
            j = i
            while j < len(lines) and lines[j].strip():
                j += 1
            blocks.append("\n".join(l.rstrip() for l in lines[i:j]))
            i = j
            continue
        if s.startswith("|"):
            j = i
            while j < len(lines) and lines[j].strip().startswith("|"):
                j += 1
            blocks.append(table(lines[i:j], at))
            i = j
            continue
        if LIST_ITEM.match(line):
            ordered = line[0].isdigit()
            items = []
            while i < len(lines) and lines[i].strip():
                m = LIST_ITEM.match(lines[i])
                if m:
                    if m.group(1)[0].isdigit() != ordered:
                        fail(f"{where}:{i + 1}", "a list mixes - and 1. items")
                    items.append([m.group(2)])
                elif LIST_ITEM.match(lines[i].lstrip()):
                    fail(f"{where}:{i + 1}", "nested lists are not supported")
                else:
                    items[-1].append(lines[i].strip())
                i += 1
            tag = "ol" if ordered else "ul"
            lis = "\n".join(f"  <li>{inline(chr(10).join(it), at)}</li>" for it in items)
            blocks.append(f"<{tag}>\n{lis}\n</{tag}>")
            continue
        if s.startswith(">"):
            fail(at, "block quotes are not supported")
        if re.fullmatch(r"(-{3,}|\*{3,}|_{3,})", s):
            fail(at, "horizontal rules are not supported")
        if line.startswith("    ") or line.startswith("\t"):
            fail(at, "indented code is not supported; use ``` fences")
        if s.startswith("<") and re.match(r"^<[a-zA-Z]", s) and not INLINE_TAGS.match(s):
            fail(at, f"unknown HTML block {s[:30]!r}")
        j = i
        while j < len(lines) and lines[j].strip() and not lines[j].startswith(("```", "#")):
            j += 1
        para = inline("\n".join(l.strip() for l in lines[i:j]), at)
        blocks.append(f'<p class="lede">{para}</p>' if first_p else f"<p>{para}</p>")
        first_p = False
        i = j
    if not blocks or not blocks[0].startswith('<p class="lede">'):
        fail(where, "a post starts with a paragraph (the lede)")
    return blocks


def table(lines, where):
    head = split_cells(lines[0])
    if len(lines) < 2 or not re.fullmatch(r"\|?(\s*:?-+:?\s*\|)*\s*:?-+:?\s*\|?", lines[1].strip()):
        fail(where, "a table needs a |---| line under its header")
    aligns = []
    for cell in split_cells(lines[1]):
        cell = cell.strip()
        aligns.append("center" if cell.startswith(":") and cell.endswith(":") else
                      "right" if cell.endswith(":") else "left" if cell.startswith(":") else None)
    if len(aligns) != len(head):
        fail(where, "the |---| line has a different number of columns")

    def row(cells, tag):
        if len(cells) != len(head):
            fail(where, f"table row with {len(cells)} cells, header has {len(head)}")
        return "<tr>" + "".join(
            f"<{tag}{f' style=\"text-align:{a}\"' if a else ''}>{inline(c.strip(), where)}</{tag}>"
            for c, a in zip(cells, aligns)) + "</tr>"

    body = "\n".join("    " + row(split_cells(l), "td") for l in lines[2:])
    return f"<table>\n  <thead>{row(head, 'th')}</thead>\n  <tbody>\n{body}\n  </tbody>\n</table>"


# ---------------------------------------------------------------- posts

HEADER_LINES = {}
FIELDS = {"title", "page-title", "kind", "time", "description", "prs", "tags", "draft", "general", "old-chart-notes"}


def read_post(path, tags):
    where = path.name
    text = path.read_text()
    if not text.startswith("---\n"):
        fail(where, 'a post starts with a "---" header')
    try:
        head, body = text[4:].split("\n---\n", 1)
    except ValueError:
        fail(where, 'the header has no closing "---"')
    HEADER_LINES[where] = head.count("\n") + 2
    meta = {}
    for line in head.split("\n"):
        m = re.match(r"^([a-z-]+):\s*(.*)$", line)
        if not m:
            fail(where, f"bad header line {line!r}")
        if m.group(1) not in FIELDS:
            fail(where, f"unknown header field {m.group(1)!r}")
        meta[m.group(1)] = m.group(2).strip()
    for key in ("title", "time", "description"):
        if not meta.get(key):
            fail(where, f"header has no {key}:")
    if not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\dZ", meta["time"]):
        fail(where, f'time: is UTC "YYYY-MM-DDTHH:MMZ", not {meta["time"]!r}')
    when = datetime.datetime.strptime(meta["time"], "%Y-%m-%dT%H:%MZ").date()
    named = when if path.name.startswith("_") else datetime.date.fromisoformat(path.name[:10])
    if abs((when - named).days) > 1:  # the name may carry the local date
        fail(where, f"the file name's date is more than a day from time: {meta['time']}")
    for key in ("draft", "general", "old-chart-notes"):
        if meta.get(key, "false") not in ("true", "false"):
            fail(where, f"{key}: is true or false")
        meta[key] = meta.get(key) == "true"
    prs = meta.get("prs", "")
    if prs == "none":
        meta["prs"] = []
    else:
        nums = [p.strip().lstrip("#") for p in prs.split(",") if p.strip()]
        if not nums or not all(p.isdigit() for p in nums):
            fail(where, "prs: lists the pull request numbers the post is about (or says none)")
        meta["prs"] = nums
    meta["tags"] = [t.strip() for t in meta.get("tags", "").split(",") if t.strip()]
    if not meta["tags"]:
        fail(where, "tags: is empty")
    for t in meta["tags"]:
        if t not in tags:
            fail(where, f"unknown tag {t!r} (allowed: blog/tags.txt)")
    if not meta["general"] and not any(m.lower() in meta["title"].lower() for m in MODELS):
        fail(where, f"the title names no model ({', '.join(MODELS)}); or set general: true")
    meta["blocks"] = markdown(body, where, strict=not meta["old-chart-notes"])
    meta["body"] = "\n\n".join(meta["blocks"])
    for ref in re.findall(r'<a class="cli-ref" href="#([\w-]+)"', meta["body"]):
        if f'id="{ref}"' not in meta["body"]:
            fail(where, f"cli-ref: #{ref} points at no id in the post (cli-fold: #{ref} ... makes one)")
    for n in meta["prs"]:
        if f'href="{PR_URL}{n}"' not in meta["body"]:
            fail(where, f"prs: names #{n} but the post does not link {PR_URL}{n}")
    meta["name"] = path.stem + ".html"
    meta["shown"] = meta["time"][:10] + " " + meta["time"][11:16] + " UTC"
    return meta


def chips(post, tags, prefix):
    return " ".join(f'<a class="tag" href="{prefix}{t}.html">{html.escape(tags[t])}</a>' for t in post["tags"])


def render(post, tags):
    meta_line = (f'<p class="post-meta"><time datetime="{post["time"]}">{post["shown"]}</time> · '
                 + (f'{esc(post["kind"])} · ' if post.get("kind") else "") +
                 f'<a href="./">all posts</a><span class="post-tags"> · {chips(post, tags, "tag/")}</span></p>')
    body = "\n".join([meta_line, f"<h1>{esc(post['title'])}</h1>"] + post["blocks"][:1]) + "\n\n" + \
        "\n\n".join(post["blocks"][1:])
    page = (TOOLS / "post_page.html").read_text()
    return (page.replace("{{title}}", esc(post.get("page-title") or post["title"]))
            .replace("{{description}}", html.escape(post["description"]))
            .replace("{{body}}", indent(body, 6)))


def read_tags(path):
    """{slug: display name}, in file order; read_tags.groups = [(group name, [slugs])]."""
    tags, groups = {}, []
    for line in path.read_text().split("\n"):
        if not line.strip() or line.startswith("#"):
            continue
        g = re.match(r"^\[(.+)\]$", line.strip())
        if g:
            groups.append((g.group(1), []))
            continue
        m = re.match(r"^([a-z0-9][a-z0-9.-]*)\s+(.+)$", line)
        if not m:
            fail(path.name, f"bad line {line!r} (slug, spaces, display name)")
        tags[m.group(1)] = m.group(2).strip()
        if not groups:
            groups.append(("Tags", []))
        groups[-1][1].append(m.group(1))
    read_tags.groups = groups
    return tags


# ---------------------------------------------------------------- lists, tag pages, feed

LIST = re.compile(r'(<ul class="post-list">\n)(.*?)(\n?\s*</ul>)', re.S)
TAGBAR = re.compile(r'<!-- tag-bar -->')


def cards(posts, tags, prefix, tag_prefix):
    rows = []
    for p in posts:
        rows.append(
            "      <li>\n"
            f'        <a class="card tagged" href="{prefix}{p["name"]}">\n'
            f'          <p class="post-meta"><time datetime="{p["time"]}">{p["shown"]}</time></p>\n'
            f"          <h3>{esc(p['title'])}</h3>\n"
            f"          <p>{esc(p['description'])}</p>\n"
            "        </a>\n"
            f'        <p class="card-tags">{chips(p, tags, tag_prefix)}</p>\n'
            "      </li>"
        )
    return "\n".join(rows)


def tag_bar(posts, tags, prefix, current=None):
    counts = {t: sum(t in p["tags"] for p in posts) for t in tags}
    rows = []
    for group, slugs in read_tags.groups:
        links = []
        for t in slugs:
            if counts[t]:
                on = ' on' if t == current else ''
                cur = ' aria-current="page"' if t == current else ''
                links.append(f'<a class="tag{on}" href="{prefix}{t}.html"{cur}>{html.escape(tags[t])} <span>{counts[t]}</span></a>')
        if links:
            rows.append(f'<div class="tag-row"><span class="tag-group">{html.escape(group)}</span>\n        '
                        + "\n        ".join(links) + "\n      </div>")
    return '<nav class="tag-bar" aria-label="Tags">\n      ' + "\n      ".join(rows) + "\n    </nav>"


def fill(text, body, where):
    new, n = LIST.subn(lambda m: m.group(1) + body + "\n    </ul>", text, count=1)
    if n != 1:
        fail(where, 'no <ul class="post-list">')
    return new


def tag_page(index_text, posts, tags, slug):
    """blog/tag/<slug>.html: the blog index one level down, with only this tag's posts."""
    t = index_text
    t = re.sub(r'(href|src)="\.\./', r'\1="../../', t)
    t = t.replace('<a href="./" aria-current="page">Blog</a>', '<a href="../" aria-current="page">Blog</a>')
    t = t.replace('href="feed.xml"', 'href="../feed.xml"')
    name = html.escape(tags[slug])
    t = re.sub(r"<title>[^<]*</title>", f"<title>{name} · Blog · Legion</title>", t)
    t = re.sub(r'<meta property="og:title" content="[^"]*">',
               f'<meta property="og:title" content="{name} · Blog · Legion">', t)
    t = re.sub(r"<h1>[^<]*</h1>", f"<h1>Blog: {name}</h1>", t, count=1)
    mine = [p for p in posts if slug in p["tags"]]
    word = "post" if len(mine) == 1 else "posts"
    t = re.sub(r'<p class="lede">.*?</p>',
               f'<p class="lede">{len(mine)} {word} tagged {name}. <a href="../">All posts</a></p>', t, count=1, flags=re.S)
    t = t.replace("<!-- tag-bar -->", tag_bar(posts, tags, "", slug))
    return fill(t, cards(mine, tags, "../", ""), f"tag/{slug}.html")


def feed(posts, tags):
    updated = posts[0]["time"].replace("Z", ":00Z") if posts else "2026-01-01T00:00:00Z"
    entries = []
    for p in posts:
        url = f"{SITE_URL}blog/{p['name']}"
        cats = "".join(f'\n    <category term="{t}" label="{html.escape(tags[t])}"/>' for t in p["tags"])
        entries.append(
            "  <entry>\n"
            f"    <title>{esc(p['title'])}</title>\n"
            f'    <link href="{url}"/>\n'
            f"    <id>{url}</id>\n"
            f"    <updated>{p['time'].replace('Z', ':00Z')}</updated>\n"
            f"    <summary>{esc(p['description'])}</summary>{cats}\n"
            "  </entry>")
    return ('<?xml version="1.0" encoding="utf-8"?>\n<feed xmlns="http://www.w3.org/2005/Atom">\n'
            "  <title>Legion blog</title>\n"
            "  <subtitle>Achievements, new features and the numbers behind them.</subtitle>\n"
            f'  <link href="{SITE_URL}blog/"/>\n'
            f'  <link rel="self" href="{SITE_URL}blog/feed.xml"/>\n'
            f"  <id>{SITE_URL}blog/</id>\n"
            f"  <updated>{updated}</updated>\n"
            "  <author><name>Legion</name></author>\n" + "\n".join(entries) + "\n</feed>\n")


# ---------------------------------------------------------------- checks

def privacy(text, where, ordinary=False):
    """Stop on anything private in `text`. ordinary: allow the words in ORDINARY, for submitted results only."""
    scan = OWN_URL.sub("", text)
    for m in re.finditer(r"[a-z0-9]+", scan.lower()):
        if hashlib.sha256(m.group(0).encode()).hexdigest()[:16] in PRIVATE_WORDS:
            line = scan[:m.start()].count("\n") + 1
            fail(f"{where}:{line}", f"private host name {m.group(0)!r} on a public page")
    scan = re.sub(r'\b(id|href)="#?[\w.-]*"', "", scan)  # in-page anchors such as #spark
    for pat, what in PRIVACY:
        for m in pat.finditer(scan):
            if ordinary and m.group(0) in ORDINARY:
                continue
            if what == "IP address" and (IP_OK.match(m.group(0)) or any(int(g) > 255 for g in m.groups())):
                continue
            line = scan[:m.start()].count("\n") + 1
            fail(f"{where}:{line}", f"{what} {m.group(0)!r} on a public page")


def check_tree(site):
    """Privacy scan of every published text file of a staged site."""
    for f in sorted(site.rglob("*")):
        if f.suffix in (".html", ".xml", ".css", ".js", ".txt") and f.is_file():
            name = f.relative_to(site)
            privacy(f.read_text(errors="replace"), str(name), ordinary=name.parts[0] == "benchmarks")


# ---------------------------------------------------------------- self-test

def self_test(site):
    """The chart kinds work: the template's examples render, the label spreading keeps its gaps, and the
    checks stop bad blocks. Run by publish.sh --check."""
    for lang, code, want in [
            ("json", '{"a": "b: \\"c\\"", "n": [1, -2.5, true]}', ['k-key">"a"', 'k-str">"b: ', 'k-num">-2.5', 'k-lit">true']),
            ("sh", 'legion serve --model "a b.gguf" \\\n  --port 80  # note <x>', ['k-cmd">legion', 'k-key">--model', 'k-com"># note &lt;x&gt;']),
            ("python", 'x = f(a=True)  # hi', ['k-key">a', 'k-lit">True', 'k-com"># hi'])]:
        got = code_html(code, lang)
        if any(w not in got for w in want) or re.sub(r"</?span[^>]*>", "", got) != esc(code):
            fail("self-test", f"{lang} code colours: {got}")
    tags = read_tags(site / "blog" / "tags.txt")
    body = read_post(site / "blog" / "_template.md", tags)["body"]
    for kind in KINDS:
        if f'class="chart kind-{kind}"' not in body:
            fail("self-test", f"blog/_template.md has no kind: {kind} example")
    for want in ('class="lines-svg wide"', 'class="lines-svg narrow"', 'class="ghost"', 'class="ln dash"',
                 'class="rk-panel"', 'class="g"', 'class="heat wide"', 'class="heat narrow"', ' partial"',
                 '<details class="cli" id="cli">', 'class="cli-ref" href="#cli"'):
        if want not in body:
            fail("self-test", f"the template's charts render without {want}")
    for ideal in ([10, 10, 10], [5, 6, 50, 51, 52], [0, 100], [99, 100, 100, 100]):
        pos = spread(ideal, 8, 0, 100)
        got = sorted(pos)
        if any(b - a < 8 - 1e-6 for a, b in zip(got, got[1:])) or min(pos) < -1e-6 or max(pos) > 100 + 1e-6:
            fail("self-test", f"spread({ideal}) -> {pos}: labels overlap or leave the plot")
    base = ["kind: lines", "title: t", "x: a | b", "series: s | S", "hardware: h", "cli Legion: legion serve"]
    bad = {
        "a value outside y:": base + ["y: 0 | 10", "s | 5 | 20"],
        "a row for no series": base + ["q | 5 | 6"],
        "too few values": base + ["s | 5"],
        "an unknown kind": ["kind: pie"] + base[1:] + ["s | 5 | 6"],
        "a colour past the palette": base[:3] + ["series: s | S | | 9"] + base[4:] + ["s | 5 | 6"],
        "no cli in a strict chart": base[:5] + ["s | 5 | 6"],
    }
    for what, lines in bad.items():
        try:
            chart(lines, "self-test", True)
        except BuildError:
            continue
        fail("self-test", f"a chart with {what} was accepted")
    if chart(base + ["s | 5 | 6"], "self-test", True) != chart(base + ["s | 5 | 6"], "self-test", True):
        fail("self-test", "a chart renders differently twice")


# ---------------------------------------------------------------- main

def build(site):
    blog = site / "blog"
    tags = read_tags(blog / "tags.txt")
    sources = sorted(blog.glob("[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]-*.md"))
    posts, errors = [], []
    for src in sources:
        try:
            p = read_post(src, tags)
            if (blog / p["name"]).exists():
                fail(src.name, f"{p['name']} exists too; a post is its .md only")
            posts.append(p)
        except BuildError as e:
            errors.append(str(e))
    if (blog / "_template.md").exists():  # the sample post must stay valid
        try:
            read_post(blog / "_template.md", tags)
        except BuildError as e:
            errors.append(str(e))
    if errors:
        raise BuildError("\n".join(errors))
    live = [p for p in posts if not p["draft"]]
    live.sort(key=lambda p: (p["time"], p["name"]), reverse=True)
    for p in live:
        out = render(p, tags)
        privacy(out, p["name"])
        (blog / p["name"]).write_text(out)

    index = blog / "index.html"
    text = index.read_text()
    if "<!-- tag-bar -->" not in text:
        fail("blog/index.html", "no <!-- tag-bar --> marker")
    (blog / "tag").mkdir(exist_ok=True)
    for slug in tags:
        if any(slug in p["tags"] for p in live):
            (blog / "tag" / f"{slug}.html").write_text(tag_page(text, live, tags, slug))
    text = text.replace("<!-- tag-bar -->", tag_bar(live, tags, "tag/"))
    index.write_text(fill(text, cards(live, tags, "", "tag/"), "blog/index.html"))
    home = site / "index.html"
    home.write_text(fill(home.read_text(), cards(live, tags, "blog/", "blog/tag/"), "index.html"))
    (blog / "feed.xml").write_text(feed(live, tags))

    for f in list(blog.glob("*.md")) + [blog / "tags.txt"] + list(blog.glob("_template.*")):
        f.unlink(missing_ok=True)
    drafts = len(posts) - len(live)
    used = sorted({t for p in live for t in p["tags"]})
    print(f"blog.py: {len(live)} posts" + (f", {drafts} drafts left out" if drafts else "") +
          f", {len(used)} tag pages, feed.xml")


def main():
    args = sys.argv[1:]
    try:
        if len(args) == 2 and args[0] == "--render":
            path = pathlib.Path(args[1])
            tags = read_tags(path.parent / "tags.txt")
            out = render(read_post(path, tags), tags)
            privacy(out, path.name)
            print(out)
        elif len(args) == 2 and args[0] == "--self-test":
            self_test(pathlib.Path(args[1]))
            print("blog.py: chart self-test passed")
        elif len(args) == 2 and args[0] == "--check-tree":
            check_tree(pathlib.Path(args[1]))
            print("blog.py: privacy check of the whole site passed")
        elif len(args) == 1 and not args[0].startswith("-"):
            build(pathlib.Path(args[0]))
        else:
            sys.exit(__doc__)
    except BuildError as e:
        sys.exit(f"blog.py: build failed\n{e}")


if __name__ == "__main__":
    main()
