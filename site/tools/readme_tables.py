#!/usr/bin/env python3
"""Fill the Models page's benchmark tables from README.md, so the README stays the one source.

    python3 readme_tables.py README.md site/models.html > out/models.html

The page marks each place with `<!-- readme-tables: <README ### heading> -->` on a line of its own. Each marker
becomes that model's README section: per `####` machine, Legion's rows in a visible table, and under it a
<details> with the machine's full table (every engine, Legion's rows highlighted, the best value of each numeric
column marked). A table after a line of text in the same machine section (like Qwen4-35B-A3B's long-context table)
gets that line as its caption. README footnote marks stay as superscripts that link to the README.

Exits non-zero if a marker names no README section. Prints to stderr the README model sections that no marker
uses and any table it could not read. Python standard library only.
"""

import html
import re
import sys

README_URL = "https://github.com/eelgaev/Legion#performance"
SUPS = "⁰¹²³⁴⁵⁶⁷⁸⁹"
SUP_RE = re.compile(f"[{SUPS}]+")
MARKER = re.compile(r"^\s*<!-- readme-tables: (.+?) -->\s*$")
TEXT_COLS = {"engine", "weights", "drafting", "ram"}


def warn(msg):
    print(f"readme_tables: {msg}", file=sys.stderr)


def parse(readme):
    """{model heading: [(machine, [(caption, header, rows)])]} from the Performance section."""
    lines = readme.split("\n")
    try:
        start = next(i for i, l in enumerate(lines) if l.strip() == "## Performance")
    except StopIteration:
        sys.exit("readme_tables: README has no '## Performance' section")
    models, model, machine, caption, i = {}, None, None, None, start + 1
    while i < len(lines):
        line = lines[i].rstrip()
        if line.startswith("## "):
            break
        if line.startswith("### "):
            model, machine = line[4:].strip(), None
            models[model] = []
        elif line.startswith("#### ") and model:
            machine = (line[5:].strip(), [])
            models[model].append(machine)
            caption = None
        elif line.startswith("|") and machine:
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                block.append(lines[i])
                i += 1
            cells = [[c.strip() for c in row.strip().strip("|").split("|")] for row in block]
            if len(cells) < 3 or not re.fullmatch(r"[\s:|-]+", block[1]) or "Engine" not in cells[0]:
                warn(f"{model} / {machine[0]}: a table without an Engine column or header, skipped")
            elif any(len(r) != len(cells[0]) for r in cells[2:]):
                warn(f"{model} / {machine[0]}: a table with ragged rows, skipped")
            else:
                machine[1].append((caption, cells[0], cells[2:]))
            caption = None
            continue
        elif line.strip() and machine:
            caption = line.strip()
        i += 1
    return models


def inline(text):
    """Markdown cell text to HTML: links, code, bold dropped (the page marks its own best), footnote marks."""
    text = html.escape(text.replace("**", ""), quote=False)
    text = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", lambda m: f'<a href="{html.escape(m[2])}">{m[1]}</a>', text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    return SUP_RE.sub(lambda m: f'<sup><a href="{README_URL}" title="README note">'
                      f'{"".join(str(SUPS.index(c)) for c in m[0])}</a></sup>', text)


def value(cell):
    """The number a cell sorts by: a range like 44-64 counts as its middle; None if not a number."""
    s = SUP_RE.sub("", cell).replace("**", "").replace(",", "").strip()
    m = re.fullmatch(r"(\d+(?:\.\d+)?)(?:-(\d+(?:\.\d+)?))?", s)
    if not m:
        return None
    return (float(m[1]) + float(m[2])) / 2 if m[2] else float(m[1])


def is_legion(row, eng):
    return SUP_RE.sub("", row[eng]).replace("**", "").strip().startswith("Legion")


def table(header, rows, eng, full):
    num = [j for j, h in enumerate(header) if h.lower() not in TEXT_COLS]
    best = {}
    if full:
        for j in num:
            vals = [value(r[j]) for r in rows]
            if sum(v is not None for v in vals) >= 2:
                best[j] = max(v for v in vals if v is not None)
    cols = [j for j in range(len(header)) if full or j != eng]
    out = ['<div class="table-wrap"><table>', "<thead><tr>"]
    out += [("<th class=\"n\">" if j in num else "<th>") + inline(header[j]) + "</th>" for j in cols]
    out.append("</tr></thead><tbody>")
    for r in rows:
        out.append('<tr class="legion">' if full and is_legion(r, eng) else "<tr>")
        for j in cols:
            cls = ["n"] if j in num else []
            if j in best and value(r[j]) == best[j]:
                cls.append("best")
            attr = ' class="' + " ".join(cls) + '"' if cls else ""
            out.append("<td" + attr + ">" + inline(r[j]) + "</td>")
        out.append("</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


def engines(tables):
    names = []
    for _, header, rows in tables:
        eng = header.index("Engine")
        for r in rows:
            n = SUP_RE.sub("", r[eng]).replace("**", "").strip()
            if not is_legion(r, eng) and n not in names:
                names.append(n)
    return names


def section(machines):
    out = []
    for name, tables in machines:
        out.append(f'<h4 class="machine">{html.escape(name)}</h4>')
        for caption, header, rows in tables:
            eng = header.index("Engine")
            mine = [r for r in rows if is_legion(r, eng)]
            if caption:
                out.append(f'<p class="muted small">{inline(caption)}</p>')
            if mine:
                out.append(table(header, mine, eng, full=False))
        others = engines(tables)
        if others:
            out.append(f'<details class="compare"><summary>Compare: {html.escape(", ".join(others))}</summary>')
            for caption, header, rows in tables:
                if caption:
                    out.append(f'<p class="muted small">{inline(caption)}</p>')
                out.append(table(header, rows, header.index("Engine"), full=True))
            out.append(f'<p class="muted small">Bold: the best value in its column. Notes and dates: the '
                       f'<a href="{README_URL}">README</a>.</p></details>')
    return "\n".join(out)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__.split("\n\n")[1])
    models = parse(open(sys.argv[1], encoding="utf-8").read())
    used, out = set(), []
    for line in open(sys.argv[2], encoding="utf-8").read().split("\n"):
        m = MARKER.match(line)
        if not m:
            out.append(line)
            continue
        name = m[1].strip()
        if name not in models:
            sys.exit(f"readme_tables: no README section '### {name}' (have: {', '.join(models)})")
        used.add(name)
        out.append(section(models[name]))
    for name in models:
        if name not in used:
            warn(f"README section '### {name}' is not on the page")
        elif not models[name]:
            warn(f"README section '### {name}' has no #### machine tables")
    sys.stdout.write("\n".join(out))


if __name__ == "__main__":
    main()
