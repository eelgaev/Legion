#!/usr/bin/env python3
"""Build the blog post lists from the posts themselves, in place.

    python3 post_list.py <site dir>

Reads every <site>/blog/YYYY-MM-DD-*.html post (not index.html or _template.html) and takes its <h1>, the
first <time datetime> and the <meta name="description">. Replaces the contents of <ul class="post-list"> in
<site>/blog/index.html and <site>/index.html with one card per post, newest first (by datetime, then file
name). A post missing any of the three is an error, so a broken post fails the publish instead of vanishing
from the lists. Run by publish.sh on the staged copy; run it on site/ too to keep the source pages in step.
Python standard library only.
"""

import html
import pathlib
import re
import sys

LIST = re.compile(r'(<ul class="post-list">\n)(.*?)(\n?\s*</ul>)', re.S)


def field(pattern, text, name, path):
    m = re.search(pattern, text, re.S)
    if not m:
        sys.exit(f"post_list.py: {path.name} has no {name}")
    return m


def posts(blog):
    out = []
    for path in sorted(blog.glob("[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]-*.html")):
        text = path.read_text()
        title = field(r"<h1>(.*?)</h1>", text, "<h1>", path).group(1).strip()
        when = field(r'<time datetime="([^"]+)">(.*?)</time>', text, "<time datetime>", path)
        desc = field(r'<meta name="description" content="([^"]*)"', text, "meta description", path).group(1)
        out.append((when.group(1), path.name, title, when.group(2), desc))
    out.sort(key=lambda p: (p[0], p[1]), reverse=True)
    return out


def cards(items, prefix):
    rows = []
    for dt, name, title, shown, desc in items:
        rows.append(
            "      <li>\n"
            f'        <a class="card" href="{prefix}{name}">\n'
            f'          <p class="post-meta"><time datetime="{dt}">{shown}</time></p>\n'
            f"          <h3>{title}</h3>\n"
            f"          <p>{html.escape(html.unescape(desc), quote=False)}</p>\n"
            "        </a>\n"
            "      </li>"
        )
    return "\n".join(rows)


def fill(page, body):
    text = page.read_text()
    new, n = LIST.subn(lambda m: m.group(1) + body + "\n    </ul>", text, count=1)
    if n != 1:
        sys.exit(f'post_list.py: no <ul class="post-list"> in {page}')
    page.write_text(new)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    site = pathlib.Path(sys.argv[1])
    items = posts(site / "blog")
    fill(site / "blog" / "index.html", cards(items, ""))
    fill(site / "index.html", cards(items, "blog/"))
    print(f"post_list.py: {len(items)} posts")


if __name__ == "__main__":
    main()
