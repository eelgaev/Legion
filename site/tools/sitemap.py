#!/usr/bin/env python3
"""sitemap.py DIR: for search engines, on the built site in DIR.

Gives every page its official address (<link rel="canonical">) and writes sitemap.xml with all of them. A post's
date is its <time datetime>. Pages that say noindex are left out. publish.sh runs it last.
"""
import re
import sys
from html import escape
from pathlib import Path

from blog import SITE_URL

NOINDEX = re.compile(r'<meta name="robots" content="[^"]*noindex')
CANONICAL = re.compile(r'<link rel="canonical"[^>]*>\n?\s*')


def address(path):
    """`path` relative to the site: a folder's index.html is the folder."""
    return SITE_URL + re.sub(r"(^|/)index\.html$", r"\1", path)


def main(root):
    rows = []
    for page in sorted(root.rglob("*.html")):
        text = page.read_text()
        path = page.relative_to(root).as_posix()
        if "</title>" not in text or NOINDEX.search(text):
            continue
        url = escape(address(path))
        text = CANONICAL.sub("", text)
        page.write_text(text.replace("</title>", f'</title>\n  <link rel="canonical" href="{url}">', 1))
        time = re.search(r'<time datetime="([^"]+)"', text) if re.fullmatch(r"blog/\d{4}-[^/]+\.html", path) else None
        rows.append(f"  <url><loc>{url}</loc>" + (f"<lastmod>{time[1]}</lastmod>" if time else "") + "</url>\n")
    (root / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n' + "".join(rows) + "</urlset>\n")
    print(f"sitemap.py: {len(rows)} pages")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
