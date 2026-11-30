#!/usr/bin/env python3
"""House-rule lint for the Markdown sources, and link/JSON checks for the built site.

    python3 tools/check_site.py                     # lint the sources only
    python3 tools/check_site.py _site /quantization # ...and check the built site under that baseurl

Source rules (PROMPT.md §4.2): no inline style attributes; links inside raw HTML point at .html pages,
because jekyll-relative-links rewrites .md links only in Markdown syntax; every chapter has a description
and six rung markers. Site checks: the generated JSON parses, and every internal href/src in every built
page resolves to a file.
"""
import glob
import html.parser
import json
import os
import re
import sys
import urllib.parse

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FENCE = re.compile(r"^(```|~~~).*?^\1", re.S | re.M)


def lint():
    errors = []
    for path in sorted(glob.glob(os.path.join(ROOT, "*.md"))):
        name = os.path.basename(path); src = open(path, encoding="utf-8").read(); body = FENCE.sub("", src)
        for m in re.finditer(r"\sstyle\s*=\s*\"", body):
            errors.append(f"{name}: inline style attribute near {body[max(0, m.start() - 40):m.start() + 40]!r}")
        for m in re.finditer(r"href=\"(\./)?[0-9a-z_]+\.md(#[^\"]*)?\"", body):
            errors.append(f"{name}: raw-HTML link to a .md file ({m.group(0)}); use .html")
        if re.match(r"\d\d_", name):
            if not re.search(r"^description:", src, re.M):
                errors.append(f"{name}: no description in front matter")
            rungs = [int(r) for r in re.findall(r'class="rung" data-r="(\d)"', body)]
            if rungs != list(range(6)):
                errors.append(f"{name}: rung markers {rungs}, expected 0..5 in order")
            if 'class="rung-end"' not in body:
                errors.append(f"{name}: no rung-end marker")
    return errors


class Links(html.parser.HTMLParser):
    def __init__(self):
        super().__init__(); self.links = []
    def handle_starttag(self, tag, attrs):
        for k, v in attrs:
            if v and ((k == "href" and tag in ("a", "link")) or (k == "src" and tag in ("script", "img"))):
                self.links.append(v)


def check_site(site, base):
    errors = []
    for rel in ("assets/data/methods.json", "assets/data/search.json"):
        try:
            json.load(open(os.path.join(site, rel), encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            errors.append(f"{rel}: invalid JSON ({e})")
    pages = sorted(glob.glob(os.path.join(site, "**", "*.html"), recursive=True))
    for page in pages:
        p = Links(); p.feed(open(page, encoding="utf-8").read())
        for href in p.links:
            u = urllib.parse.urlparse(href)
            if u.scheme or u.netloc or href.startswith(("#", "mailto:", "javascript:", "data:")):
                continue
            path = urllib.parse.unquote(u.path)
            if path.startswith(base + "/") or path == base:
                target = os.path.join(site, path[len(base):].lstrip("/"))
            elif path.startswith("/"):
                errors.append(f"{os.path.relpath(page, site)}: link outside the base url: {href}"); continue
            else:
                target = os.path.normpath(os.path.join(os.path.dirname(page), path))
            if path.endswith("/") or os.path.isdir(target):
                target = os.path.join(target, "index.html")
            if not (os.path.exists(target) or os.path.exists(target + ".html")):
                errors.append(f"{os.path.relpath(page, site)}: broken link {href}")
    return errors, len(pages)


def main(argv):
    errors = lint(); msg = "sources lint clean"
    if argv:
        site_errors, n = check_site(argv[0], argv[1].rstrip("/") if len(argv) > 1 else "")
        errors += site_errors; msg += f"; {n} built pages, links and JSON checked"
    for e in errors:
        print("ERROR", e)
    print(msg if not errors else f"{len(errors)} problem(s)")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main(sys.argv[1:])
