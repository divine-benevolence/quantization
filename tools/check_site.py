#!/usr/bin/env python3
"""House-rule lint for the Markdown sources, and link/JSON checks for the built site.

    python3 tools/check_site.py                     # lint the sources only
    python3 tools/check_site.py _site /quantization # ...and check the built site under that baseurl

Source rules (PROMPT.md §4.2): no inline style attributes; links inside raw HTML point at .html pages,
because jekyll-relative-links rewrites .md links only in Markdown syntax; code folds carry markdown="1",
because kramdown leaves the Markdown inside raw HTML alone without it; every chapter has a description
and six rung markers. Standing rules from the owner: the references page (Appendix E, "Bibliography &
Sources") is the last entry of the navigation, and the appearance button is the paint-palette icon alone
(no text label, never "Aa"). Site checks: the generated JSON parses, and every internal href/src in every built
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
        for m in re.finditer(r'<details class="code-fold"(?![^>]*\bmarkdown="1")[^>]*>', body):
            errors.append(f"{name}: {m.group(0)} needs markdown=\"1\", or its code renders as plain text")
        if re.match(r"\d\d_", name):
            if not re.search(r"^description:", src, re.M):
                errors.append(f"{name}: no description in front matter")
            rungs = [int(r) for r in re.findall(r'class="rung" data-r="(\d)"', body)]
            if rungs != list(range(6)):
                errors.append(f"{name}: rung markers {rungs}, expected 0..5 in order")
            if 'class="rung-end"' not in body:
                errors.append(f"{name}: no rung-end marker")
    errors += owner_rules()
    return errors


def owner_rules():
    errors = []
    cfg = open(os.path.join(ROOT, "_config.yml"), encoding="utf-8").read()
    urls = re.findall(r'^\s*- \{ title: "[^"]*", url: "([^"]+)"', cfg, re.M)
    if not urls or urls[-1] != "/appendix_e_bibliography":
        errors.append(f"_config.yml: the references page /appendix_e_bibliography must be the last page of the navigation (last is {urls[-1] if urls else None})")
    layout = open(os.path.join(ROOT, "_layouts", "default.html"), encoding="utf-8").read()
    m = re.search(r'<button[^>]*id="prefsOpen"[^>]*>(.*?)</button>', layout, re.S)
    if not m:
        errors.append("_layouts/default.html: no #prefsOpen appearance button")
    else:
        inner = m.group(1)
        text = re.sub(r"<[^>]+>", "", inner).strip()
        if 'class="palette-ic"' not in inner or text or "Aa" in inner:
            errors.append("_layouts/default.html: #prefsOpen must hold only the palette-ic icon, with no text label and never \"Aa\"")
    return errors


class Links(html.parser.HTMLParser):
    def __init__(self):
        super().__init__(); self.links = []
    def handle_starttag(self, tag, attrs):
        for k, v in attrs:
            if v and ((k == "href" and tag in ("a", "link")) or (k == "src" and tag in ("script", "img", "source", "track", "video"))
                      or (k == "poster" and tag == "video")):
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
