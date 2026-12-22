#!/usr/bin/env python3
"""Assemble Appendix E from every chapter's References table.

Each chapter ends with a table  | Source | Authors / Org, Year | Link | What this chapter takes from it |,
and so do the two Big Picture pages (big_picture.md, big_picture_video.md).
This script collects the rows, merges duplicates (same link), groups each source under the part of the
book that cites it first, lists every citing chapter, and rewrites the generated section of
appendix_e_bibliography.md between the BEGIN/END markers.

    python3 tools/build_bibliography.py            # rewrite the appendix
    python3 tools/build_bibliography.py --check    # exit 1 if it is out of date
"""
import glob
import os
import re
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PARTS = [(0, 0, "Orientation"), (1, 7, "Part I — Foundations"), (8, 16, "Part II — Methods and Regimes"),
         (17, 21, "Part III — CNN and Vision Quantization"), (22, 34, "Part IV — LLM Quantization"),
         (35, 37, "Part V — Formats and Serialization"), (38, 41, "Part VI — Frameworks and Kernels"),
         (42, 49, "Part VII — Practice")]
# pages outside the numbered chapters that also carry a References table: file → label in the "Cited in" column
EXTRA = {"big_picture": "BP", "big_picture_video": "Video"}
START = "Start here — The Big Picture"
BEGIN, END = "<!-- BEGIN GENERATED: do not edit by hand; run tools/build_bibliography.py -->", "<!-- END GENERATED -->"


def norm(url):
    u = url.strip().lower().rstrip("/")
    u = re.sub(r"^https?://(www\.)?", "", u)
    u = re.sub(r"arxiv\.org/(abs|pdf)/(\d{4}\.\d{4,5})(v\d+)?(\.pdf)?", r"arxiv:\2", u)
    return u


def rows():
    out = []
    paths = sorted(glob.glob(os.path.join(ROOT, "[0-9][0-9]_*.md"))) + [os.path.join(ROOT, f + ".md") for f in EXTRA]
    for path in paths:
        name = os.path.basename(path)[:-3]; num = int(name[:2]) if name[:2].isdigit() else None
        src = open(path, encoding="utf-8").read()
        m = re.search(r"^## References\s*\n(.*?)(?=^## |\Z)", src, re.S | re.M)
        if not m:
            continue
        for line in m.group(1).splitlines():
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) < 4 or cells[0] in ("Source", "") or set(cells[0]) <= set("-: "):
                continue
            link = re.search(r"\]\(([^)]+)\)", cells[2])
            out.append({"title": cells[0], "who": cells[1], "link_md": cells[2], "url": link.group(1) if link else "",
                        "note": cells[3], "ch": num, "file": name})
    return out


def first(e):
    """The chapter a source is grouped under: the first numbered chapter citing it, or -1 if only the Big Picture does."""
    nums = [c for c, _ in e["chs"] if c is not None]
    return min(nums) if nums else -1


def cite(c, f):
    return f"[{c}](./{f}.md)" if c is not None else f"[{EXTRA[f]}](./{f}.md)"


def build():
    merged = {}
    for r in rows():
        key = norm(r["url"]) if r["url"] else r["title"].lower()
        e = merged.setdefault(key, {**r, "chs": []})
        if (r["ch"], r["file"]) not in e["chs"]:
            e["chs"].append((r["ch"], r["file"]))
    entries = sorted(merged.values(), key=lambda e: (first(e), e["title"].lower()))
    n_cites = sum(len(e["chs"]) for e in entries)
    md = [BEGIN, "", f"**{len(entries)} sources**, cited {n_cites} times across the chapters and the Big Picture.", ""]
    for lo, hi, part in [(-1, -1, START)] + PARTS:
        group = [e for e in entries if lo <= first(e) <= hi]
        if not group:
            continue
        md += [f"## {part}", "", "| Source | Authors / Org, Year | Link | Why it matters | Cited in |", "|---|---|---|---|---|"]
        for e in group:
            cites = ", ".join(cite(c, f) for c, f in sorted(e["chs"], key=lambda x: (x[0] is None, x[0] or 0, x[1])))
            md.append(f"| {e['title']} | {e['who']} | {e['link_md']} | {e['note']} | {cites} |")
        md.append("")
    md.append(END)
    return "\n".join(md)


def main():
    path = os.path.join(ROOT, "appendix_e_bibliography.md"); doc = open(path, encoding="utf-8").read()
    gen = build()
    new = re.sub(re.escape(BEGIN) + r".*?" + re.escape(END), lambda _: gen, doc, flags=re.S) if BEGIN in doc else doc.rstrip() + "\n\n" + gen + "\n"
    if "--check" in sys.argv:
        if new != doc:
            print("appendix_e_bibliography.md is out of date: run tools/build_bibliography.py", file=sys.stderr); sys.exit(1)
        return
    open(path, "w", encoding="utf-8").write(new); print(gen.splitlines()[2])


if __name__ == "__main__":
    main()
