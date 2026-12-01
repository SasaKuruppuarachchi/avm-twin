#!/usr/bin/env python3
"""Static checks for the project page (stdlib only).

  python3 tools/check_links.py            # structure + local references + sizes
  python3 tools/check_links.py --serve    # also serve the folder over HTTP and fetch every local asset

Checks
  * HTML structure: balanced tags (void elements excepted), duplicate ids, <img> without alt,
    in-page #fragment links that point to a missing id, <caption> not first in <table>.
  * Every local file referenced by src / href / poster (and url(...) in CSS) exists.
    Elements marked with `data-placeholder` are expected to be missing until you drop the file in;
    they are listed separately and do not fail the check.
  * Media budget: each image <= 300 KB, whole repo (excluding .git) < 30 MB.
Exit code 1 on any error.
"""
from __future__ import annotations

import argparse
import functools
import http.server
import os
import re
import sys
import threading
import urllib.parse
import urllib.request
from html.parser import HTMLParser

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
# elements whose end tag may be omitted in valid HTML; we still expect them closed in our source
REF_ATTRS = ("src", "href", "poster")
IMG_LIMIT = 300 * 1024
REPO_LIMIT = 30 * 1024 * 1024


def is_local(url: str) -> bool:
    if not url or url.startswith(("#", "data:", "mailto:", "javascript:")):
        return False
    return urllib.parse.urlparse(url).scheme == "" and not url.startswith("//")


class PageParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack: list[tuple[str, int]] = []
        self.errors: list[str] = []
        self.ids: dict[str, int] = {}
        self.refs: list[tuple[str, str, bool, int]] = []   # (url, tag, placeholder, line)
        self.fragments: list[tuple[str, int]] = []
        self.table_children: list[list[str]] = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        line = self.getpos()[0]
        if self.table_children and tag in ("caption", "thead", "tbody", "tr", "colgroup", "tfoot"):
            if len(self.stack) and self.stack[-1][0] == "table":
                self.table_children[-1].append(tag)
        if tag == "table":
            self.table_children.append([])
        if "id" in a:
            if a["id"] in self.ids:
                self.errors.append(f"line {line}: duplicate id '{a['id']}' (first at line {self.ids[a['id']]})")
            else:
                self.ids[a["id"]] = line
        if tag == "img" and "alt" not in a:
            self.errors.append(f"line {line}: <img> without alt")
        placeholder = "data-placeholder" in a
        for k in REF_ATTRS:
            v = a.get(k)
            if v is None:
                continue
            if v.startswith("#") and len(v) > 1 and tag == "a":
                self.fragments.append((v[1:], line))
            elif is_local(v) and not (tag == "use"):
                self.refs.append((v, tag, placeholder, line))
        if tag not in VOID:
            self.stack.append((tag, line))

    def handle_startendtag(self, tag, attrs):
        # <use href="#..."/> etc. inside SVG
        self.handle_starttag(tag, attrs)
        if tag not in VOID and self.stack and self.stack[-1][0] == tag:
            self.stack.pop()

    def handle_endtag(self, tag):
        line = self.getpos()[0]
        if tag in VOID:
            return
        if tag == "table" and self.table_children:
            kids = self.table_children.pop()
            if "caption" in kids and kids[0] != "caption":
                self.errors.append(f"line {line}: <caption> must be the first child of <table>")
        if not self.stack:
            self.errors.append(f"line {line}: stray </{tag}>")
            return
        if self.stack[-1][0] == tag:
            self.stack.pop()
            return
        names = [t for t, _ in self.stack]
        if tag in names:
            while self.stack and self.stack[-1][0] != tag:
                t, l = self.stack.pop()
                self.errors.append(f"line {l}: <{t}> not closed before </{tag}> at line {line}")
            self.stack.pop()
        else:
            self.errors.append(f"line {line}: stray </{tag}>")


def human(n: float) -> str:
    for u in ("B", "KB", "MB"):
        if n < 1024:
            return f"{n:.0f} {u}"
        n /= 1024
    return f"{n:.1f} GB"


def repo_size() -> int:
    total = 0
    for d, dirs, files in os.walk(ROOT):
        dirs[:] = [x for x in dirs if x != ".git"]
        for f in files:
            total += os.path.getsize(os.path.join(d, f))
    return total


def serve_and_fetch(paths: list[str]) -> list[str]:
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a, **k):
            pass

    handler = functools.partial(Quiet, directory=ROOT)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    errs = []
    try:
        for p in ["index.html"] + paths:
            url = f"http://127.0.0.1:{port}/{urllib.parse.quote(p)}"
            try:
                with urllib.request.urlopen(url, timeout=10) as r:
                    body = r.read()
                    if r.status != 200 or (p != "index.html" and len(body) != os.path.getsize(os.path.join(ROOT, p))):
                        errs.append(f"HTTP {r.status}: {p}")
            except Exception as e:  # noqa: BLE001
                errs.append(f"HTTP error {e}: {p}")
    finally:
        srv.shutdown()
    print(f"  served on 127.0.0.1:{port}, fetched {len(paths) + 1} URLs, {len(errs)} failures")
    return errs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", action="store_true", help="serve the folder and fetch every existing local asset")
    args = ap.parse_args()

    html_path = os.path.join(ROOT, "index.html")
    src = open(html_path, encoding="utf-8").read()
    p = PageParser()
    p.feed(src)
    p.close()
    errors = list(p.errors)
    for t, l in p.stack:
        if t not in ("html", "body", "head"):
            errors.append(f"line {l}: <{t}> never closed")
    if not src.lstrip().lower().startswith("<!doctype html>"):
        errors.append("missing <!doctype html>")
    for frag, line in p.fragments:
        if frag not in p.ids:
            errors.append(f"line {line}: link to missing #{frag}")

    # CSS url(...) references
    css_refs = []
    for d, _, files in os.walk(os.path.join(ROOT, "assets", "css")):
        for f in files:
            if f.endswith(".css"):
                for m in re.finditer(r"url\(\s*['\"]?([^'\")]+)", open(os.path.join(d, f), encoding="utf-8").read()):
                    u = m.group(1)
                    if is_local(u):
                        rel = os.path.relpath(os.path.normpath(os.path.join(d, u)), ROOT)
                        css_refs.append((rel, "css", False, 0))

    present, placeholders, broken = [], [], []
    for url, tag, ph, line in p.refs + css_refs:
        rel = urllib.parse.unquote(urllib.parse.urlparse(url).path)
        path = os.path.join(ROOT, rel)
        if os.path.isfile(path):
            present.append(rel)
        elif ph:
            placeholders.append(rel)
        else:
            broken.append(f"line {line}: <{tag}> -> {rel} (missing)")
    errors += broken

    print(f"Project page check: {ROOT}")
    print(f"  references: {len(set(present))} present, {len(set(placeholders))} placeholders pending, {len(broken)} broken")
    if placeholders:
        print("  placeholders (drop files with these exact paths to fill them):")
        for r in sorted(set(placeholders)):
            print(f"    - {r}")

    # unreferenced media (informational)
    referenced = set(present) | set(placeholders)
    for sub in ("assets/img", "assets/video"):
        for f in sorted(os.listdir(os.path.join(ROOT, sub))):
            rel = f"{sub}/{f}"
            if rel not in referenced and not f.startswith("."):
                print(f"  note: {rel} is not referenced by index.html")

    # media budget
    for sub in ("assets/img",):
        for f in sorted(os.listdir(os.path.join(ROOT, sub))):
            fp = os.path.join(ROOT, sub, f)
            if os.path.getsize(fp) > IMG_LIMIT:
                errors.append(f"{sub}/{f} is {human(os.path.getsize(fp))} (> 300 KB)")
    total = repo_size()
    print(f"  repo size (excluding .git): {human(total)} (limit 30 MB)")
    if total > REPO_LIMIT:
        errors.append(f"repo size {human(total)} exceeds 30 MB")

    if args.serve:
        errors += serve_and_fetch(sorted(set(present)))

    if errors:
        print(f"\nFAIL: {len(errors)} problem(s)")
        for e in errors:
            print("  -", e)
        return 1
    print("\nOK: structure valid, all non-placeholder references resolve")
    return 0


if __name__ == "__main__":
    sys.exit(main())
