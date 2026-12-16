#!/usr/bin/env python3
"""Render a post to a standalone HTML preview with the site's CSS, then screenshot it.

Approximates the Jekyll `post` layout closely enough for a visual review of the article body:
header, dark hero with day badge, table of contents column, prose, diagrams, tables and callouts.

Usage:
    pip install markdown pyyaml playwright && python -m playwright install chromium
    python3 tools/preview.py _posts/<file>.md --out /tmp/preview

Writes <out>/index.html, <out>/desktop.png (1280 px wide, full page) and <out>/mobile.png (390 px wide).
"""
import argparse
import html
import os
import re
import sys

import markdown
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def slugify(value, separator="-"):
    value = re.sub(r"[^\w\s-]", "", value.lower())
    return re.sub(r"\s+", separator, value.strip())


def load(path):
    src = open(path, encoding="utf-8").read()
    _, fm, body = src.split("---", 2)
    return yaml.safe_load(fm), body


def render(post_path, out_dir):
    fm, body = load(post_path)
    tracks = yaml.safe_load(open(os.path.join(ROOT, "_data/tracks.yml"), encoding="utf-8"))
    track = next((t for t in tracks if t["id"] == fm.get("series")), None)
    roadmap = yaml.safe_load(open(os.path.join(ROOT, "_data", track["roadmap"] + ".yml"), encoding="utf-8")) if track else []
    day = next((d for d in roadmap if d["day"] == fm.get("series_day")), {})
    stage = next((s for s in (track or {}).get("stages", []) if s["id"] == day.get("stage")), {"name": "", "tone": "foundations"})

    # Liquid used inside posts: only relative_url links.
    body = re.sub(r"\{\{\s*'([^']+)'\s*\|\s*relative_url\s*\}\}", r"\1", body)
    # Mermaid fences: same markup kramdown produces, so site.js would pick them up.
    body = re.sub(r"```mermaid\n(.*?)```",
                  lambda m: '<div class="language-mermaid highlighter-rouge"><pre><code class="language-mermaid">'
                  + html.escape(m.group(1)) + "</code></pre></div>", body, flags=re.S)
    content = markdown.markdown(body, extensions=["tables", "md_in_html", "fenced_code", "toc"],
                                extension_configs={"toc": {"slugify": slugify}})

    css = "".join(f'<link rel="stylesheet" href="file://{ROOT}/assets/css/{n}">' for n in ("site.css", "tracks.css", "article.css"))
    words = len(re.sub(r"<[^>]+>", " ", content).split())
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{html.escape(fm.get('title',''))}</title>{css}</head>
<body class="post">
<header class="site-header"><div class="wrap header-inner"><a class="brand" href="#"><span class="brand-mark"><i></i><i></i><i></i></span>
<span class="brand-text"><strong>Leonardo RA</strong><span>Data engineering, cloud and AI</span></span></a>
<nav class="site-nav"><a href="#">Tracks</a><a href="#">About</a><a href="https://github.com/">GitHub</a></nav></div></header>
<main>
<header class="post-hero stage--{stage.get('tone','foundations')}"><div class="wrap">
<p class="post-kicker"><a href="#">{html.escape((track or {}).get('name',''))} in {(track or {}).get('days','')} days</a></p>
<div class="day-badge"><span class="day-num">Day {fm.get('series_day','')}</span><span class="day-stage">{html.escape(stage.get('name',''))}</span></div>
<h1 class="post-title">{html.escape(fm.get('title',''))}</h1>
<p class="post-lead">{html.escape(fm.get('description',''))}</p>
<ul class="post-meta"><li>{words // 220 + 1} min read</li><li>{html.escape(str(fm.get('date','')))[:10]}</li></ul>
</div></header>
<div class="wrap post-grid"><aside class="toc"><p class="toc-title">On this page</p><nav class="toc-list"></nav></aside>
<article class="prose post-body">{content}</article></div>
</main>
<script>
document.querySelectorAll('.post-body h2[id]').forEach(function(h){{var a=document.createElement('a');a.href='#'+h.id;a.textContent=h.textContent;document.querySelector('.toc-list').appendChild(a);}});
</script>
</body></html>"""
    os.makedirs(out_dir, exist_ok=True)
    out_html = os.path.join(out_dir, "index.html")
    open(out_html, "w", encoding="utf-8").write(page)
    return out_html


def screenshot(out_html, out_dir):
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("playwright not installed: skipped screenshots", file=sys.stderr)
        return
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for name, width in (("desktop", 1280), ("mobile", 390)):
            page = browser.new_page(viewport={"width": width, "height": 900})
            page.goto("file://" + out_html)
            page.wait_for_timeout(800)
            overflow = page.evaluate("document.documentElement.scrollWidth > document.documentElement.clientWidth")
            page.screenshot(path=os.path.join(out_dir, f"{name}.png"), full_page=True)
            print(f"{name}: {os.path.join(out_dir, name + '.png')}  horizontal overflow: {overflow}")
        browser.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("post")
    ap.add_argument("--out", default="/tmp/preview")
    a = ap.parse_args()
    html_path = render(a.post, a.out)
    print("html:", html_path)
    screenshot(html_path, a.out)
