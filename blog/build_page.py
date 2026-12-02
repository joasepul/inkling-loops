"""Build the standalone GitHub Pages HTML for the blog post.

Usage (from repo root; zero external dependencies required, uses python-markdown if installed):
    python3 blog/build_page.py blog/draft.md blog/site/index.html [--base-url https://user.github.io/inkling-loops] [--repo-url https://github.com/user/inkling-loops]
    cp blog/figs/*.png blog/figs/*.svg blog/site/figs/
"""
import argparse
from datetime import datetime
import html as html_mod
import re
import sys


def parse_front_matter(src):
    fm = re.match(r"^---\n(.*?)\n---\n", src, re.S)
    meta = {}
    body = src
    if fm:
        for line in fm.group(1).splitlines():
            m = re.match(r'^([A-Za-z0-9_-]+):\s*(.*)$', line.strip())
            if m:
                val = m.group(2).strip()
                if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
                    val = val[1:-1]
                meta[m.group(1)] = val
        body = src[fm.end():]
    return meta, body


def fmt_date(raw):
    try:
        dt = datetime.strptime(raw, "%Y-%m-%d")
        return f"{dt.day} {dt.strftime('%B %Y')}"
    except Exception:
        return raw


def slugify(text):
    clean = re.sub(r"<[^>]+>", "", text)
    s = re.sub(r"[^a-z0-9]+", "-", clean.lower()).strip("-")
    return s or "section"


def render_inline(text):
    """Render inline Markdown (code spans, images, links, bold, italic, bare URLs)."""
    tokens = []

    def stash(html_snip):
        idx = len(tokens)
        tokens.append(html_snip)
        return f"\x00T{idx}\x00"

    # Inline code first so nothing inside backticks is transformed.
    text = re.sub(r"`([^`]+)`", lambda m: stash(f"<code>{html_mod.escape(m.group(1))}</code>"), text)
    # Images
    text = re.sub(
        r"!\[([^\]]*)\]\(([^)]+)\)",
        lambda m: stash(f'<img alt="{html_mod.escape(m.group(1), quote=True)}" src="{html_mod.escape(m.group(2), quote=True)}" />'),
        text,
    )
    # Markdown links
    text = re.sub(
        r"\[([^\]]+)\]\(([^)]+)\)",
        lambda m: stash(f'<a href="{html_mod.escape(m.group(2), quote=True)}">{render_inline(m.group(1))}</a>'),
        text,
    )
    # Escape remaining HTML entities
    text = html_mod.escape(text, quote=False)
    # Bare URLs (in references)
    text = re.sub(
        r'(https?://[^\s<,;)\]]+)',
        lambda m: stash(f'<a href="{m.group(1)}">{m.group(1)}</a>'),
        text,
    )
    # Bold & italic
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"<em>\1</em>", text)

    for idx, snip in enumerate(tokens):
        text = text.replace(f"\x00T{idx}\x00", snip)
    return text


def md_to_html_stdlib(body):
    """Minimal, deterministic Markdown renderer covering headings, tables, fenced code, lists, paragraphs."""
    lines = body.splitlines()
    out = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        if not line.strip():
            i += 1
            continue

        # Fenced code block
        if line.startswith("```"):
            lang = line[3:].strip()
            code_lines = []
            i += 1
            while i < n and not lines[i].startswith("```"):
                code_lines.append(lines[i])
                i += 1
            if i < n:
                i += 1
            cls = f' class="language-{html_mod.escape(lang)}"' if lang else ""
            out.append(f"<pre><code{cls}>{html_mod.escape(chr(10).join(code_lines))}</code></pre>")
            continue

        # Headings
        hm = re.match(r"^(#{1,6})\s+(.*)$", line)
        if hm:
            lvl = len(hm.group(1))
            out.append(f"<h{lvl}>{render_inline(hm.group(2).strip())}</h{lvl}>")
            i += 1
            continue

        # Tables (pipe header + separator row)
        if "|" in line and i + 1 < n and re.match(r"^\s*\|?[\s:\-|]+\|[\s:\-|]*$", lines[i + 1]):
            def split_row(r):
                r = r.strip()
                if r.startswith("|"):
                    r = r[1:]
                if r.endswith("|"):
                    r = r[:-1]
                return [c.strip() for c in r.split("|")]

            headers = split_row(line)
            i += 2
            rows = []
            while i < n and "|" in lines[i] and lines[i].strip():
                rows.append(split_row(lines[i]))
                i += 1
            thead = "<thead><tr>" + "".join(f"<th>{render_inline(h)}</th>" for h in headers) + "</tr></thead>"
            tbody = "<tbody>" + "".join(
                "<tr>" + "".join(f"<td>{render_inline(c)}</td>" for c in r) + "</tr>" for r in rows
            ) + "</tbody>"
            out.append(f"<table>{thead}{tbody}</table>")
            continue

        # Unordered list
        if re.match(r"^\s*-\s+", line):
            items = []
            while i < n and re.match(r"^\s*-\s+", lines[i]):
                item_lines = [re.sub(r"^\s*-\s+", "", lines[i])]
                i += 1
                while i < n and lines[i].strip() and not re.match(r"^\s*-\s+", lines[i]) and not lines[i].startswith("#"):
                    if lines[i].startswith("  "):
                        item_lines.append(lines[i].strip())
                        i += 1
                    else:
                        break
                items.append(" ".join(item_lines))
            out.append("<ul>" + "".join(f"<li>{render_inline(it)}</li>" for it in items) + "</ul>")
            continue

        # Ordered list
        if re.match(r"^\s*\d+\.\s+", line):
            items = []
            while i < n and re.match(r"^\s*\d+\.\s+", lines[i]):
                item_lines = [re.sub(r"^\s*\d+\.\s+", "", lines[i])]
                i += 1
                while i < n and lines[i].strip() and not re.match(r"^\s*\d+\.\s+", lines[i]) and not lines[i].startswith("#"):
                    if lines[i].startswith("  "):
                        item_lines.append(lines[i].strip())
                        i += 1
                    else:
                        break
                items.append(" ".join(item_lines))
            out.append("<ol>" + "".join(f"<li>{render_inline(it)}</li>" for it in items) + "</ol>")
            continue

        # Paragraph (group consecutive plain lines)
        para_lines = [line]
        i += 1
        while i < n and lines[i].strip() and not lines[i].startswith(("#", "```")) and not re.match(r"^\s*(?:-\s+|\d+\.\s+)", lines[i]):
            if "|" in lines[i] and i + 1 < n and re.match(r"^\s*\|?[\s:\-|]+\|[\s:\-|]*$", lines[i + 1]):
                break
            para_lines.append(lines[i])
            i += 1
        out.append(f"<p>{render_inline(chr(10).join(para_lines))}</p>")

    return "\n".join(out)


def link_citations_outside_code(body_html):
    """Turn [1] or [2, 3, 4] into anchor links to #ref-n, skipping <code> and <pre> spans."""
    parts = re.split(r"(<pre>.*?</pre>|<code>.*?</code>)", body_html, flags=re.S)
    for idx in range(0, len(parts), 2):
        parts[idx] = re.sub(
            r"\[(\d+(?:,\s*\d+)*)\]",
            lambda m: "[" + ", ".join(f'<a class="cite" href="#ref-{x.strip()}">{x.strip()}</a>' for x in m.group(1).split(",")) + "]",
            parts[idx],
        )
    return "".join(parts)


def add_heading_anchors(html):
    seen = {}

    def repl(m):
        lvl, inner = m.group(1), m.group(2)
        base = slugify(inner)
        cnt = seen.get(base, 0)
        seen[base] = cnt + 1
        sid = base if cnt == 0 else f"{base}-{cnt}"
        return f'<h{lvl} id="{sid}">{inner}<a class="anchor" href="#' + sid + '" aria-label="Link to section">#</a></h' + lvl + ">"

    return re.sub(r"<h([23])>(.*?)</h\1>", repl, html, flags=re.S)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="Input Markdown file (e.g. blog/draft.md)")
    ap.add_argument("out", help="Output HTML file (e.g. blog/site/index.html)")
    ap.add_argument("--base-url", default="", help="Public site base URL for absolute og:image / canonical tags")
    ap.add_argument("--repo-url", default="", help="Optional GitHub repo URL to link in the header")
    args = ap.parse_args()

    src = open(args.src).read()
    out_path = args.out
    base_url = args.base_url.rstrip("/")
    repo_url = args.repo_url.rstrip("/")
    meta, body = parse_front_matter(src)
    title = meta.get("title", "Each loop is a hop")
    desc = meta.get(
        "description",
        "Diagnosing the period-3 limit cycle in Inkling-2-Mini and LoopRes, and a 60M-parameter adapter for scalable looped reasoning.",
    )
    date_str = fmt_date(meta.get("date", "2026-12-01"))

    try:
        import markdown  # type: ignore
        html = markdown.markdown(body, extensions=["tables", "fenced_code", "sane_lists"])
    except ImportError:
        html = md_to_html_stdlib(body)

    # Link inline citations in body (excluding References and excluding <code>/<pre>)
    ref_idx = html.find("<h2>References</h2>")
    if ref_idx > 0:
        body_, refs_ = html[:ref_idx], html[ref_idx:]
        body_ = link_citations_outside_code(body_)
        k = [0]

        def li_repl(_m):
            k[0] += 1
            return f'<li id="ref-{k[0]}">'

        refs_ = re.sub(r"<li>", li_repl, refs_)
        html = body_ + refs_

    html = add_heading_anchors(html)
    html = re.sub(r"<table>", '<div class="scroll"><table>', html).replace("</table>", "</table></div>")
    html = re.sub(r"<pre>", '<div class="scroll"><pre>', html).replace("</pre>", "</pre></div>")
    html = re.sub(
        r'<p><img alt="([^"]*)" src="([^"]+)"\s*/?>\s*<em>(.*?)</em></p>',
        r'<figure><img alt="\1" src="\2" loading="lazy"><figcaption>\3</figcaption></figure>',
        html,
        flags=re.S,
    )
    html = re.sub(
        r'<p><img alt="([^"]*)" src="([^"]+)"\s*/?></p>',
        r'<figure><img alt="\1" src="\2" loading="lazy"><figcaption>\1</figcaption></figure>',
        html,
    )

    # Remove lazy loading on the first figure for fast LCP
    html = html.replace(' loading="lazy"', "", 1)

    esc_title = html_mod.escape(title, quote=True)
    esc_desc = html_mod.escape(desc, quote=True)
    og_image = f"{base_url}/figs/og_card.png" if base_url else "figs/og_card.png"
    canonical_tags = (
        f'<link rel="canonical" href="{html_mod.escape(base_url, quote=True)}/">\n'
        f'<meta property="og:url" content="{html_mod.escape(base_url, quote=True)}/">\n'
        if base_url
        else ""
    )
    repo_link = (
        f'\n    <span>·</span>\n    <a href="{html_mod.escape(repo_url, quote=True)}">Code (GitHub)</a>'
        if repo_url
        else ""
    )

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc_title}</title>
<meta name="description" content="{esc_desc}">
{canonical_tags}<meta property="og:type" content="article">
<meta property="og:title" content="{esc_title}">
<meta property="og:description" content="{esc_desc}">
<meta property="og:image" content="{html_mod.escape(og_image, quote=True)}">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{esc_title}">
<meta name="twitter:description" content="{esc_desc}">
<meta name="twitter:image" content="{html_mod.escape(og_image, quote=True)}">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
:root {{
  color-scheme: light dark;
  --bg: light-dark(#ffffff, #0f1318);
  --surface: light-dark(#f6f8fa, #161c24);
  --ink: light-dark(#101418, #e6ebf0);
  --mute: light-dark(#55606b, #9aa5b1);
  --rule: light-dark(#e3e6ea, #262e38);
  --accent: light-dark(#007c63, #2dd4a8);
  --cite: light-dark(#1c5db3, #74b0ff);
  --target: light-dark(#fff7d6, #2b2612);
}}
:root[data-theme="light"] {{ color-scheme: light; }}
:root[data-theme="dark"] {{ color-scheme: dark; }}
* {{ box-sizing: border-box; min-width: 0; }}
html {{ scroll-behavior: smooth; }}
body {{
  background: var(--bg);
  color: var(--ink);
  font: 17px/1.68 Manrope, -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif;
  overflow-x: clip;
  margin: 0;
  -webkit-font-smoothing: antialiased;
}}
.band {{
  padding-block: clamp(28px, 5vw, 72px);
  padding-left: max(5vw, 18px, env(safe-area-inset-left, 0px));
  padding-right: max(5vw, 18px, env(safe-area-inset-right, 0px));
}}
article {{ max-width: 740px; margin: 0 auto; }}
header {{ margin-bottom: 28px; }}
h1 {{
  font-weight: 800;
  font-size: clamp(30px, 4.6vw, 46px);
  line-height: 1.1;
  letter-spacing: -0.025em;
  margin: 0 0 16px;
}}
.meta {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px 18px;
  color: var(--mute);
  font-size: 14.5px;
  padding-bottom: 18px;
  border-bottom: 1px solid var(--rule);
}}
.meta a {{ color: var(--accent); font-weight: 600; text-decoration: none; }}
.meta a:hover {{ text-decoration: underline; }}
.theme-btn {{
  margin-left: auto;
  background: var(--surface);
  color: var(--mute);
  border: 1px solid var(--rule);
  border-radius: 6px;
  padding: 4px 10px;
  font: 600 12.5px/1.4 inherit;
  cursor: pointer;
}}
.theme-btn:hover {{ color: var(--ink); }}
h2 {{
  font-weight: 800;
  font-size: clamp(21px, 2.8vw, 27px);
  line-height: 1.22;
  letter-spacing: -0.015em;
  margin: 52px 0 14px;
  padding-top: 22px;
  border-top: 1px solid var(--rule);
}}
h3 {{
  font-weight: 700;
  font-size: 19px;
  line-height: 1.3;
  margin: 34px 0 10px;
  letter-spacing: -0.01em;
}}
h2 .anchor, h3 .anchor {{
  margin-left: 8px;
  color: var(--mute);
  text-decoration: none;
  opacity: 0;
  font-weight: 500;
  transition: opacity 0.15s;
}}
h2:hover .anchor, h3:hover .anchor {{ opacity: 0.65; }}
p, li {{ overflow-wrap: break-word; }}
article > p > em:only-child {{
  display: block;
  color: var(--mute);
  font-size: 15px;
  line-height: 1.55;
  padding: 12px 14px;
  background: var(--surface);
  border-left: 3px solid var(--accent);
  border-radius: 0 6px 6px 0;
}}
strong {{ font-weight: 700; }}
a {{ color: var(--cite); text-decoration-thickness: 1px; text-underline-offset: 3px; }}
a.cite {{ text-decoration: none; font-weight: 600; }}
a.cite:hover {{ text-decoration: underline; }}
ul, ol {{ padding-left: 22px; }}
li {{ margin-bottom: 6px; }}
.scroll {{ overflow-x: auto; margin: 20px 0; }}
table {{
  border-collapse: collapse;
  font-size: 14.5px;
  font-variant-numeric: tabular-nums;
  width: 100%;
}}
th, td {{
  text-align: left;
  padding: 8px 10px;
  border-bottom: 1px solid var(--rule);
  white-space: nowrap;
}}
th {{ font-weight: 700; border-bottom: 2px solid var(--ink); }}
tbody tr:hover {{ background: var(--surface); }}
td:first-child {{ white-space: normal; min-width: 9em; }}
pre {{
  background: var(--surface);
  border: 1px solid var(--rule);
  padding: 14px 16px;
  border-radius: 6px;
  font: 13.5px/1.55 "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
  margin: 0;
}}
code {{
  font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.87em;
  background: var(--surface);
  padding: 1px 5px;
  border-radius: 4px;
}}
pre code {{ background: none; padding: 0; font-size: inherit; }}
figure {{
  margin: 30px 0;
  width: min(980px, 92vw);
  position: relative;
  left: 50%;
  transform: translateX(-50%);
}}
figure img {{
  display: block;
  width: 100%;
  height: auto;
  background: #ffffff;
  border: 1px solid var(--rule);
  border-radius: 6px;
  padding: 10px;
}}
figcaption {{
  color: var(--mute);
  font-size: 14px;
  line-height: 1.5;
  margin-top: 9px;
  max-width: 740px;
  margin-inline: auto;
}}
ol li {{ font-size: 14.5px; margin-bottom: 7px; overflow-wrap: anywhere; }}
ol li:target {{
  background: var(--target);
  padding: 2px 6px;
  margin-left: -6px;
  border-radius: 4px;
}}
footer {{
  margin-top: 56px;
  padding-top: 18px;
  border-top: 1px solid var(--rule);
  color: var(--mute);
  font-size: 13.5px;
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
}}
@media (max-width: 820px) {{
  figure {{ width: 100%; left: 0; transform: none; }}
}}
@media (max-width: 600px) {{
  body {{ font-size: 16px; }}
  table {{ font-size: 13px; }}
  th, td {{ padding: 6px 7px; }}
}}
</style>
</head>
<body>
<div class="band">
<article>
<header>
  <h1>{html_mod.escape(title)}</h1>
  <div class="meta">
    <span>{html_mod.escape(date_str)}</span>
    <span>·</span>
    <a href="https://huggingface.co/joseveda/Inkling-2-Mini-Loops">Adapter weights (HF)</a>{repo_link}
    <button class="theme-btn" type="button" id="theme-toggle" aria-label="Toggle color theme">Theme</button>
  </div>
</header>
{html}
<footer>
  <span>Inkling-2-Mini-Loops · 2026</span>
  <a href="#top" onclick="window.scrollTo({{top:0,behavior:'smooth'}});return false;">Back to top ↑</a>
</footer>
</article>
</div>
<script>
(function() {{
  const root = document.documentElement;
  const btn = document.getElementById("theme-toggle");
  const saved = localStorage.getItem("theme");
  if (saved === "light" || saved === "dark") root.setAttribute("data-theme", saved);
  function label() {{
    const cur = root.getAttribute("data-theme");
    btn.textContent = cur === "dark" ? "Light mode" : cur === "light" ? "Dark mode" : "Toggle theme";
  }}
  label();
  btn.addEventListener("click", function() {{
    const cur = root.getAttribute("data-theme");
    const next = cur ? (cur === "dark" ? "light" : "dark")
                     : (matchMedia("(prefers-color-scheme: dark)").matches ? "light" : "dark");
    root.setAttribute("data-theme", next);
    localStorage.setItem("theme", next);
    label();
  }});
}})();
</script>
</body>
</html>
"""
    open(out_path, "w").write(page)
    print(f"wrote {out_path} ({len(page):,} bytes)")


if __name__ == "__main__":
    main()
