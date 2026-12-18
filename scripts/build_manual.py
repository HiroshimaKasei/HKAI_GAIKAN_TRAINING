"""Build ``docs/manual.html``: the illustrated manual with a Japanese / English switch.

The manual is not written by hand.  It is generated from the two front pages of the repository,

    README.md      Japanese (what GitHub shows first)
    README.en.md   English

so the manual and the front pages cannot drift apart.  After editing either file run

    python scripts/build_manual.py

and commit ``docs/manual.html`` together with the change (``tests/test_documentation.py`` fails when
it is out of date).  Other uses:

    python scripts/build_manual.py --check                  exit code 1 when docs/manual.html is out of date
    python scripts/build_manual.py --single-file out.html   one file with the pictures inside, to send by e-mail

The script needs ``markdown-it-py``, which is installed with the application (a dependency of
Anomalib's console output).  It imports nothing from the application.
"""

from __future__ import annotations

from argparse import ArgumentParser
import base64
import html
from pathlib import Path
import re
import struct
import sys
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
MANUAL_PATH = ROOT / "docs" / "manual.html"
# (language code, source file, name on the switch); the first one is shown when nothing was chosen.
LANGUAGES = (("ja", "README.md", "日本語"), ("en", "README.en.md", "English"))
SKIP_BLOCK = re.compile(r"<!-- manual:skip -->.*?<!-- /manual:skip -->\n?", re.DOTALL)
# A small copy of app/resources/icons/00_brand_logo.png, so that the docs folder is complete on its own.
LOGO = "images/logo.png"

TEXT = {
    "ja": {
        "subtitle": "操作マニュアル",
        "contents": "目次",
        "theme": "明るい表示 / 暗い表示を切り替える",
        "zoom": "クリックで拡大",
        "close": "クリックまたは Esc キーで閉じる",
        "footer": "このマニュアルは README.md（日本語）と README.en.md（英語）から scripts/build_manual.py で生成しています。"
        "内容を直すときは、この 2 つのファイルを編集してください。",
    },
    "en": {
        "subtitle": "User manual",
        "contents": "Contents",
        "theme": "Switch between light and dark display",
        "zoom": "Click to enlarge",
        "close": "Click or press Esc to close",
        "footer": "This manual is generated from README.md (Japanese) and README.en.md (English) by "
        "scripts/build_manual.py. To change it, edit those two files.",
    },
}


def manual_source(text: str) -> str:
    """Return the Markdown that goes into the manual: without the blocks marked for the front page only."""
    return SKIP_BLOCK.sub("", text.replace("\r\n", "\n"))


def heading_slug(text: str) -> str:
    """Return the anchor GitHub gives a heading (lower case, punctuation removed, spaces as hyphens)."""
    return re.sub(r"[^\w\- ]", "", text.strip().lower()).replace(" ", "-")


def version() -> str:
    """Return the application version without importing the application."""
    match = re.search(r'APP_VERSION\s*=\s*"([^"]+)"', (ROOT / "app" / "version.py").read_text(encoding="utf-8"))
    return match.group(1) if match else ""


def _plain_text(inline_token) -> str:
    return "".join(child.content for child in inline_token.children or () if child.type in ("text", "code_inline"))


def _manual_link(target: str, language: str) -> str:
    """Rewrite a link of the front page so that it works from ``docs/manual.html``."""
    if target.startswith("#"):
        # The Markdown parser percent-encodes Japanese anchors; the headings carry the plain text.
        return f"#{language}-{unquote(target[1:])}"
    if re.match(r"[a-z][a-z0-9+.-]*:", target):
        return target
    return target[len("docs/") :] if target.startswith("docs/") else f"../{target}"


def render_language(language: str, markdown_text: str) -> tuple[str, list[tuple[int, str, str]]]:
    """Return the HTML of one language and its headings as ``(level, anchor, text)``."""
    from markdown_it import MarkdownIt

    parser = MarkdownIt("commonmark", {"html": False}).enable("table")
    tokens = parser.parse(manual_source(markdown_text))
    headings: list[tuple[int, str, str]] = []
    used: dict[str, int] = {}
    kept = []
    skip_until_close = False
    for index, token in enumerate(tokens):
        if token.type == "heading_open" and token.tag == "h1":
            # The page header already carries the product name.
            skip_until_close = True
        if skip_until_close:
            skip_until_close = token.type != "heading_close"
            continue
        if token.type == "heading_open":
            text = _plain_text(tokens[index + 1])
            slug = heading_slug(text)
            count = used.get(slug, 0)
            used[slug] = count + 1
            anchor = f"{language}-{slug}" + (f"-{count}" if count else "")
            token.attrSet("id", anchor)
            headings.append((int(token.tag[1]), anchor, text))
        for child in token.children or ():
            if child.type == "link_open":
                target = str(child.attrGet("href") or "")
                child.attrSet("href", _manual_link(target, language))
                if re.match(r"https?:", target):
                    child.attrSet("target", "_blank")
                    child.attrSet("rel", "noopener")
            elif child.type == "image":
                child.attrSet("src", _manual_link(str(child.attrGet("src") or ""), language))
        kept.append(token)
    body = parser.renderer.render(kept, parser.options, {})
    body = body.replace("<table>", '<div class="table-wrap"><table>').replace("</table>", "</table></div>")

    def figure(match: re.Match[str]) -> str:
        # The size is written into the page so that nothing moves while the pictures load.
        width, height = _picture_size(MANUAL_PATH.parent / match.group(1))
        return (
            f'<figure><img src="{match.group(1)}" alt="{match.group(2)}" width="{width}" height="{height}" tabindex="0" '
            f'title="{html.escape(TEXT[language]["zoom"])}"><figcaption>{match.group(2)}</figcaption></figure>'
        )

    body = re.sub(r'<p><img src="([^"]+)" alt="([^"]*)" ?/?></p>', figure, body)
    return body, headings


def _picture_size(path: Path) -> tuple[int, int]:
    """Return the width and height stored in the header of a PNG file."""
    with path.open("rb") as stream:
        header = stream.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path} is not a PNG file")
    return struct.unpack(">II", header[16:24])


def _contents(language: str, headings: list[tuple[int, str, str]]) -> str:
    items = []
    for level, anchor, text in headings:
        if level in (2, 3):
            items.append(f'<li class="level-{level}"><a href="#{anchor}">{html.escape(text)}</a></li>')
    label = html.escape(TEXT[language]["contents"])
    return (
        f'<nav class="contents" data-l="{language}" lang="{language}" aria-label="{label}">'
        f"<details open><summary>{label}</summary><ul>\n" + "\n".join(items) + "\n</ul></details></nav>"
    )


def _embed_pictures(page: str) -> str:
    """Replace every picture file by its content, so that the page is one file."""

    def data_uri(match: re.Match[str]) -> str:
        path = (MANUAL_PATH.parent / match.group(1)).resolve()
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f'src="data:image/png;base64,{encoded}"'

    return re.sub(r'src="([^"]+\.png)"', data_uri, page)


def build(single_file: bool = False) -> str:
    """Return the complete manual page."""
    default_language = LANGUAGES[0][0]
    articles, navigation, switches = [], [], []
    for language, source, name in LANGUAGES:
        body, headings = render_language(language, (ROOT / source).read_text(encoding="utf-8"))
        text = TEXT[language]
        articles.append(
            f'<article data-l="{language}" lang="{language}">\n{body}'
            f'<p class="footer">{html.escape(text["footer"])}</p>\n</article>'
        )
        navigation.append(_contents(language, headings))
        switches.append(f'<button type="button" data-set-lang="{language}" lang="{language}">{html.escape(name)}</button>')
    subtitles = "".join(
        f'<span data-l="{language}" lang="{language}">{html.escape(TEXT[language]["subtitle"])}</span>'
        for language, _source, _name in LANGUAGES
    )
    theme_label = " / ".join(TEXT[language]["theme"] for language, _source, _name in LANGUAGES)
    close_label = " / ".join(TEXT[language]["close"] for language, _source, _name in LANGUAGES)
    page = _PAGE
    for key, value in {
        "{{default_language}}": default_language,
        "{{languages}}": ",".join(language for language, _source, _name in LANGUAGES),
        "{{version}}": html.escape(version()),
        "{{logo}}": LOGO,
        "{{subtitles}}": subtitles,
        "{{switches}}": "".join(switches),
        "{{theme_label}}": html.escape(theme_label),
        "{{close_label}}": html.escape(close_label),
        "{{navigation}}": "\n".join(navigation),
        "{{articles}}": "\n".join(articles),
    }.items():
        page = page.replace(key, value)
    return _embed_pictures(page) if single_file else page


_PAGE = """<!DOCTYPE html>
<html lang="{{default_language}}" data-lang="{{default_language}}" data-languages="{{languages}}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AIGAIKAN Trainer マニュアル / Manual</title>
<style>
:root {
  --page: #f4f5f6; --surface: #ffffff; --raised: #eef1f3; --line: #d9dde0; --line-strong: #b9c0c5;
  --text: #1f2326; --muted: #5c666e; --strong: #111416; --link: #35627a; --accent: #4f7a92;
  --accent-soft: #dfeaf0; --on-accent: #ffffff; --shadow: 0 1px 2px rgba(20, 30, 40, 0.06);
}
html[data-theme="dark"] {
  --page: #202020; --surface: #292929; --raised: #1b1b1b; --line: #404040; --line-strong: #555555;
  --text: #d9dcde; --muted: #9aa1a7; --strong: #f2f4f5; --link: #a9cfe0; --accent: #8eb4c9;
  --accent-soft: #26353e; --on-accent: #14212a; --shadow: none;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0; background: var(--page); color: var(--text);
  font: 15px/1.75 "Segoe UI Variable Text", "Segoe UI", "Yu Gothic UI", "Noto Sans JP", "Meiryo", sans-serif;
}
html[data-lang="ja"] [data-l="en"], html[data-lang="en"] [data-l="ja"] { display: none !important; }
a { color: var(--link); }
a:focus-visible, button:focus-visible, img:focus-visible, summary:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.top {
  position: sticky; top: 0; z-index: 5; display: flex; align-items: center; gap: 14px; flex-wrap: wrap;
  padding: 10px 24px; background: var(--surface); border-bottom: 1px solid var(--line);
}
.top img { width: 34px; height: 34px; object-fit: contain; }
.top .name { font-size: 18px; font-weight: 600; color: var(--strong); letter-spacing: 0.01em; }
.top .sub { color: var(--muted); font-size: 13px; }
.top .spacer { flex: 1 1 auto; }
.switch { display: inline-flex; border: 1px solid var(--line-strong); border-radius: 8px; overflow: hidden; }
.switch button, .theme {
  font: inherit; font-size: 13px; padding: 6px 14px; border: 0; background: var(--surface); color: var(--text); cursor: pointer;
}
.switch button + button { border-left: 1px solid var(--line-strong); }
.switch button[aria-pressed="true"] { background: var(--accent); color: var(--on-accent); font-weight: 600; }
.theme { border: 1px solid var(--line-strong); border-radius: 8px; padding: 6px 10px; line-height: 1; font-size: 15px; }
.layout { display: grid; grid-template-columns: 290px minmax(0, 1fr); gap: 28px; max-width: 1360px; margin: 0 auto; padding: 24px; }
.side { position: sticky; top: 72px; align-self: start; max-height: calc(100vh - 92px); overflow-y: auto; }
.contents summary { font-weight: 600; color: var(--strong); cursor: pointer; padding: 4px 0 8px; }
.contents ul { list-style: none; margin: 0; padding: 0; border-left: 1px solid var(--line); }
.contents a {
  display: block; padding: 4px 12px; margin-left: -1px; border-left: 2px solid transparent;
  color: var(--muted); text-decoration: none; font-size: 13.5px; line-height: 1.5;
}
.contents .level-3 a { padding-left: 26px; font-size: 13px; }
.contents a:hover { color: var(--strong); }
.contents a[aria-current="true"] { color: var(--strong); border-left-color: var(--accent); background: var(--accent-soft); font-weight: 600; }
article {
  background: var(--surface); border: 1px solid var(--line); border-radius: 12px; box-shadow: var(--shadow);
  padding: 8px 40px 28px; min-width: 0;
}
h2, h3 { color: var(--strong); line-height: 1.35; scroll-margin-top: 76px; }
h2 { font-size: 23px; font-weight: 600; margin: 44px 0 14px; padding-top: 26px; border-top: 1px solid var(--line); }
article > h2:first-child { border-top: 0; margin-top: 12px; }
h3 { font-size: 17px; font-weight: 600; margin: 30px 0 10px; }
p, ul, ol { margin: 0 0 14px; }
ul, ol { padding-left: 24px; }
li { margin: 4px 0; }
li > ul, li > ol { margin: 4px 0 4px; }
strong { color: var(--strong); font-weight: 600; }
code {
  font: 13px/1.5 "Cascadia Mono", Consolas, "BIZ UDGothic", "MS Gothic", monospace;
  background: var(--raised); border: 1px solid var(--line); border-radius: 5px; padding: 1px 5px; overflow-wrap: anywhere;
}
pre { background: var(--raised); border: 1px solid var(--line); border-radius: 8px; padding: 12px 14px; overflow-x: auto; margin: 0 0 16px; tab-size: 2; }
pre code { background: none; border: 0; padding: 0; overflow-wrap: normal; }
.table-wrap { overflow-x: auto; margin: 0 0 16px; border: 1px solid var(--line); border-radius: 8px; }
table { border-collapse: collapse; width: 100%; font-size: 14px; line-height: 1.6; }
th, td { text-align: left; vertical-align: top; padding: 8px 12px; border-bottom: 1px solid var(--line); }
th { background: var(--raised); color: var(--strong); font-weight: 600; white-space: nowrap; }
tr:last-child td { border-bottom: 0; }
figure { margin: 6px 0 22px; }
figure img { display: block; max-width: 100%; width: auto; height: auto; margin: 0 auto; border: 1px solid var(--line-strong); border-radius: 8px; cursor: zoom-in; background: #202020; }
figcaption { color: var(--muted); font-size: 13px; margin-top: 6px; text-align: center; }
.footer { color: var(--muted); font-size: 13px; margin: 40px 0 0; padding-top: 16px; border-top: 1px solid var(--line); }
.zoom {
  position: fixed; inset: 0; z-index: 20; display: none; overflow: auto; padding: 24px; cursor: zoom-out;
  background: rgba(10, 12, 14, 0.88);
}
.zoom.open { display: block; }
.zoom img { display: block; margin: 0 auto; max-width: none; width: auto; height: auto; border-radius: 6px; }
.zoom p { color: #d9dcde; text-align: center; font-size: 13px; margin: 10px 0 0; }
@media (max-width: 980px) {
  .layout { grid-template-columns: minmax(0, 1fr); padding: 14px; gap: 14px; }
  .side { position: static; max-height: none; }
  article { padding: 4px 18px 22px; }
  .top { padding: 8px 14px; }
}
@media print {
  body { background: #ffffff; font-size: 11pt; }
  .top { position: static; border: 0; padding: 0 0 8pt; }
  .switch, .theme, .side, .zoom { display: none !important; }
  .layout { display: block; padding: 0; max-width: none; }
  article { border: 0; box-shadow: none; padding: 0; }
  h2 { break-after: avoid; } h3 { break-after: avoid; }
  figure, pre, tr { break-inside: avoid; }
  pre { white-space: pre-wrap; overflow-wrap: anywhere; }
  a { color: inherit; text-decoration: none; }
}
</style>
</head>
<body>
<header class="top">
  <img src="{{logo}}" alt="">
  <span class="name">AIGAIKAN Trainer</span>
  <span class="sub">{{subtitles}} &nbsp;v{{version}}</span>
  <span class="spacer"></span>
  <span class="switch" role="group" aria-label="言語 / Language">{{switches}}</span>
  <button type="button" class="theme" id="theme" title="{{theme_label}}" aria-label="{{theme_label}}">◐</button>
</header>
<div class="layout">
<aside class="side">
{{navigation}}
</aside>
<main>
{{articles}}
</main>
</div>
<div class="zoom" id="zoom" role="dialog" aria-modal="true" aria-label="{{close_label}}"><img alt=""><p>{{close_label}}</p></div>
<script>
(function () {
  var root = document.documentElement;
  var languages = root.getAttribute("data-languages").split(",");
  function stored(key) { try { return localStorage.getItem(key); } catch (error) { return null; } }
  function store(key, value) { try { localStorage.setItem(key, value); } catch (error) { /* private mode */ } }
  function known(language) { return languages.indexOf(language) >= 0 ? language : null; }

  // ----- theme: the system setting until the reader chooses
  var theme = stored("aigaikan-manual-theme");
  if (theme !== "light" && theme !== "dark") {
    theme = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }
  root.setAttribute("data-theme", theme);
  document.getElementById("theme").addEventListener("click", function () {
    theme = theme === "dark" ? "light" : "dark";
    root.setAttribute("data-theme", theme);
    store("aigaikan-manual-theme", theme);
  });

  // ----- language: a link to a section decides, then ?lang=, then the last choice, then Japanese
  function headings(language) {
    return Array.prototype.slice.call(document.querySelectorAll('article[data-l="' + language + '"] h2, article[data-l="' + language + '"] h3'));
  }
  function currentIndex(language) {
    var list = headings(language), index = -1;
    for (var i = 0; i < list.length; i++) { if (list[i].getBoundingClientRect().top <= 110) { index = i; } else { break; } }
    return index;
  }
  function markContents() {
    var language = root.getAttribute("data-lang"), list = headings(language), index = currentIndex(language);
    var links = document.querySelectorAll('.contents[data-l="' + language + '"] a');
    for (var i = 0; i < links.length; i++) {
      if (index >= 0 && links[i].getAttribute("href") === "#" + list[index].id) { links[i].setAttribute("aria-current", "true"); }
      else { links[i].removeAttribute("aria-current"); }
    }
  }
  function setLanguage(language, keepPlace) {
    var previous = root.getAttribute("data-lang"), index = keepPlace ? currentIndex(previous) : -1;
    root.setAttribute("data-lang", language);
    root.setAttribute("lang", language);
    var buttons = document.querySelectorAll("[data-set-lang]");
    for (var i = 0; i < buttons.length; i++) {
      buttons[i].setAttribute("aria-pressed", buttons[i].getAttribute("data-set-lang") === language ? "true" : "false");
    }
    if (keepPlace && language !== previous) {
      // Both languages have the same sections in the same order: stay in the section being read.
      var target = index >= 0 ? headings(language)[index] : null;
      if (target) { target.scrollIntoView({ behavior: "instant", block: "start" }); } else { window.scrollTo(0, 0); }
    }
    markContents();
  }
  var fromLink = known(location.hash.slice(1, 3)) && location.hash.charAt(3) === "-" ? location.hash.slice(1, 3) : null;
  var fromQuery = known(new URLSearchParams(location.search).get("lang"));
  setLanguage(fromLink || fromQuery || known(stored("aigaikan-manual-lang")) || languages[0], false);
  var switches = document.querySelectorAll("[data-set-lang]");
  for (var s = 0; s < switches.length; s++) {
    switches[s].addEventListener("click", function () {
      var language = this.getAttribute("data-set-lang");
      store("aigaikan-manual-lang", language);
      setLanguage(language, true);
    });
  }
  var narrow = window.matchMedia ? window.matchMedia("(max-width: 980px)") : null;
  function fitContents() {
    var lists = document.querySelectorAll(".contents details");
    for (var d = 0; d < lists.length; d++) { lists[d].open = !narrow.matches; }
  }
  if (narrow) {
    fitContents();
    if (narrow.addEventListener) { narrow.addEventListener("change", fitContents); } else { narrow.addListener(fitContents); }
  }
  var waiting = false;
  window.addEventListener("scroll", function () {
    if (waiting) { return; }
    waiting = true;
    window.requestAnimationFrame(function () { waiting = false; markContents(); });
  }, { passive: true });

  // ----- pictures: click to see them at full size
  var zoom = document.getElementById("zoom"), zoomed = zoom.querySelector("img"), opener = null;
  function closeZoom() { zoom.classList.remove("open"); if (opener) { opener.focus(); opener = null; } }
  function openZoom(picture) { opener = picture; zoomed.src = picture.currentSrc || picture.src; zoomed.alt = picture.alt; zoom.classList.add("open"); zoom.scrollTop = 0; }
  var pictures = document.querySelectorAll("figure img");
  for (var p = 0; p < pictures.length; p++) {
    pictures[p].addEventListener("click", function () { openZoom(this); });
    pictures[p].addEventListener("keydown", function (event) { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); openZoom(this); } });
  }
  zoom.addEventListener("click", closeZoom);
  document.addEventListener("keydown", function (event) { if (event.key === "Escape" && zoom.classList.contains("open")) { closeZoom(); } });
})();
</script>
</body>
</html>
"""


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(prog="build_manual", description="Build docs/manual.html from README.md and README.en.md.")
    parser.add_argument("--check", action="store_true", help="only report whether docs/manual.html is up to date")
    parser.add_argument("--single-file", metavar="PATH", help="write one file with the pictures inside to PATH")
    arguments = parser.parse_args(argv)
    if arguments.single_file:
        target = Path(arguments.single_file)
        target.write_text(build(single_file=True), encoding="utf-8", newline="\n")
        print(f"Wrote {target} ({target.stat().st_size // 1024} KB)")
        return 0
    page = build()
    if arguments.check:
        current = MANUAL_PATH.read_text(encoding="utf-8").replace("\r\n", "\n") if MANUAL_PATH.is_file() else ""
        if current == page:
            print("docs/manual.html is up to date")
            return 0
        print("docs/manual.html is out of date: run python scripts/build_manual.py", file=sys.stderr)
        return 1
    MANUAL_PATH.write_text(page, encoding="utf-8", newline="\n")
    print(f"Wrote {MANUAL_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
