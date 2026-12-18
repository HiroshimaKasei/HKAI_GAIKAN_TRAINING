"""The two front pages (Japanese ``README.md``, English ``README.en.md``) and the manual built from them."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[1]
JAPANESE = ROOT / "README.md"
ENGLISH = ROOT / "README.en.md"
MANUAL = ROOT / "docs" / "manual.html"


def _build_manual_module():
    specification = importlib.util.spec_from_file_location("build_manual", ROOT / "scripts" / "build_manual.py")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8").replace("\r\n", "\n")


def _structure(text: str) -> dict[str, list]:
    """Describe a Markdown page by its blocks, ignoring the words."""
    headings: list[int] = []
    code_blocks: list[str] = []
    tables: list[tuple[int, int]] = []
    pictures: list[str] = []
    list_items = 0
    in_code = False
    table_rows = 0
    table_columns = 0
    for line in text.split("\n"):
        if line.startswith("```"):
            if in_code:
                in_code = False
            else:
                in_code = True
                code_blocks.append(line + "\n")
            continue
        if in_code:
            code_blocks[-1] += line + "\n"
            continue
        if line.startswith("|"):
            table_rows += 1
            table_columns = max(table_columns, line.count("|"))
            continue
        if table_rows:
            tables.append((table_rows, table_columns))
            table_rows = table_columns = 0
        heading = re.match(r"(#{1,6}) ", line)
        if heading:
            headings.append(len(heading.group(1)))
        if re.match(r"\s*([-*]|\d+\.) ", line):
            list_items += 1
        pictures += re.findall(r"!\[[^\]]*\]\(([^)]+)\)", line)
    if table_rows:
        tables.append((table_rows, table_columns))
    return {
        "headings": headings,
        "code_blocks": code_blocks,
        "tables": tables,
        "pictures": pictures,
        "list_items": [list_items],
    }


def _headings(text: str) -> list[str]:
    return [match.group(1) for match in re.finditer(r"^#{1,6} (.+)$", re.sub(r"```.*?```", "", text, flags=re.DOTALL), re.MULTILINE)]


def test_japanese_is_the_front_page_and_each_page_links_to_the_other() -> None:
    japanese, english = _read(JAPANESE), _read(ENGLISH)

    # GitHub shows README.md: it is the Japanese page, and each page offers the other language at the top.
    assert "**日本語** | [English](README.en.md)" in japanese.split("## ")[0]
    assert "[日本語](README.md) | **English**" in english.split("## ")[0]
    assert re.search(r"[぀-ヿ一-鿿]", japanese.split("## ")[1])
    assert not re.search(r"[぀-ヿ一-鿿]", english.split("<!-- /manual:skip -->")[1].replace("EN / 日本語", ""))
    # Both point to the manual with the language switch.
    assert "(docs/manual.html)" in japanese and "(docs/manual.html)" in english


def test_both_languages_have_the_same_blocks_in_the_same_order() -> None:
    """A section, table row, command or picture added to one language must be added to the other."""
    japanese, english = _structure(_read(JAPANESE)), _structure(_read(ENGLISH))

    assert japanese["headings"] == english["headings"]
    assert japanese["tables"] == english["tables"]
    assert japanese["list_items"] == english["list_items"]
    # Commands, JSON and diagrams are not translated: identical in both pages.
    assert japanese["code_blocks"] == english["code_blocks"]
    # The same pictures, each taken from the application in its own language.
    assert english["pictures"]
    assert [path.replace("/ja/", "/en/") for path in japanese["pictures"]] == english["pictures"]
    assert all("/ja/" in path for path in japanese["pictures"])


@pytest.mark.parametrize("page", [JAPANESE, ENGLISH], ids=["ja", "en"])
def test_every_picture_file_and_section_link_of_a_front_page_exists(page: Path) -> None:
    build_manual = _build_manual_module()
    text = _read(page)
    anchors = {build_manual.heading_slug(heading.replace("`", "").replace("*", "")) for heading in _headings(text)}
    targets = re.findall(r"\]\(([^)\s]+)\)", re.sub(r"```.*?```", "", text, flags=re.DOTALL))

    assert targets
    for target in targets:
        if target.startswith("#"):
            assert target[1:] in anchors, f"{page.name}: no heading for {target}"
        elif not re.match(r"[a-z][a-z0-9+.-]*:", target):
            assert (ROOT / target).is_file(), f"{page.name}: {target} does not exist"


def test_manual_is_built_from_the_current_front_pages() -> None:
    """docs/manual.html is generated: after editing a README, run python scripts/build_manual.py."""
    pytest.importorskip("markdown_it")
    build_manual = _build_manual_module()

    assert MANUAL.is_file(), "run python scripts/build_manual.py"
    assert _read(MANUAL) == build_manual.build(), "docs/manual.html is out of date: run python scripts/build_manual.py"


def test_manual_opens_in_japanese_and_can_switch_to_english() -> None:
    page = _read(MANUAL)

    # Japanese without any script, and one switch button per language.
    assert '<html lang="ja" data-lang="ja"' in page
    assert re.findall(r'data-set-lang="(\w+)"', page) == ["ja", "en"]
    assert 'html[data-lang="ja"] [data-l="en"], html[data-lang="en"] [data-l="ja"] { display: none' in page
    articles = {language: body for language, body in re.findall(r'<article data-l="(\w+)"[^>]*>(.*?)</article>', page, re.DOTALL)}
    assert set(articles) == {"ja", "en"}
    # The language switch keeps the reader in the same section, so both need the same sections.
    sections = {language: re.findall(r"<h([23]) id=", body) for language, body in articles.items()}
    assert sections["ja"] == sections["en"] and len(sections["ja"]) > 20
    # What is only for the GitHub front page is left out.
    assert "manual:skip" not in page and "README.en.md)" not in page
    # Every link to a section and every picture of the manual exists.
    identifiers = set(re.findall(r' id="([^"]+)"', page))
    for anchor in re.findall(r'href="#([^"]+)"', page):
        assert anchor in identifiers, anchor
    pictures = re.findall(r'<img src="([^"]+)"', page)
    assert len(pictures) > 10
    for picture in pictures:
        assert (MANUAL.parent / picture).resolve().is_file(), picture
    # Nothing is loaded from the network: the manual works on a PC without internet access.
    assert not re.findall(r'(?:src|href)="https?://[^"]+"\s*(?:>|/>)', page.split("<body>")[0])
    assert "<script src" not in page and '<link rel="stylesheet"' not in page


def test_single_file_manual_carries_its_pictures(tmp_path: Path) -> None:
    pytest.importorskip("markdown_it")
    build_manual = _build_manual_module()
    target = tmp_path / "manual.html"

    assert build_manual.main(["--single-file", str(target)]) == 0

    page = target.read_text(encoding="utf-8")
    assert not re.findall(r'<img src="(?!data:image/png;base64,)', page)
    assert build_manual.main(["--check"]) == 0
