"""Sanity checks for the static website in website/."""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

SITE = Path(__file__).resolve().parents[1] / "website"
PUBLIC_URL = "https://skolfie.com/"
PAGES = ("index.html", "how-it-works.html", "schools.html", "privacy.html", "contact.html")


class _Collector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.hrefs: list[str] = []
        self.srcs: list[str] = []
        self.controls: list[str] = []
        self.imgs_without_alt: list[str] = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if a.get("id"):
            self.ids.add(a["id"])
        if a.get("aria-controls"):
            self.controls.append(a["aria-controls"])
        if tag in ("a", "link") and a.get("href"):
            self.hrefs.append(a["href"])
        if tag in ("script", "img", "source") and a.get("src"):
            self.srcs.append(a["src"])
        if tag == "video" and a.get("poster"):
            self.srcs.append(a["poster"])
        if tag == "img" and "alt" not in a:
            self.imgs_without_alt.append(a.get("src", ""))


def _read(name: str) -> str:
    return (SITE / name).read_text(encoding="utf-8")


def _page(name: str) -> _Collector:
    c = _Collector()
    c.feed(_read(name))
    return c


def _canonical_href(name: str) -> str:
    """Public path for a site file: / and /sv/ for home, .html for inner pages."""
    if name == "index.html":
        return "/"
    if name == "sv/index.html":
        return "/sv/"
    return "/" + name


def _local_file(page: str, href: str) -> Path:
    path = href.partition("#")[0].split("?", 1)[0]
    if not path:
        return SITE / page
    if path.startswith("/"):
        rel = path.lstrip("/")
        if not rel or path.endswith("/"):
            return SITE / rel / "index.html"
        return SITE / rel
    return ((SITE / page).parent / path).resolve()


def _site_name(path: Path) -> str:
    return path.resolve().relative_to(SITE.resolve()).as_posix()


def test_files_exist():
    names = PAGES + (
        "styles.css", "main.js", "config.js", "robots.txt", "sitemap.xml",
        "assets/logo.svg", "assets/icon.svg",
    )
    for name in names:
        assert (SITE / name).is_file(), name


@pytest.mark.parametrize("name", PAGES)
def test_links_and_anchors_resolve(name):
    c = _page(name)
    for href in c.hrefs:
        if href.startswith(("http", "mailto:")) or href == "#":
            continue
        target = _local_file(name, href)
        assert target.is_file(), href
        frag = href.partition("#")[2]
        if frag:
            assert frag in _page(_site_name(target)).ids, href
    for target in c.controls:
        assert target in c.ids, target


@pytest.mark.parametrize("name", PAGES)
def test_local_assets_only(name):
    c = _page(name)
    for src in c.srcs:
        assert not src.startswith(("http", "//")), f"external resource {src}"
        assert (SITE / src.split("?", 1)[0]).is_file(), src
    external = [h for h in c.hrefs if h.startswith("http") and not h.startswith(PUBLIC_URL)]
    assert not external, "no third-party links or fonts"
    assert not c.imgs_without_alt


def test_fonts_are_self_hosted():
    css = _read("styles.css")
    fonts = re.findall(r"url\((assets/fonts/[^)]+)\)", css)
    assert len(fonts) >= 3
    for ref in fonts:
        assert (SITE / ref).is_file(), ref
    assert "fonts.googleapis" not in css


def test_config_ships_without_links_or_secrets():
    cfg = _read("config.js")
    assert re.search(r'appUrl:\s*""', cfg)
    # Only the company's public inbox, never a personal address.
    assert re.search(r'contactEmail:\s*"info@skolfie\.se"', cfg)
    assert "gradio.live" not in cfg.split("window.SKOLFIE_CONFIG", 1)[1]


def test_brand_tokens():
    css = _read("styles.css").lower()
    assert "#ffd50b" in css  # the one yellow
    assert "playfair display" in css and "inter tight" in css


def test_film_clips_have_posters_and_stay_light():
    refs = set()
    for name in PAGES:
        refs |= {s for s in _page(name).srcs if s.startswith(("assets/photos/", "assets/video/"))}
    clips = {r for r in refs if r.endswith((".mp4", ".webm"))}
    assert clips, "expected film clips"
    for clip in clips:
        assert f"assets/photos/{Path(clip).stem}.jpg" in refs, f"{clip} has no poster"
    for ref in refs:
        limit = 1_000_000 if ref.endswith((".mp4", ".webm")) else 400_000
        assert (SITE / ref).stat().st_size < limit, f"{ref} is too heavy"


def test_clips_never_autoplay_without_script():
    for name in PAGES:
        for tag in re.findall(r"<video[^>]*>", _read(name)):
            assert "autoplay" not in tag and "muted" in tag and "playsinline" in tag


def test_motion_respects_reduced_motion():
    assert "prefers-reduced-motion: reduce" in _read("styles.css")


@pytest.mark.parametrize("name", PAGES)
def test_nav_and_footer_use_skolfie_logo(name):
    html_text = _read(name)
    nav = html_text.split('<header class="nav"', 1)[1].split("</header>", 1)[0]
    footer = html_text.split("<footer", 1)[1]
    for part in (nav, footer):
        assert 'src="assets/logo.svg?v=' in part and 'alt="Skolfie"' in part


def test_only_the_measured_numbers_are_on_the_site():
    for name in PAGES:
        text = re.sub(r"<[^>]+>", " ", _read(name))
        for pct in re.findall(r"\d+(?:\.\d+)?\s?%", text):
            assert pct == "99.9%", (name, pct)


def test_home_has_no_test_version_wording_or_pause_button():
    html = (SITE / "index.html").read_text(encoding="utf-8")
    assert "test version" not in html.lower()
    assert "js-motion" not in html and "Pause motion" not in html


def test_site_reads_as_finished_product():
    banned = ["early pilot", "test version", "for now", "founding-school pilot",
              "join the pilot", "re-measur", "next version", "· draft", "planned",
              "google colab", 'id="testing"', "#testing"]
    for name in PAGES:
        html = _read(name).lower()
        for word in banned:
            assert word not in html, (name, word)


def test_principles_are_light_and_icon_free():
    html = (SITE / "index.html").read_text(encoding="utf-8")
    assert "sec--dark" not in html
    start = html.index('class="prin"')
    block = html[start:html.index("</ol>", start)]
    assert "<svg" not in block and block.count('class="prin__i') == 6


def test_site_does_not_expose_model_internals():
    secret = ["deberta", "burrows", "delta", "130 measurable", "combiner", "calibrat",
              "sixty words", "fine-tuned", "predictability", "look-alike letters"]
    for name in PAGES:
        html = _read(name).lower()
        for word in secret:
            assert word not in html, (name, word)


def test_swedish_pages_exist_and_resolve():
    for name in PAGES:
        sv_name = "sv/" + name
        html = _read(sv_name)
        assert '<html lang="sv">' in html, name
        assert f'href="{_canonical_href(name)}" hreflang="en"' in html, name
        for ref in re.findall(r'(?:src|href|poster)="([^"#?]+)', html):
            if ref.startswith(("http", "mailto:", "data:")):
                continue
            assert _local_file(sv_name, ref).exists(), (name, ref)
        en = _read(name)
        assert f'href="{_canonical_href("sv/" + name)}" hreflang="sv"' in en, name


@pytest.mark.parametrize("name", PAGES)
def test_google_search_tags_use_full_urls(name):
    """Google ignores relative hreflang; each page names itself as canonical, in both languages."""
    for lang, path in (("en", name), ("sv", "sv/" + name)):
        html = (SITE / path).read_text(encoding="utf-8")
        tail = "" if name == "index.html" else name
        page_url = PUBLIC_URL + ("sv/" if lang == "sv" else "") + tail
        assert f'<link rel="canonical" href="{page_url}">' in html
        for code in ("en", "sv", "x-default"):
            m = re.search(rf'<link rel="alternate" hreflang="{code}" href="([^"]+)">', html)
            assert m and m.group(1).startswith(PUBLIC_URL), (path, code)
        assert html.count('rel="canonical"') == 1
        assert '<meta name="description"' in html and "<title>" in html


def test_sitemap_and_404():
    sitemap = (SITE / "sitemap.xml").read_text(encoding="utf-8")
    assert sitemap.count("<loc>") == 2 * len(PAGES)
    for name in PAGES:
        path = "" if name == "index.html" else name
        assert f"<loc>{PUBLIC_URL}{path}</loc>" in sitemap
        assert f"<loc>{PUBLIC_URL}sv/{path}</loc>" in sitemap
    page404 = (SITE / "404.html").read_text(encoding="utf-8")
    assert '<meta name="robots" content="noindex">' in page404
    assert '<base href="/">' in page404


def test_robots_txt_allows_crawling_and_points_at_sitemap():
    robots = (SITE / "robots.txt").read_text(encoding="utf-8")
    assert "User-agent: *" in robots
    assert "Allow: /" in robots
    assert "Disallow:" not in robots
    assert f"Sitemap: {PUBLIC_URL}sitemap.xml" in robots


def test_internal_page_links_match_canonical_urls():
    """Crawlers should only see the URLs named by canonical tags and the sitemap."""
    pages = list(PAGES) + ["sv/" + name for name in PAGES] + ["404.html"]
    for page in pages:
        html = _read(page)
        if page != "404.html":
            expected = PUBLIC_URL.rstrip("/") + _canonical_href(page)
            assert f'<link rel="canonical" href="{expected}">' in html, page
        for href in re.findall(r'<a\b[^>]*\bhref="([^"]+)"', html):
            if href.startswith(("http://", "https://", "mailto:", "#")):
                continue
            path = href.partition("#")[0]
            assert path in ("/", "/sv/") or path.endswith(".html"), (page, href)
            assert "index.html" not in path, (page, href)
            target = _local_file(page, href)
            assert target.is_file(), (page, href)
            if target.suffix == ".html":
                assert path == _canonical_href(_site_name(target)), (page, href)
            frag = href.partition("#")[2]
            if frag:
                assert frag in _page(_site_name(target)).ids, (page, href)
