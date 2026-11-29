"""Turning the generated report into a hostable page.

The failure this guards against is silent. An Artifact loads external
stylesheets from fonts.googleapis.com and nowhere else, enforced by CSP with
no console error and no visible break: the page simply renders in a
different typeface than the one the design system specifies. So the link
removal and the data-URI embedding both get tests, and no test here touches
the network.
"""
from __future__ import annotations

import base64
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from report_to_artifact import (  # noqa: E402
    build,
    drop_blocked_links,
    inline_font_faces,
    split_document,
)

FAKE_WOFF2 = b"wOF2fake-font-bytes"

FONTSHARE_CSS = """
/* Clash Display */
@font-face {
  font-family: 'Clash Display';
  src: url('//cdn.fontshare.com/wf/AAA.woff2') format('woff2'),
       url('//cdn.fontshare.com/wf/AAA.woff') format('woff'),
       url('//cdn.fontshare.com/wf/AAA.ttf') format('truetype');
  font-weight: 600;
  font-style: normal;
}
@font-face {
  font-family: 'Satoshi';
  src: url('//cdn.fontshare.com/wf/BBB.woff2') format('woff2');
  font-weight: 400;
  font-style: normal;
}
"""

DOC = """<!doctype html><html lang='en'><head><meta charset='utf-8'>
<title>Tremor Call Stress Study</title>
<link rel="preconnect" href="https://api.fontshare.com">
<link rel="stylesheet" href="https://api.fontshare.com/v2/css?f=clash-display@600">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono">
<style>body{color:red}</style></head><body><h1>Verdict</h1><p>No power.</p></body></html>"""


def _fake_fetch(url: str) -> bytes:
    if "api.fontshare.com" in url:
        return FONTSHARE_CSS.encode("utf-8")
    if url.endswith(".woff2"):
        return FAKE_WOFF2
    raise AssertionError(f"unexpected fetch of {url}")


class TestSplitDocument:
    def test_it_returns_head_and_body_contents(self):
        head, body = split_document(DOC)
        assert "<title>" in head and "<style>" in head
        assert "<h1>Verdict</h1>" in body

    def test_the_wrapper_tags_are_gone(self):
        """An Artifact supplies its own; a second copy nests documents."""
        head, body = split_document(DOC)
        for tag in ("<!doctype", "<html", "<head", "<body"):
            assert tag not in (head + body).lower()

    def test_a_document_without_a_body_fails_loudly(self):
        with pytest.raises(ValueError, match="generator changed"):
            split_document("<html><head><title>x</title></head></html>")


class TestDropBlockedLinks:
    def test_the_fontshare_links_go(self):
        out = drop_blocked_links(DOC)
        assert "fontshare" not in out

    def test_the_google_links_stay(self):
        """fonts.googleapis.com is on the Artifact allowlist, so that one
        stylesheet still works as a link and needs no embedding."""
        out = drop_blocked_links(DOC)
        assert "fonts.googleapis.com" in out

    def test_nothing_else_is_touched(self):
        out = drop_blocked_links(DOC)
        assert "<title>Tremor Call Stress Study</title>" in out
        assert "<style>body{color:red}</style>" in out
        assert "<meta charset='utf-8'>" in out


class TestInlineFontFaces:
    def test_every_face_becomes_a_data_uri(self):
        css = inline_font_faces(FONTSHARE_CSS, _fake_fetch)
        expected = base64.b64encode(FAKE_WOFF2).decode("ascii")
        assert css.count(f"data:font/woff2;base64,{expected}") == 2
        assert "cdn.fontshare.com" not in css

    def test_both_families_survive(self):
        css = inline_font_faces(FONTSHARE_CSS, _fake_fetch)
        assert "Clash Display" in css and "Satoshi" in css

    def test_only_woff2_is_embedded(self):
        """The served CSS offers woff2, woff and ttf per face; carrying all
        three triples the page for formats no current browser reaches for."""
        css = inline_font_faces(FONTSHARE_CSS, _fake_fetch)
        assert "format('woff')" not in css and "truetype" not in css

    def test_the_weight_and_style_are_preserved(self):
        css = inline_font_faces(FONTSHARE_CSS, _fake_fetch)
        assert "font-weight: 600" in css and "font-weight: 400" in css

    def test_a_response_with_no_woff2_fails_loudly(self):
        """Fontshare changing shape must not produce a page that silently
        renders in the fallback face."""
        with pytest.raises(ValueError, match="shape changed"):
            inline_font_faces("@font-face { font-family: 'X'; }", _fake_fetch)


class TestBuild:
    def test_the_page_carries_its_fonts_and_no_blocked_link(self):
        page = build(DOC, _fake_fetch)
        assert "data:font/woff2;base64," in page
        assert "fontshare" not in page
        assert "fonts.googleapis.com" in page

    def test_the_content_survives(self):
        page = build(DOC, _fake_fetch)
        assert "<h1>Verdict</h1>" in page and "No power." in page

    def test_the_title_survives_because_it_names_the_artifact(self):
        # The artifact takes its gallery name from this tag, so losing
        # it in the transform would silently rename the page.
        assert "<title>Tremor Call Stress Study</title>" in build(DOC, _fake_fetch)

    def test_the_faces_come_before_the_reports_own_styles(self):
        """Otherwise an @font-face block could win over a rule the report
        sets on the same property."""
        page = build(DOC, _fake_fetch)
        assert page.index("@font-face") < page.index("body{color:red}")
