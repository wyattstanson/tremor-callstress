"""Static assets the browser parses strictly.

An SVG referenced from a <link> or an <img> is parsed as XML, not as HTML, so
a mistake that HTML would shrug off makes the image fail to load outright and
the browser silently falls back to its default. Nothing in the TypeScript
build, the type checker or the Next.js build catches that — the file is copied
through untouched — and the only symptom is a missing favicon, which nobody
notices.

This bit once: a comment in app/icon.svg mentioned two CSS custom properties
by name, and the double hyphen that starts a custom property is a fatal error
inside an XML comment. The build passed and the icon never rendered.

The stdlib parser is used deliberately rather than defusedxml: every input is
a file committed to this repository, globbed from web/ with node_modules and
build output excluded, so there is no untrusted document and no new dependency
to justify. Point this at downloaded or user-supplied SVG and that stops being
true.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parent.parent / "web"
SKIP = {"node_modules", ".next", ".turbo"}


def _svgs() -> list[Path]:
    if not WEB.exists():
        return []
    return sorted(p for p in WEB.rglob("*.svg") if not SKIP.intersection(p.parts))


@pytest.mark.parametrize("path", _svgs(), ids=lambda p: p.name)
class TestSvgAssets:
    def test_it_parses_as_xml(self, path: Path):
        """A browser loading this through <img> or <link rel=icon> uses an XML
        parser, so anything it rejects means the image never appears."""
        try:
            ET.parse(path)
        except ET.ParseError as exc:  # pragma: no cover - the message is the point
            pytest.fail(f"{path.relative_to(WEB)} is not well-formed XML: {exc}")

    def test_it_declares_an_intrinsic_size(self, path: Path):
        """viewBox alone leaves the image with no intrinsic size, which makes
        its rendered size depend on the context that draws it."""
        root = ET.parse(path).getroot()
        assert root.get("width") and root.get("height"), "needs width and height"
        assert root.get("viewBox"), "needs a viewBox so it scales"


class TestTheIconIsWiredUp:
    """Next.js only serves /icon.svg, and only injects the <link>, when the
    file sits at app/icon.svg. A move would be silent."""

    def test_the_app_icon_is_where_next_looks_for_it(self):
        if not WEB.exists():
            pytest.skip("web/ not present in this checkout")
        assert (WEB / "app" / "icon.svg").is_file()
