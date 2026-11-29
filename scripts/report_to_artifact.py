"""Turn out_real/report.html into a page an Artifact can host.

Two things stand between the generated report and a published page.

THE DOCUMENT WRAPPER. The report is a standalone HTML document. An Artifact
supplies its own doctype, html, head and body, so the published file has to
be the contents of those, not another copy of them.

THE FONT HOST. Artifacts load external stylesheets from fonts.googleapis.com
and nowhere else, enforced by CSP with no visible error. IBM Plex Mono comes
from Google and survives; Clash Display and Satoshi come from Fontshare and
would silently fall back to the system sans. Their woff2 files are small
enough to carry inline, so this fetches them once and embeds them as data
URIs. The typography is the point of those two faces; losing them quietly is
the failure mode this exists to prevent.

Run after regenerating the report:

    python scripts/report_to_artifact.py
"""
from __future__ import annotations

import base64
import re
import urllib.request
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "out_real" / "report.html"
TARGET = ROOT / "out_real" / "report_artifact.html"

#: The faces and weights the report actually sets. Asking for more would
#: embed kilobytes nothing renders.
FONTSHARE_CSS = (
    "https://api.fontshare.com/v2/css"
    "?f%5B%5D=clash-display@600,700&f%5B%5D=satoshi@400,500,700&display=swap"
)

#: Hosts an Artifact will load a stylesheet from. Everything else is blocked
#: silently, so a link to one is worse than no link at all.
ALLOWED_STYLE_HOSTS = ("fonts.googleapis.com",)

Fetcher = Callable[[str], bytes]


def fetch(url: str) -> bytes:
    """Plain GET. Separate so tests can pass a fake and stay offline."""
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310
        return response.read()


def split_document(html: str) -> tuple[str, str]:
    """(head contents, body contents) from a standalone HTML document.

    Deliberately not a parser: the input is one file from one generator in
    this repository, and a regex that fails loudly on an unexpected shape is
    better here than a dependency that silently repairs it.
    """
    head = re.search(r"<head[^>]*>(.*?)</head>", html, re.DOTALL | re.IGNORECASE)
    body = re.search(r"<body[^>]*>(.*?)</body>", html, re.DOTALL | re.IGNORECASE)
    if head is None or body is None:
        raise ValueError("report.html has no <head> or no <body>; has the generator changed?")
    return head.group(1), body.group(1)


def drop_blocked_links(head: str) -> str:
    """Remove stylesheet and preconnect links an Artifact cannot load.

    A blocked link is not harmless: it leaves the page looking as though the
    font should have arrived, and the only symptom is the wrong typeface.
    """
    def keep(tag: str) -> bool:
        if "stylesheet" not in tag and "preconnect" not in tag:
            return True
        return any(host in tag for host in ALLOWED_STYLE_HOSTS)

    return re.sub(r"<link\b[^>]*>", lambda m: m.group(0) if keep(m.group(0)) else "", head)


def inline_font_faces(css: str, get: Fetcher) -> str:
    """Rewrite a Fontshare stylesheet so every woff2 is a data URI.

    Only woff2 is kept. The served CSS lists woff2, woff and ttf for each
    face; embedding all three would triple the page for formats no current
    browser would reach for.
    """
    faces: list[str] = []
    for block in re.findall(r"@font-face\s*\{.*?\}", css, re.DOTALL):
        url = re.search(r"url\('(//[^']+\.woff2)'\)", block)
        if url is None:
            continue
        payload = base64.b64encode(get(f"https:{url.group(1)}")).decode("ascii")
        src = f"url(data:font/woff2;base64,{payload}) format('woff2')"
        faces.append(re.sub(r"src:[^;]+;", f"src: {src};", block, count=1, flags=re.DOTALL))
    if not faces:
        raise ValueError("no woff2 @font-face found; the Fontshare response shape changed")
    return "\n".join(faces)


def build(report_html: str, get: Fetcher = fetch) -> str:
    """The artifact-ready page: title, inlined faces, styles, body."""
    head, body = split_document(report_html)
    head = drop_blocked_links(head)
    fonts = inline_font_faces(get(FONTSHARE_CSS).decode("utf-8"), get)
    # Faces first, then the report's own styles. Cascade order does not
    # actually decide this — @font-face registers a resource rather than
    # competing with a rule — but declaring a font above the stylesheet that
    # asks for it is the order a reader expects, and the first draft here
    # appended it while this comment claimed the opposite.
    return f"<style>\n{fonts}\n</style>\n{head.strip()}\n{body.strip()}\n"


def main() -> int:
    if not SOURCE.exists():
        print(f"no report at {SOURCE}; run scripts/run_transcript_study.py first")
        return 1
    TARGET.write_text(build(SOURCE.read_text(encoding="utf-8")), encoding="utf-8")
    print(f"wrote {TARGET.relative_to(ROOT)} ({TARGET.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
