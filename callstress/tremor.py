"""Tremor design tokens, transcribed from the project's design system.

Source of truth: the Tremor design system artifact, project/tokens.json.
Values are copied exactly, not approximated. If the design system changes,
re-read that file and update here; do not hand-tune values locally.

Tremor's own rules that this module encodes:

  dark first        The resting theme is a near-black terminal canvas, because
                    analysts sit in these screens while a call plays. Daylight
                    is a full second theme for sharing and print.
  the number is     Every measured quantity is set in JetBrains Mono so columns
  the hero          align and a changing digit never shifts the layout.
  one accent        A single electric cyan marks what is live or actionable.
                    Never decoration.
  stress is a       Five steps that move in LIGHTNESS as well as hue, so the
  scale             ramp survives grayscale and colour-vision differences.
  a miss shows as   signal-hit and signal-miss are given equal visual weight.
  plainly as a hit
"""
from __future__ import annotations

from dataclasses import dataclass

# --------------------------------------------------------------------------- #
# colour tokens: (dark, light)
# --------------------------------------------------------------------------- #
COLOR: dict[str, tuple[str, str]] = {
    "surface-base": ("#0a0e15", "#f5f8fb"),
    "surface-panel": ("#0f1621", "#ffffff"),
    "surface-raised": ("#162231", "#eef3f8"),
    "surface-overlay": ("#1d2c3f", "#e4ebf3"),
    "border-subtle": ("#1f2d3f", "#e1e8f0"),
    "border-strong": ("#31465f", "#bccbda"),
    "ink-hi": ("#e9f1fa", "#0d1724"),
    "ink-mid": ("#a6b7cb", "#44576d"),
    "ink-lo": ("#7d90a6", "#5a6c80"),
    "ink-inverse": ("#04151d", "#04151d"),
    "brand": ("#27d3e6", "#0b94a8"),
    "brand-text": ("#62e5f3", "#0a7f90"),
    "brand-muted": ("#0e3039", "#d4f1f6"),
    "focus": ("#62e5f3", "#0b94a8"),
    "stress-calm": ("#39bdf8", "#0c7fc0"),
    "stress-composed": ("#3ad9bf", "#0a917d"),
    "stress-elevated": ("#f6c344", "#946500"),
    "stress-strained": ("#fb8f45", "#b05212"),
    "stress-acute": ("#f4607d", "#cf2048"),
    "market-up": ("#3ad99a", "#07875a"),
    "market-down": ("#f4607d", "#cf2048"),
    "market-flat": ("#8094a9", "#5a6c80"),
    "signal-hit": ("#3ad99a", "#07875a"),
    "signal-miss": ("#f4607d", "#cf2048"),
}

SHADOW: dict[str, tuple[str, str]] = {
    "shadow-sm": ("0 1px 2px rgba(0,0,0,0.45)", "0 1px 2px rgba(15,30,50,0.08)"),
    "shadow-md": ("0 4px 16px rgba(0,0,0,0.5)", "0 4px 16px rgba(15,30,50,0.1)"),
    "shadow-lg": ("0 18px 48px rgba(0,0,0,0.58)", "0 18px 48px rgba(15,30,50,0.14)"),
    "shadow-focus": (
        "0 0 0 3px rgba(98,229,243,0.35)",
        "0 0 0 3px rgba(11,148,168,0.3)",
    ),
}

# 4px grid
SPACING: dict[str, str] = {
    "space-1": "4px",
    "space-2": "8px",
    "space-3": "12px",
    "space-4": "16px",
    "space-5": "20px",
    "space-6": "24px",
    "space-8": "32px",
    "space-10": "40px",
    "space-12": "48px",
    "space-16": "64px",
}

RADIUS: dict[str, str] = {
    "radius-xs": "4px",
    "radius-sm": "6px",
    "radius-md": "10px",
    "radius-lg": "16px",
    "radius-xl": "24px",
    "radius-pill": "999px",
}

# One sans for everything and one mono for labels and data, after Amp
# (amp.framer.media), which sets headlines and prose in PP Mori and its small
# wide-tracked labels in Chivo Mono. A single grotesk at two weights reads as
# one voice; the previous pairing of Clash Display over Satoshi read as two,
# and Clash's wide, heavy forms are what dated the page.
#
# PP MORI IS COMMERCIAL (Pangram Pangram) and is not shipped here. It leads
# the stack so that it wins the moment it is present: install it locally, or
# add licensed woff2 files and an @font-face in web/app/fonts.css. Until
# then General Sans renders — the closest freely licensed match, self-hosted
# under the ITF Free Font License.
#
# Chivo Mono (SIL OFL) is the face from the reference, self-hosted as one
# variable file. It carries every measured quantity, so columns tabulate.
#
# Inter and Geist are absent as fallbacks too: both are framework defaults,
# so they read as "nobody chose this". The fallbacks are the platform's own
# faces, so a missing file looks like the operating system rather than like
# a different website.
FAMILY = {
    "display": '"PP Mori", "General Sans", ui-sans-serif, system-ui, sans-serif',
    "sans": '"PP Mori", "General Sans", ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif',
    "mono": '"Chivo Mono", ui-monospace, SFMono-Regular, Menlo, monospace',
}

# The five-step stress ramp, in order. Lightness carries the order.
STRESS_RAMP = (
    "stress-calm",
    "stress-composed",
    "stress-elevated",
    "stress-strained",
    "stress-acute",
)
STRESS_BAND_LABELS = ("Calm", "Composed", "Elevated", "Strained", "Acute")


@dataclass(frozen=True, slots=True)
class Band:
    """One step of the stress ramp."""

    index: int
    token: str
    label: str


def band_for_percentile(pct: float) -> Band:
    """Map a 0-100 panel percentile onto the five-step ramp.

    Tremor's bands are defined on a 0-100 score. The composite this project
    produces is a cross-sectional z-score, which has no absolute 0-100 meaning,
    so we map the call's PERCENTILE WITHIN THE PANEL instead and say so on the
    page. Inventing an absolute 0-100 stress score out of a z-score would imply
    a calibration that does not exist.
    """
    i = min(4, max(0, int(pct // 20)))
    return Band(i, STRESS_RAMP[i], STRESS_BAND_LABELS[i])


def css_variables() -> str:
    """Token definitions for both themes, dark as the resting default.

    The light palette is opt-in (`data-theme="light"` on the root element)
    rather than wired to prefers-color-scheme. This is a dark-first system
    and the market terminal is dark in every theme, so following the OS
    produced a product that was half near-white page and half amber
    terminal, with the terminal reading as a hole cut in the page. It also
    put light-theme semantic colours, chosen against white, onto dark
    panels: market-up measured 4.38:1 there, under AA, which is why a green
    candle was nearly invisible.

    Nothing is lost. Setting the attribute applies the whole palette.
    """
    def block(idx: int) -> str:
        lines = [f"    --{name}: {vals[idx]};" for name, vals in COLOR.items()]
        lines += [f"    --{name}: {vals[idx]};" for name, vals in SHADOW.items()]
        return "\n".join(lines)

    statics = "\n".join(
        [f"    --{k}: {v};" for k, v in SPACING.items()]
        + [f"    --{k}: {v};" for k, v in RADIUS.items()]
        + [f"    --font-{k}: {v};" for k, v in FAMILY.items()]
    )
    return (
        ":root {\n"
        # Dark only, not "dark light": with the light palette behind an
        # attribute, advertising both would leave scrollbars and form
        # controls rendering light over dark panels.
        "    color-scheme: dark;\n"
        f"{statics}\n"
        f"{block(0)}\n"
        "}\n\n"
        ':root[data-theme="light"] {\n'
        "    color-scheme: light;\n"
        f"{block(1)}\n"
        "}\n"
    )


def matplotlib_palette(theme: str) -> dict[str, str | list[str]]:
    """Chart colours for one theme, drawn from the same tokens as the page."""
    i = 0 if theme == "dark" else 1
    return {
        "surface": COLOR["surface-panel"][i],
        "ink_hi": COLOR["ink-hi"][i],
        "ink_mid": COLOR["ink-mid"][i],
        "ink_lo": COLOR["ink-lo"][i],
        "grid": COLOR["border-subtle"][i],
        "axis": COLOR["border-strong"][i],
        "brand": COLOR["brand"][i],
        "up": COLOR["market-up"][i],
        "down": COLOR["market-down"][i],
        "flat": COLOR["market-flat"][i],
        "ramp": [COLOR[t][i] for t in STRESS_RAMP],
    }
