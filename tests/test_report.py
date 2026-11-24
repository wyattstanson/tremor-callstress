"""Tests for the HTML report and the Tremor tokens it renders from.

The report is where this project makes its honesty claims visible, so most of
what is asserted here is structural rather than cosmetic: that the verdict and
the caveats are present and sit ABOVE the numbers, that a value the page cannot
show is shown as absent rather than as "nan", and that text flowing in from a
transcript is escaped. Colour choices are deliberately not asserted; they are
design decisions and would make these tests fight every restyle.

The other half guards the coupling between report.py and tremor.py: the chart
reads palette keys by name, so renaming a token in tremor.py breaks the report
at runtime with a KeyError and nothing else would have caught it.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest

from callstress import tremor
from callstress.config import Settings
from callstress.eventstudy import StudySummary, results_frame
from callstress.eventstudy import TestResult as _TestResult  # aliased: pytest would collect it
from callstress.report import _signed_bar, _stress_strip, write_html_report
from callstress.stress import FEATURE_PRIORS, PanelScores

# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
CAVEAT = "4 calls is below MIN_CALLS_FOR_INFERENCE=30; read nothing into these p-values"


def _result(window=(0, 1), label="0_1", *, placebo=False, n=4) -> _TestResult:
    return _TestResult(
        window=window,
        label=label,
        n=n,
        spearman_rho=-0.19,
        spearman_p=0.37,
        top_tercile_mean=-0.0155,
        bottom_tercile_mean=-0.0003,
        spread=-0.0152,
        permutation_p=0.696,
        is_placebo=placebo,
    )


def _summary(*, underpowered=True, results=None, caveats=None, n_calls=4) -> StudySummary:
    return StudySummary(
        results=[_result(), _result((-5, -1), "pre", placebo=True)] if results is None else results,
        n_calls=n_calls,
        n_tests=2,
        underpowered=underpowered,
        min_calls_required=30,
        caveats=[CAVEAT] if caveats is None else caveats,
    )


def _merged(call_ids=("aapl_q3-2026", "meta_q1-2026", "ko_q2-2026", "wmt_q1-2027")) -> pd.DataFrame:
    n = len(call_ids)
    return pd.DataFrame(
        {
            "ticker": [c.split("_")[0].upper() for c in call_ids],
            "composite": [0.85, 0.30, -0.14, -0.66][:n],
            "car_0_1": [-0.1104, -0.0528, 0.0411, -0.0851][:n],
            "car_pre": [0.0312, -0.0568, 0.0146, -0.0126][:n],
        },
        index=list(call_ids),
    )


def _panel(n_calls=4) -> PanelScores:
    scores = pd.DataFrame({"composite": [0.0] * n_calls})
    return PanelScores(
        scores=scores,
        oriented_z=pd.DataFrame(),
        coverage=pd.Series(dtype=float),
        method="equal",
        n_calls=n_calls,
        notes=["composite from 10 features across 3 channel(s)"],
    )


def _render(tmp_path: Path, *, summary=None, merged=None, results=None) -> str:
    """Write the report and hand back its HTML."""
    s = summary if summary is not None else _summary()
    m = _merged() if merged is None else merged
    r = results_frame(s) if results is None else results
    out = write_html_report(tmp_path / "sub" / "report.html", s, r, m, _panel(), Settings())
    assert out.exists()
    return out.read_text(encoding="utf-8")


# --------------------------------------------------------------------------- #
# tremor tokens
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "pct,label",
    [(0, "Calm"), (19.9, "Calm"), (20, "Composed"), (40, "Elevated"),
     (60, "Strained"), (80, "Acute"), (100, "Acute")],
)
def test_band_for_percentile_boundaries(pct, label):
    assert tremor.band_for_percentile(pct).label == label


@pytest.mark.parametrize("pct", [-50.0, -0.1, 100.1, 1e9])
def test_band_for_percentile_clamps_instead_of_raising(pct):
    """Percentile arithmetic on a one-call panel can land outside 0-100."""
    assert tremor.band_for_percentile(pct).label in tremor.STRESS_BAND_LABELS


#: Where the dark block ends and the opt-in light palette begins. The light
#: theme is behind an attribute rather than prefers-color-scheme: this is a
#: dark-first system whose market terminal is dark in every theme, and
#: following the OS put light-theme colours on dark panels.
LIGHT_SELECTOR = ':root[data-theme="light"]'


def test_css_variables_define_both_themes():
    css = tremor.css_variables()
    assert LIGHT_SELECTOR in css
    # Every token the page can reference must be defined in the resting theme.
    assert "--surface-base:" in css and "--ink-hi:" in css


def test_the_light_theme_is_opt_in_not_the_operating_system_default():
    """Wiring it back to the media query would reintroduce the bug it was
    moved for: light-theme semantic colours landing on the always-dark
    terminal, where market-up measured 4.38:1 against the panel."""
    css = tremor.css_variables()
    assert "prefers-color-scheme" not in css
    assert "color-scheme: dark;" in css


def test_the_light_block_redefines_every_colour_the_dark_one_sets():
    """A token defined only in dark keeps its dark value under the light
    palette, which is how a near-black surface ends up on a white page."""
    css = tremor.css_variables()
    dark, light = css.split(LIGHT_SELECTOR)
    colours = {f"--{name}" for name in tremor.COLOR} | {f"--{name}" for name in tremor.SHADOW}
    missing = {c for c in colours if f"{c}:" not in light}
    assert not missing, f"not overridden in the light theme: {sorted(missing)}"
    assert all(f"{c}:" in dark for c in colours)


def test_css_variables_declare_each_token_once_per_theme():
    """A duplicated token silently wins by source order; catch it here."""
    css = tremor.css_variables()
    dark = css.split(LIGHT_SELECTOR)[0]
    names = re.findall(r"^\s*(--[a-z0-9-]+):", dark, flags=re.MULTILINE)
    assert len(names) == len(set(names)), "duplicate token in the dark theme"


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_matplotlib_palette_has_every_key_the_chart_reads(theme):
    """report._scatter indexes these by name, so a rename must fail loudly."""
    palette = tremor.matplotlib_palette(theme)
    for key in ("up", "down", "flat", "surface", "axis", "ink_mid", "ink_lo", "grid"):
        assert key in palette, f"{key} missing from the {theme} palette"


def test_stress_ramp_matches_its_labels():
    assert len(tremor.STRESS_RAMP) == len(tremor.STRESS_BAND_LABELS)


# --------------------------------------------------------------------------- #
# the honesty guarantees
# --------------------------------------------------------------------------- #
def test_underpowered_verdict_is_on_the_page(tmp_path):
    page = _render(tmp_path)
    assert "UNDERPOWERED" in page
    assert "floor for inference is 30" in page


def test_every_caveat_is_rendered(tmp_path):
    extra = "stress scores are z-scored across this panel"
    page = _render(tmp_path, summary=_summary(caveats=[CAVEAT, extra]))
    assert CAVEAT in page
    assert extra in page


def test_caveats_appear_before_the_numbers(tmp_path):
    """The stated design principle: reasons not to believe it come first.

    A reader who stops after the first screen should not have met a p-value yet.
    """
    page = _render(tmp_path)
    assert page.index("Read this first") < page.index("Predictive test")
    assert page.index(CAVEAT) < page.index("Permutation p")


def test_verdict_precedes_the_caveats_and_the_tables(tmp_path):
    page = _render(tmp_path)
    assert page.index("Verdict") < page.index("Read this first")


def test_no_predictive_power_verdict_when_powered(tmp_path):
    page = _render(tmp_path, summary=_summary(underpowered=False, n_calls=40))
    assert "NO PREDICTIVE POWER DETECTED" in page
    assert "UNDERPOWERED" not in page


# --------------------------------------------------------------------------- #
# escaping
# --------------------------------------------------------------------------- #
def test_call_ids_and_tickers_are_escaped(tmp_path):
    """Call ids come from transcript metadata, so they are untrusted text."""
    merged = _merged(("<script>alert(1)</script>", "a&b_q1-2026"))
    page = _render(tmp_path, merged=merged)
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;" in page
    assert "a&amp;b" in page


def test_caveat_text_is_escaped(tmp_path):
    page = _render(tmp_path, summary=_summary(caveats=["rho < 0 & p > 0.05"]))
    assert "rho &lt; 0 &amp; p &gt; 0.05" in page


# --------------------------------------------------------------------------- #
# edge cases
# --------------------------------------------------------------------------- #
def test_empty_results_say_so_instead_of_rendering_a_table(tmp_path):
    page = _render(tmp_path, summary=_summary(results=[]), results=pd.DataFrame())
    assert "No window had enough calls to test." in page
    assert "Permutation p" not in page


def test_missing_car_renders_as_absent_not_nan(tmp_path):
    merged = _merged()
    merged.loc["ko_q2-2026", "car_0_1"] = float("nan")
    page = _render(tmp_path, merged=merged)
    # Scoped to table cells on purpose: the base64 chart payload contains the
    # letters "nan" by chance, so searching the whole page is a flaky test.
    cells = re.findall(r"<td[^>]*>(.*?)</td>", page, flags=re.DOTALL)
    assert cells, "no table cells rendered"
    assert not [c for c in cells if "nan" in c.lower()]
    assert '<td class="flat">-</td>' in page


def test_panel_without_composite_still_writes_a_page(tmp_path):
    """phase 3a can hand over a frame with no composite if scoring found nothing."""
    merged = _merged().drop(columns=["composite"])
    page = _render(tmp_path, merged=merged)
    assert "Calls, most stressed first" in page
    assert page.rstrip().endswith("</html>")


def test_too_few_points_renders_no_chart(tmp_path):
    """Under three points a scatter would imply a relationship it cannot show."""
    page = _render(tmp_path, merged=_merged(("aapl_q3-2026", "meta_q1-2026")))
    assert "Score against outcome" not in page


def test_placebo_only_panel_renders_no_chart(tmp_path):
    """car_pre is excluded from the chart: it is what the score cannot predict."""
    merged = _merged().drop(columns=["car_0_1"])
    page = _render(tmp_path, merged=merged)
    assert "Score against outcome" not in page


def test_chart_is_embedded_when_enough_points(tmp_path):
    pytest.importorskip("matplotlib")
    page = _render(tmp_path)
    assert "Score against outcome" in page
    assert "data:image/png;base64," in page
    # One chart per theme; a single image would be wrong in one of them.
    assert page.count("data:image/png;base64,") == 2


# --------------------------------------------------------------------------- #
# document shape
# --------------------------------------------------------------------------- #
def test_report_is_self_contained_and_well_formed(tmp_path):
    page = _render(tmp_path)
    assert page.startswith("<!doctype html>")
    assert page.rstrip().endswith("</html>")
    for tag in ("section", "table", "tbody", "thead", "div", "body", "html"):
        assert page.count(f"<{tag}>") + page.count(f"<{tag} ") == page.count(f"</{tag}>"), (
            f"unbalanced <{tag}>"
        )


def test_report_carries_no_script(tmp_path):
    """The page is a static artifact; nothing in it should execute."""
    page = _render(tmp_path)
    assert "<script" not in page.lower()


def test_creates_missing_parent_directories(tmp_path):
    target = tmp_path / "deep" / "nested" / "report.html"
    out = write_html_report(
        target, _summary(), results_frame(_summary()), _merged(), _panel(), Settings()
    )
    assert out == target and target.exists()


def test_every_prior_is_listed_in_one_of_the_two_tables(tmp_path):
    """A feature that votes without appearing on the page is undocumented."""
    page = _render(tmp_path)
    for prior in FEATURE_PRIORS:
        assert prior.name in page, f"{prior.name} is missing from the report"


def test_settings_provenance_is_shown(tmp_path):
    page = _render(tmp_path)
    settings = Settings()
    assert settings.benchmark in page
    assert settings.whisper_model in page
    assert settings.finbert_model in page


# --------------------------------------------------------------------------- #
# the stress distribution strip
# --------------------------------------------------------------------------- #
class TestSignedBar:
    """Bars grow from a centre line because the composite is a z-score: zero is
    the panel mean, not a calibrated "no stress"."""

    def test_zero_has_no_length_and_sits_on_the_centre(self):
        assert _signed_bar(0.0, 2.0) == (0.0, 50.0)

    def test_a_positive_value_grows_right_from_the_centre(self):
        width, offset = _signed_bar(1.0, 2.0)
        assert offset == 50.0
        assert width == pytest.approx(25.0)

    def test_a_negative_value_grows_left_and_ends_at_the_centre(self):
        width, offset = _signed_bar(-1.0, 2.0)
        assert width == pytest.approx(25.0)
        assert offset + width == pytest.approx(50.0)

    def test_the_panel_extreme_reaches_the_edge(self):
        width, offset = _signed_bar(2.0, 2.0)
        assert width == pytest.approx(50.0)
        assert offset + width == pytest.approx(100.0)

    def test_equal_magnitudes_draw_equal_length_either_side(self):
        pos, _ = _signed_bar(0.8, 1.6)
        neg, _ = _signed_bar(-0.8, 1.6)
        assert pos == pytest.approx(neg)

    def test_a_value_beyond_the_peak_is_clamped_not_overflowed(self):
        """Guards against a bar escaping its track if peak is ever stale."""
        width, offset = _signed_bar(9.0, 1.0)
        assert width == pytest.approx(50.0)
        assert 0.0 <= offset <= 100.0

    def test_a_zero_peak_does_not_divide_by_zero(self):
        assert _signed_bar(0.0, 0.0) == (0.0, 50.0)


class TestStressStrip:
    def test_one_bar_per_call(self):
        strip = _stress_strip(_merged())
        assert strip.count('class="sbar"') == len(_merged())

    def test_it_reports_the_panel_extremes(self):
        m = _merged()
        strip = _stress_strip(m)
        assert f"{m['composite'].max():+.3f}" in strip
        assert f"{m['composite'].min():+.3f}" in strip

    def test_the_centre_line_is_labelled_as_the_mean_not_as_zero_stress(self):
        """The composite has no calibrated zero; saying so is the whole point."""
        assert "panel mean = 0" in _stress_strip(_merged())

    def test_a_panel_without_a_composite_renders_nothing(self):
        m = _merged().drop(columns=["composite"])
        assert _stress_strip(m) == ""

    def test_a_single_call_renders_nothing(self):
        """One bar is not a distribution."""
        assert _stress_strip(_merged().head(1)) == ""

    def test_call_ids_in_the_tooltips_are_escaped(self):
        m = _merged()
        m.index = ["<img src=x>"] + list(m.index[1:])
        assert "<img src=x>" not in _stress_strip(m)

    def test_the_strip_is_described_for_screen_readers(self):
        assert 'role="img"' in _stress_strip(_merged())
        assert "aria-label=" in _stress_strip(_merged())


class TestInlineMagnitude:
    def test_each_scored_call_gets_a_bar_in_the_stress_column(self, tmp_path):
        page = _render(tmp_path)
        assert page.count('class="zbar"') == len(_merged())

    def test_the_bar_is_hidden_from_screen_readers(self, tmp_path):
        """The number beside it already says it; the bar would be noise."""
        page = _render(tmp_path)
        assert 'class="zbar" aria-hidden="true"' in page

    def test_the_strip_appears_before_the_table_it_summarises(self, tmp_path):
        page = _render(tmp_path)
        assert page.index('class="schart"') < page.index('class="zbar"')
