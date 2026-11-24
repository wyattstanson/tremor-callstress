"""Platform service and HTTP surface.

The property these tests exist to defend is the one the whole project rests
on: the score is computed blind to the market. Moving the study behind an API
creates a new way to break that - a route that takes a return and hands back a
score - so there are tests here asserting no such route exists and that the
panel's returns arrive alongside the scores rather than inside them.

Nothing here loads Whisper. `service.transcribe` is covered by asserting it
refuses a missing file and by the connector tests in test_asr.py; running a
real model in a unit test would trade minutes for nothing.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from platform_api import service


# --------------------------------------------------------------------------- #
# fixtures: a miniature completed study on disk
# --------------------------------------------------------------------------- #
def _write_study(root: Path, *, n: int = 4, with_summary: bool = True) -> Path:
    out = root / "out"
    out.mkdir(parents=True, exist_ok=True)

    merged = pd.DataFrame(
        {
            "composite": [0.9, 0.2, -0.3, -0.8][:n],
            "ch_timing": [0.5, 0.1, -0.2, -0.4][:n],
            "ch_linguistic": [0.4, 0.3, -0.1, -0.9][:n],
            "n_features_used": [10, 10, 10, 10][:n],
            "ticker": ["AAA", "BBB", "AAA", "CCC"][:n],
            "call_date": ["2026-01-05", "2026-02-05", "2026-03-05", "2026-04-05"][:n],
            "event_day": ["2026-01-06", "2026-02-05", "2026-03-06", "2026-04-05"][:n],
            "timing": ["after_close", "before_open", "after_close", "before_open"][:n],
            "car_0_1": [0.01, -0.02, 0.005, None][:n],
            "car_pre": [0.001, 0.002, -0.001, 0.0][:n],
        },
        index=[f"call_{i}" for i in range(n)],
    )
    merged.index.name = "call_id"
    merged.to_csv(out / "merged.csv")

    pd.DataFrame(
        [
            {"label": "0_1", "n": n, "spearman_rho": -0.04, "spearman_p": 0.84,
             "top_tercile_car": -0.02, "bottom_tercile_car": -0.01, "spread": -0.01,
             "permutation_p": 0.55},
            {"label": "pre (placebo)", "n": n, "spearman_rho": -0.05, "spearman_p": 0.78,
             "top_tercile_car": -0.007, "bottom_tercile_car": -0.005, "spread": -0.001,
             "permutation_p": 0.92},
        ],
        index=["car_0_1", "car_pre"],
    ).to_csv(out / "test_results.csv")

    pd.DataFrame(
        {
            "ticker": ["AAA", "DDD"],
            "ceo": ["Real Person", "Other Person"],
            "usable": [True, False],
        },
        index=["call_0", "call_x"],
    ).to_csv(out / "calls_diagnostics.csv")

    if with_summary:
        (out / "summary.json").write_text(
            json.dumps(
                {
                    "verdict": "NO PREDICTIVE POWER DETECTED across 1 window(s). "
                    "The stress score did not rank returns better than chance.",
                    "caveats": ["only 4 calls", "no multiple-comparison correction"],
                    "n_calls": n,
                    "n_tests": 2,
                    "min_calls_required": 30,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return out


@pytest.fixture
def study(tmp_path: Path) -> Path:
    return _write_study(tmp_path)


# --------------------------------------------------------------------------- #
# the verdict
# --------------------------------------------------------------------------- #
class TestSplitVerdict:
    def test_the_finding_and_its_meaning_are_separated(self):
        head, tail = service.split_verdict("NO POWER across 3 windows. It did not rank.")
        assert head == "NO POWER across 3 windows."
        assert tail == "It did not rank."

    def test_a_one_sentence_verdict_keeps_everything_in_the_headline(self):
        head, tail = service.split_verdict("UNDERPOWERED at 12 calls")
        assert head == "UNDERPOWERED at 12 calls"
        assert tail == ""

    def test_nothing_is_dropped(self):
        """A truncated verdict is the one unforgivable edit on a results page."""
        verdict = "A finding. Some meaning. A third clause."
        head, tail = service.split_verdict(verdict)
        assert head + " " + tail == verdict


class TestReconstructedVerdict:
    """The fallback must never be able to invent a finding."""

    def test_below_the_floor_it_says_underpowered(self, tmp_path):
        out = _write_study(tmp_path, with_summary=False)
        assert service.load_panel(out).verdict.startswith("UNDERPOWERED")

    def test_it_prefers_the_recorded_verdict_when_one_exists(self, study):
        panel = service.load_panel(study)
        assert panel.verdict.startswith("NO PREDICTIVE POWER DETECTED")
        assert panel.caveats == ["only 4 calls", "no multiple-comparison correction"]

    def test_a_reconstruction_carries_no_caveats_and_says_nothing_stronger(self, tmp_path):
        out = _write_study(tmp_path, with_summary=False)
        panel = service.load_panel(out)
        assert panel.caveats == []
        assert "detected" not in panel.verdict.lower() or "no predictive" in panel.verdict.lower()


# --------------------------------------------------------------------------- #
# the panel
# --------------------------------------------------------------------------- #
class TestPanel:
    def test_rows_are_ranked_most_stressed_first(self, study):
        comps = [r.composite for r in service.load_panel(study).rows]
        assert comps == sorted(comps, reverse=True)

    def test_every_row_carries_its_band(self, study):
        for row in service.load_panel(study).rows:
            assert row.band_key in {"calm", "composed", "elevated", "strained", "acute"}
            assert row.band_label

    def test_the_floor_is_reported_not_assumed(self, study):
        panel = service.load_panel(study)
        assert panel.min_calls_required == 30
        assert panel.cleared_floor is False  # 4 calls

    def test_companies_are_counted_distinctly(self, study):
        """Three tickers over four calls: repeated quarters are not independent."""
        assert service.load_panel(study).n_companies == 3

    def test_a_missing_return_stays_null_rather_than_zero(self, study):
        """Zero is a real return. None is the absence of one."""
        rows = {r.call_id: r for r in service.load_panel(study).rows}
        assert rows["call_3"].returns["car_0_1"] is None

    def test_the_placebo_window_is_flagged_not_inferred_by_the_client(self, study):
        windows = {w.label: w for w in service.load_panel(study).windows}
        assert windows["pre (placebo)"].is_placebo is True
        assert windows["0_1"].is_placebo is False

    def test_significance_is_judged_on_the_permutation_p(self, study):
        """The permutation p makes no distributional assumption; it is the
        honest one and the one the study reports."""
        w = next(w for w in service.load_panel(study).windows if w.label == "0_1")
        assert w.significant is (w.permutation_p < 0.05)

    def test_excluded_calls_are_surfaced_with_a_reason(self, study):
        excluded = service.load_panel(study).excluded
        assert [e["call_id"] for e in excluded] == ["call_x"]
        assert "no within-call baseline" in excluded[0]["reason"]

    def test_a_missing_study_is_a_clear_error_not_an_empty_page(self, tmp_path):
        with pytest.raises(service.PanelUnavailable) as exc:
            service.load_panel(tmp_path / "nothing")
        assert "run_transcript_study" in str(exc.value)

    def test_the_snapshot_serialises(self, study):
        payload = service.load_panel(study).as_dict()
        assert json.loads(json.dumps(payload))["n_calls"] == 4


class TestMarketSeparation:
    """Scores are computed blind to the market. Serving them over HTTP must not
    create a path by which a return reaches a score."""

    def test_returns_sit_beside_the_score_never_inside_it(self, study):
        for row in service.load_panel(study).rows:
            assert not any(k.startswith("car_") for k in row.channels)
            assert "composite" not in row.returns

    def test_channels_carry_only_scored_channels(self, study):
        for row in service.load_panel(study).rows:
            assert all(k.startswith("ch_") for k in row.channels)


class TestTranscribe:
    def test_a_missing_file_is_refused_before_any_model_loads(self, tmp_path):
        from callstress.config import Settings

        with pytest.raises(FileNotFoundError):
            service.transcribe(tmp_path / "nope.wav", Settings())


# --------------------------------------------------------------------------- #
# HTTP surface
# --------------------------------------------------------------------------- #
@pytest.fixture
def client(study, monkeypatch):
    from fastapi.testclient import TestClient

    from platform_api import api

    monkeypatch.setattr(api, "OUT_DIR", study)
    return TestClient(api.app)


class TestRoutes:
    def test_panel_is_served(self, client):
        r = client.get("/api/panel")
        assert r.status_code == 200
        assert r.json()["n_calls"] == 4

    def test_one_call_is_served_with_its_panel_context(self, client):
        r = client.get("/api/calls/call_0")
        assert r.status_code == 200
        assert r.json()["call"]["call_id"] == "call_0"
        assert "verdict" in r.json()["panel"]

    def test_an_unknown_call_is_a_404(self, client):
        assert client.get("/api/calls/not_a_call").status_code == 404

    def test_a_missing_study_is_a_503_not_a_crash(self, client, monkeypatch, tmp_path):
        from platform_api import api

        monkeypatch.setattr(api, "OUT_DIR", tmp_path / "empty")
        assert client.get("/api/panel").status_code == 503

    def test_an_upload_with_the_wrong_type_is_refused(self, client):
        r = client.post("/api/transcribe", files={"file": ("notes.txt", b"hello", "text/plain")})
        assert r.status_code == 415
        assert "unsupported audio type" in r.json()["detail"]

    def test_an_empty_upload_is_refused(self, client):
        r = client.post("/api/transcribe", files={"file": ("call.wav", b"", "audio/wav")})
        assert r.status_code == 400

    def test_there_is_no_route_that_turns_a_return_into_a_score(self, client):
        """The structural guarantee, asserted rather than trusted."""
        paths = {r.path for r in client.app.routes}  # type: ignore[attr-defined]
        scoring = {p for p in paths if "score" in p.lower()}
        assert scoring == set(), f"unexpected scoring route(s): {scoring}"

    def test_cors_is_not_open_to_every_origin(self, client):
        from platform_api import api

        assert "*" not in api.ALLOWED_ORIGINS


class TestEventDay:
    """The chart marks the day the market could first react, not the call date."""

    def test_an_after_close_call_reports_the_next_session(self, study):
        rows = {r.call_id: r for r in service.load_panel(study).rows}
        assert rows["call_0"].timing == "after_close"
        assert rows["call_0"].call_date == "2026-01-05"
        assert rows["call_0"].event_day == "2026-01-06"

    def test_a_before_open_call_reacts_the_same_day(self, study):
        rows = {r.call_id: r for r in service.load_panel(study).rows}
        assert rows["call_1"].timing == "before_open"
        assert rows["call_1"].event_day == rows["call_1"].call_date

    def test_a_panel_without_an_event_day_falls_back_to_the_call_date(self, tmp_path):
        """Older runs predate the column; the marker should still land somewhere
        defensible rather than on an empty string."""
        import pandas as pd

        out = _write_study(tmp_path)
        merged = pd.read_csv(out / "merged.csv", index_col=0).drop(columns=["event_day"])
        merged.to_csv(out / "merged.csv")
        row = service.load_panel(out).rows[0]
        assert row.event_day == row.call_date
