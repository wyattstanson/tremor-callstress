# Handoff: platform is live, study is a reported null

The web platform is built and committed. `platform_api/` (FastAPI) imports
`callstress` directly, so Whisper, librosa, FinBERT and yfinance run for real;
`web/` is Next.js 16 + React 19 with a macOS dock and five views (verdict,
calls, live transcription, market, stack health). Verified end to end: a real
183s recording returns 403 words with timings, and all five connectors probe
green. 449 Python tests, 12 TypeScript tests.

Last three commits: `15f318a` platform, `10cc522` market view, `6d69914`
report calls section. Branch `main`, nothing uncommitted, nothing pushed (the
repo has no remote).

**Run it** — two terminals from the project root:
`python -m uvicorn platform_api.api:app --port 8000`
then `cd web && npm run dev`, open http://localhost:3000.

**Next action.** The audio ingest designed in `ENGINE.md` is still the open
build task, and it is gated on one unknown that must be checked first: call
`events/ir-events` for one ticker via `alexandria_library_read`, take a single
`role: "audio"` URL, and fetch it by hand to see whether it needs a key,
expires, or redirects. That answer decides how much of the fetcher exists. Do
not build before checking. Costs Firecrawl credits.

**One unexplained failure, worth watching.** A single full-suite run on
2026-11-24 produced 4 failures in `tests/test_language.py`
`TestFinBertLabelOrdering` and took 100s instead of ~29s. Three full runs
since: 449 pass. Two hypotheses were tested and both disproven — a cache-key
collision in `.cache/test-finbert` (those tests write zero cache entries) and
contention with the API server (it was running during the passing runs too).
Unreproduced and unexplained; if it recurs, capture the full traceback before
re-running, because a clean rerun destroys the evidence.

**Open questions.** Gate A stays unapproved (32 calls clears the correlation
floor, nowhere near the 200-400 a fitted model needs) — the user's call.
Minor and unresolved: `out_synthetic/` is untracked and not in `.gitignore`
unlike `out/`; `extract_roster` misparses the synthetic handoff line into a
junk roster entry "Chief Executive Officer" (harmless today, 0 spans captured,
CEO still resolves by full name); and `pipeline.py:348` has a latent
`sorted()` over a set that can hold `None`, never yet fired.

**Autostart:** yes
