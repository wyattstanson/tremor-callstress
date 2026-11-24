# callstress — earnings call stress detector

Scores how stressed executives sound on an earnings call from their **voice** and
their **words**, then tests honestly whether that score predicted the stock's
next move.

The design goal is not a high score on a backtest. It is a measurement you can
defend, and a test that can return "no, it didn't predict anything" — because
with a tool like this, that is the most likely true answer, and most
implementations are built so they can't say it.

---

## The measurement idea

Raw vocal features mostly encode **who is speaking** and **what equipment they
used**. A male and a female speaker typically sit an octave apart; a phone
bridge and a studio mic produce different spectra; one webcast is 64 kbps mono
and the next is 128 kbps.

So nothing is scored on an absolute scale. Every feature is a **within-call
difference**:

```
score feature = (value during Q&A) − (value during prepared remarks)
```

Prepared remarks are read off a script. Q&A is spontaneous and adversarial.
Differencing the two cancels speaker identity, microphone and codec, and leaves
the part that is plausibly about **state**. It is the same person, same mic,
same call, minutes apart.

## The five connectors

One per external boundary, each swappable behind a `Protocol`, each lazy —
constructing one never downloads a model or opens a socket.

| # | Connector | Class | Backend | Produces |
|---|---|---|---|---|
| 1 | audio | `LocalAudioSource` | soundfile / PyAV | decoded mono 16 kHz |
| 2 | asr | `FasterWhisperEngine` | faster-whisper (CTranslate2) | transcript + **word timings** |
| 3 | acoustic | `LibrosaAcousticExtractor` | librosa | pitch, jitter, HNR, spectrum |
| 4 | text | `FinBertTextScorer` | transformers + torch | sentence-level financial tone |
| 5 | market | `YFinanceMarketData` | yfinance | daily adjusted closes |

`OpenAIWhisperEngine` is a second implementation of the ASR protocol for parity
checks (`pip install openai-whisper`). The pipeline cannot tell them apart.

Audio is decoded **once** and the same array feeds both Whisper and librosa. If
each decoded separately they could resample differently and the word timings
would no longer align with the frames the voice features came from.

### No connectors or API keys to add

Everything runs locally. yfinance needs no key, and the FinBERT and Whisper
weights are public. `HF_TOKEN` is only needed if you point `MODEL_FINBERT` at a
gated repo. **No ffmpeg binary is required** — PyAV ships with faster-whisper and
handles m4a/mp4/webm, which is why decoding is routed through it.

The one thing you must supply by hand is **the audio**, plus a metadata row per
call. See [Manifest](#manifest).

## What is measured

Features marked ✗ are computed and written to the CSVs but **not allowed to
vote**. Run `callstress priors` for the full table with per-feature rationale.

**Voice** (librosa) — pitch level and variability in semitones, jitter/shimmer
proxies, vocal effort, harmonic-to-noise proxy, spectral flatness, voiced
fraction. ✗ spectral centroid and bandwidth: too codec-sensitive to trust.

**Timing** (from Whisper word stamps) — pause rate, mean pause length, total
silence share, gap irregularity. ✗ speech rate: direction is genuinely
ambiguous, since cognitive load slows speech while arousal speeds it up.

**Language** (pure Python) — hedging, deflection phrases, negation, we/I pronoun
shift, length-corrected lexical variety. ✗ filler words and false starts: see
the limitation below.

**Tone** (FinBERT) — net tone, negative probability, classifier confidence.

## Honest limitations

These are in the code and in the generated report, not just here.

1. **Jitter and shimmer are proxies.** Real jitter is measured per glottal
   cycle, which needs a dedicated voice engine (Praat/parselmouth). We compute
   frame-to-frame perturbation at a 32 ms hop. Correlated, not the same
   quantity. Tagged as proxies everywhere they appear.

2. **Whisper erases disfluencies.** It is trained to produce clean readable
   text, so it drops most "um"s, repairs false starts and tidies stammers. A
   filler *rate* from a Whisper transcript largely measures how hard the model
   cleaned up, not how much the speaker hesitated. Excluded from the composite.
   Silent hesitation is still captured properly, from word timings.

3. **Speaker attribution is heuristic.** Whisper does not diarize, and real
   diarization (pyannote) needs a gated model. Attribution here is cue-based:
   earnings calls are formulaic and the operator announces every transition.
   That is reliable for the section split and only moderately reliable for
   naming individuals, so the pipeline falls back to scoring *management in
   aggregate* and records which method it used. A pitch-consistency check flags
   calls where the prepared and Q&A spans look like different people.

4. **Scores are relative to the panel.** Features are z-scored across the calls
   you ran, so a score means "stressed compared with these other calls", not on
   an absolute scale. Add calls and every score shifts.

5. **Stress is not the only thing that moves with bad news.** A CEO handling a
   bad quarter sounds different *and* has worse numbers to report. Separating
   "sounded stressed" from "had bad news" needs controls this project does not
   have. The placebo window is the first line of defence, not a full solution.

## Why the test is honest

**The scorer never sees returns.** Phase 1 extracts features, phase 3a scores
the panel, and only then does phase 2's market data get joined.
`assert_no_market_data()` runs on the feature frame and raises `LeakageError` if
anything return-shaped leaked in — checked *before* unknown columns are filtered
out, so the guard can actually fire. There is no code path by which a price can
influence a score.

**Weights are fixed in advance.** Each feature's direction comes from the
literature and is recorded with a one-line rationale in `FEATURE_PRIORS`.
Weights are equal within a channel and equal across channels. This is the
deliberately boring choice: with no labelled "this CEO was stressed" ground
truth, anything cleverer would have to be fitted against the thing we are trying
to predict. If the equal-weight score has no power, that is the answer.

**Day zero is explicit.** Most US calls happen after the close, so the first
session that can react is the *next* one. Treating the call date as day zero for
an after-close call measures the move that happened *before* the call — a
look-ahead bug that looks exactly like successful prediction. `timing` is
therefore a required manifest column with no default.

**Returns are abnormal, not raw.** A market model (α + β·benchmark) is fitted on
a pre-event window (default −150..−30 trading days, strictly before the event)
and subtracted, so a call on a day the whole market fell doesn't read as a
stress effect.

**There is a placebo window.** The identical test runs on the five days *before*
the call. The score cannot cause a move that already happened, so a significant
placebo result proves a confound. It is reported beside the real result.

**It refuses to overclaim.** Below `MIN_CALLS_FOR_INFERENCE` (default 30) the
verdict is `UNDERPOWERED` and p-values are labelled descriptive only. The number
of tests run is always reported, because with several windows something will
clear p<0.05 by luck.

## Install

```powershell
py -m venv "$env:USERPROFILE\.venvs\callstress"
& "$env:USERPROFILE\.venvs\callstress\Scripts\pip.exe" install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
```

```powershell
& "$env:USERPROFILE\.venvs\callstress\Scripts\pip.exe" install -e .
```

### Windows: keep the venv path short

Put the venv at a **short path** such as `%USERPROFILE%\.venvs\callstress`, not
inside a deeply nested project directory. `numba` (a librosa dependency) ships
`_typeconv.pyd` at a long relative path; past Windows' 260-character `MAX_PATH`
the DLL load fails with *"The filename or extension is too long"* and librosa
becomes unimportable. The failure can also surface as an Application Control
error from torch, which sends you chasing the wrong problem entirely.

A WSL/Linux venv avoids the limit completely:

```powershell
wsl -d Ubuntu -- bash -lc "python3 -m venv /opt/cs-venv && /opt/cs-venv/bin/pip install -e /mnt/c/path/to/project"
```

## Usage

```powershell
callstress doctor
```

```powershell
callstress priors
```

```powershell
callstress study --manifest data/calls.csv
```

`study` runs everything and writes to `out/`: `stress_scores.csv`,
`returns.csv`, `merged.csv`, `test_results.csv`, `calls_diagnostics.csv` and a
single-file `report.html`. `analyze` and `returns` run the phases separately.

## The report

`out/report.html` is a single self-contained file styled with the **Tremor**
design system, whose tokens are transcribed exactly in `callstress/tremor.py`.
Re-read the design system and update that module if the tokens change; do not
hand-tune values locally.

Tremor is dark first, with the full Daylight theme under
`prefers-color-scheme: light`. Every measured quantity is set in JetBrains Mono
so columns tabulate. The five-step stress ramp grades the voice, the market
tokens grade the price, and `signal-hit` / `signal-miss` grade whether the call
was right. The chart is rendered twice, once per theme from the same tokens, and
swapped by media query, because one image cannot be correct in both.

Two decisions worth recording:

* **Stress bands are panel percentiles, labelled as such.** Tremor's bands are
  defined on a 0-100 score; the composite is a z-score with no calibrated zero.
  Mapping percentile-within-panel is honest, inventing an absolute 0-100 score
  is not.
* **The band pill puts the colour on a dot, not on a filled background.** In the
  Daylight theme the stress tokens are dark, text-grade colours. As a small-text
  fill they miss WCAG AA: `stress-composed` (#0a917d) tops out near 3.7:1
  against a light panel however the tint is tuned, and `stress-calm` fails
  against both a dark and a white label. Tremor's own SignalPill rule ("a dot
  and a word, so the state never rests on colour alone") resolves it: the dot is
  a graphical object needing 3:1, and the label then sits at 14:1 on dark and
  16:1 on Daylight.

## Manifest

`data/calls.csv`. Required: `call_id`, `ticker`, `call_date` (YYYY-MM-DD),
`timing`. Optional: `company`, `audio_path`, `ceo_name`, `fiscal_period`,
`source_url`.

```csv
call_id,ticker,company,call_date,timing,audio_path,ceo_name
acme_q4_2025,ACME,Acme Inc,2026-02-05,after_close,data/audio/acme_q4.mp3,Jane Harper
```

`timing` is `before_open`, `after_close` or `intraday` and has **no default** —
see "Day zero is explicit" above. Get the audio from each company's investor
relations webcast replay.

## Collecting real calls

Two routes, because the audio and the text have different availability.

### Transcript route (scales, works today)

`callstress/transcript_source.py` loads a speaker-attributed transcript and uses
it **instead of** the cue-phrase heuristic in `diarize.py`. The provider supplies
the structure as data:

* `speakers` with name, role and whether they are management, analyst or
  operator. The CEO is labelled, so `identify_ceo` picks the sitting one and
  rejects an "Incoming CEO" or "Former CEO" on the same call.
* `sections` with the Q&A boundary as a timestamp.
* `paragraphs` with start and end seconds and a speaker reference.

That removes the biggest validity risk in the project. It also yields
**answer latency**, the gap between a question ending and the answer starting,
which text alone cannot give and which is a direct cognitive-load marker.

What it does not give is the waveform, so the acoustic channel is absent.
`TranscriptCall.available_channels` reports `linguistic, sentiment, timing`, and
timing is paragraph-level: speech rate and answer latency are measurable,
within-answer micro-pauses are not. On the audio path a call yields 38 feature
deltas; on the transcript path, 24.

```powershell
python scripts/run_transcript_study.py
```

### Audio route (all four channels, does not scale for free)

The same provider lists an audio URL per quarter, but fetching one returns
`{"errors":[{"message":"Missing api key"}]}`: it needs a paid Fiscal.ai key, and
the catalogue states audio must be fetched there rather than proxied. Without a
key, audio means downloading replays from each company's IR page by hand.

### Manifest and the `timing` field

`callstress/collect.py` builds the manifest from the earnings calendar and
derives `timing` from the release timestamp, which is the field that cannot be
guessed. Verified rather than assumed: pre-market reporters (JPM, KO, PG, WMT,
GS) come back at 06:00 to 08:00 Eastern and after-close reporters (AAPL, MSFT,
NVDA) at 16:00. `audit_timing_source()` re-checks that separation before you
trust a batch, and every row records `timing_source`.

## Two findings from the first real batch

Eleven real calls across AAPL, MSFT, JPM and KO. Eight were usable, and the
three that were not are the more interesting result.

**A CEO who delivers no prepared remarks has no baseline.** At JPMorgan the CFO
presents the entire statement and Jamie Dimon appears only in Q&A: 37 answers,
zero prepared paragraphs, in all three quarters. The within-call design needs
the same person in both sections, so those calls are excluded rather than
differenced against a different speaker. This is a structural property of how
some companies run their calls, not a parsing failure, and it will cost you
coverage on any real panel.

**The CEO can change between quarters.** Apple's Q3 2026 call lists Tim Cook as
CEO and John Ternus as Incoming CEO; by the Q4 call Ternus is the CEO. The
loader picks the sitting one correctly each time, but it means a per-company
time series is not necessarily one speaker, which matters if you ever add a
speaker-level baseline.

## Configuration

`.env` holds committed non-secret defaults; `.env.local` (git-ignored) overrides
them. Everything is validated at startup by `Settings.load()`, which raises
`ConfigError` on a bad value rather than failing later. See `.env.example`.

## Testing

```powershell
& "$env:USERPROFILE\.venvs\callstress\Scripts\python.exe" -m pytest -q
```

155 tests, no network and no model downloads required. They cover the parts
where a silent wrong answer is possible: event-day resolution for each call
timing, beta recovery, abnormal-return arithmetic, sign orientation of the
composite, the leakage guard, and FinBERT's label ordering.

That last one is worth naming. `ProsusAI/finbert` ships
`id2label = {0: positive, 1: negative, 2: neutral}`. Code that assumes negative
is column 0, or that sorts labels alphabetically, **inverts the entire sentiment
signal** while still producing plausible numbers. Labels are resolved by name
from the model config, and tests assert the mapping holds for a differently
ordered model too.

### Synthetic end-to-end check

```powershell
& "$env:USERPROFILE\.venvs\callstress\Scripts\python.exe" scripts/make_synthetic_calls.py
```

Builds three calls with Windows SAPI using **identical words** but different Q&A
delivery — progressively slower, higher-pitched, longer-paused. Since the text is
held constant, any separation the composite finds came from the voice.

This validates that the chain runs and responds in the right direction. It does
**not** validate that the score measures human stress: text-to-speech has no
emotional state.

## The platform

A web front end over the same code: `platform_api/` is a FastAPI service that
imports `callstress` directly, and `web/` is a Next.js app that reads it. No
model is reimplemented — Whisper, librosa, FinBERT and yfinance run through the
same connector bundle the study uses, so the platform shares one model, one
content-hash cache and one set of settings with the research. Transcribing a
call the study has already seen returns in milliseconds because it is a cache
hit, not a second inference.

One command, from the project root (after `cd web && npm install` once):

```
python scripts/run_platform.py
```

It preflights first — a missing study or a missing `npm install` both show up
as a blank page several seconds in, so they are reported as a named problem
and the command that fixes them, before anything starts. Ctrl+C stops both.

Then open http://localhost:3000. Add `--prod` to serve a built app instead of
the dev server: some embedded browsers block the hot-reload websocket and Next
then never finishes hydrating, leaving the page on its loading state. Ports
are `--api-port` and `--web-port`. A dock switches between four views: the
verdict with its caveats and the predictive test, the ranked calls, live
transcription of an uploaded recording, and a live probe of all five model
boundaries. Views are addressable by hash (`#calls`, `#live`, `#health`).

The API needs a completed study on disk; run `scripts/run_transcript_study.py`
first or `/api/panel` returns 503 and the app says so.

**Phase separation survives the move to HTTP.** `/api/panel` serves scores that
were computed blind to the market, joined to returns only for display.
`/api/market/{ticker}` is the one route that touches a price, and nothing
downstream of it scores anything. There is no route that accepts a return and
produces a score, and a test asserts no such route exists.

Design tokens are generated, not retyped: `scripts/gen_web_tokens.py` writes
`web/app/tokens.css` from `callstress/tremor.py`, so the app, the HTML report
and the study cannot drift from one another.
