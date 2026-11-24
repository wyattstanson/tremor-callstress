# The engine

How audio and transcripts become a stress score, and where the boundaries are.

This document covers the *engine*: the five connectors, the contracts between
them, and what stops the audio path running on real calls.
`ml_pipeline/PIPELINE.md` covers the *study* — the gates, the panel, and what
the numbers currently say.

## The hard rule, restated

The stress score is computed with **no access to market data**.
`stress.assert_no_market_data` raises if a return-shaped column reaches the
feature frame. Phase 1 extracts features, phase 3a scores the panel, and only
then are returns joined. Nothing in this document weakens that, and the audio
work described below touches no price series at all.

## Five connectors, one boundary each

```
AudioSource        path                 ->  decoded mono AudioClip
AsrEngine          AudioClip            ->  Transcript (words + timings)
AcousticExtractor  AudioClip + spans    ->  FeatureBlock (voice features)
TextScorer         utterances           ->  FeatureBlock (FinBERT tone)
MarketData         ticker + dates       ->  price series
```

Each is a `Protocol` in `connectors/base.py`, so an implementation can be
swapped without the pipeline noticing and tests can inject fakes instead of
downloading a 500 MB model. Two invariants hold for every connector:

- **Construction is free.** Building one never downloads a model or opens a
  socket. That happens on first real use, which keeps `callstress doctor` fast
  and imports side-effect free.
- **Expensive results are cached by content hash plus parameters.** Change the
  model or a parameter and the key changes, so a stale result can never be
  silently reused. Writes go to `.tmp` and are renamed, so an interrupted run
  leaves no half file.

### Status

| Connector | Implementation | State |
|---|---|---|
| `AudioSource` | `LocalAudioSource` | works, **local files only** |
| `AsrEngine` | `FasterWhisperEngine` (default), `OpenAIWhisperEngine` | working and verified |
| `AcousticExtractor` | `LibrosaAcousticExtractor` | working and verified |
| `TextScorer` | `FinBertTextScorer` | working |
| `MarketData` | `YFinanceMarketData` | working |

Whisper is integrated and has actually run: `.cache/callstress/transcripts`
holds nine real transcripts from `faster-whisper/base` with word-level timings
and per-word confidence, produced from the synthetic calls in `data/audio/`.

Word timestamps are **not optional**. The pause structure, speech rate and
answer-latency features are all derived from gaps between words, so a
transcript without timings is useless here. Both ASR engines request them and
`FasterWhisperEngine` raises if none come back.

The shared pitch reference is verified end to end: a section built at 120 Hz
and one at 170 Hz, differenced against the baseline's median, measure 6.0
semitones against an arithmetic expectation of 6.03.

## Two input paths, and why they are not interchangeable

| | transcript path | audio path |
|---|---|---|
| channels | 3 (linguistic, sentiment, timing) | 4 (adds acoustic) |
| feature deltas | 24 | 40 |
| speaker attribution | **named in the source** | inferred by `diarize.py` |
| timing resolution | paragraph-level | word-level |
| text provenance | publisher transcript | Whisper output |
| cost | 30 credits/call | audio fetch + CPU minutes |

The audio path adds the acoustic channel — the only channel that measures the
voice rather than the words — and sharpens timing to word level. It pays for
that with an attribution risk the transcript path does not have, and the risk
is larger than first stated. See "Blockers" below.

Both paths compute a **within-call** difference: every feature is (value during
Q&A) minus (value during prepared remarks), for the same speaker. Prepared
remarks are scripted and Q&A is spontaneous, so differencing cancels speaker
identity, microphone and codec. A call where the CEO delivers no prepared
remarks cannot be scored at all, on either path.

## The gap: nothing can fetch audio

`AudioSource` has exactly one implementation and it requires a file already on
disk. So `audio_path` has to be filled in by hand, and the audio path can only
run on the six synthetic fixtures. The acoustic channel cannot reach a real
earnings call.

### What the catalogue actually offers

Alexandria's `fiscal-ai` provider has a capability that solves the discovery
half, and it is not the one the project already uses. `events/ir-events`
returns one row per *resource* attached to an earnings event:

- `role` — one of `transcript`, **`audio`**, `interim_report`, `annual_report`,
  `slide_deck`, `press release`
- `resourceType` — document, transcript, or audio recording
- `url` — *"Fiscal.ai's URL for the resource. Documents and audio must be
  fetched there rather than through this catalogue."*
- `eventDate`, `fiscalYear`, `fiscalQuarter`, `resourceId`

So the audio URL is discoverable, and the audio bytes are then an ordinary
HTTPS GET rather than a catalogue call.

### Design

The constraint that shapes this: **MCP capabilities are callable by the agent,
not by the Python process.** The transcript path already solved that with an
agent-fetches / script-ingests split (`split_transcript_batch.py`), and the
audio path mirrors it rather than inventing a second pattern.

```
A. agent   events/ir-events via alexandria_library_read  -> response file
B. script  scripts/ingest_ir_events.py <file>            -> data/audio_index.csv
C. script  scripts/fetch_audio.py                        -> data/audio/{call_id}.mp3 + sidecar
D. (unchanged) LocalAudioSource -> Whisper -> librosa -> scorer
```

**A** is billed and happens once per *company*, not once per call — one
`ir-events` call lists every quarter's resources.

**B** keeps credit-spending separate from parsing, so a parser bug never costs
credits to re-run. It selects `role == "audio"` rows, groups on
`(fiscalYear, fiscalQuarter)` as the contract instructs, and writes
`call_id, ticker, event_date, fiscal_period, url, resource_id`.

**C is a script, not a connector.** An earlier draft of this document put the
download inside `AudioSource.load()` so that `pipeline.analyze_call` would need
no edit. That was wrong, for reasons that survived checking:

- `collect.py:225` already writes `audio_path` as `data/audio/{call_id}.mp3`,
  and `collect.audio_status` tests it with `Path(p).exists()`. A URL in that
  column makes every row read "missing". The fetch-script shape fits the
  convention the project already has.
- A failed download inside phase 1 vanishes. `cli.analyze` wraps each call in
  `try/except`, prints "failed", and appends nothing, so
  `calls_diagnostics.csv` has no row for it. The loss would not be random
  either: rate limits hit the tail of a date-sorted manifest, so **the panel
  would be selected by which downloads failed.** (Expiry was the other worry
  here; the URLs turned out not to expire — see "The unknown, now settled".)
- `AudioDecodeError` means "could not be decoded". A 401, 429 or timeout is a
  different failure with a different remedy and needs its own error type.
- Whisper takes minutes per call, so a run is hours long. Fetching first keeps
  a transport failure from surfacing hours into an analysis run.
- Separating fetch from analysis is what lets the manifest show total download
  size *before* anything downloads.

So `LocalAudioSource` stays local-only and `analyze_call` stays untouched —
which is the "no pipeline edit" payoff actually delivered, rather than claimed.

### What the fetcher must validate

A download that half-works is more dangerous here than one that fails, because
a truncated file still decodes and still produces a score:

- **Magic bytes and `Content-Type`** before the atomic rename. A login page or
  HTML error saved as `.mp3` currently surfaces as
  `AudioDecodeError("PyAV could not decode ...")`, which misdiagnoses it as a
  corrupt file — and an existence-checked cache then reuses it forever. Never
  rename a failed download into place.
- **Bytes written against `Content-Length`.** `LocalAudioSource` has no
  duration or size check anywhere.
- **Duration against the same event's transcript.** The transcript is in the
  same catalogue and carries a duration; reject a mismatch beyond ~10%. This is
  the only cheap check that catches a truncated file whose Q&A cue was cut off.
- **An explicit connect and read timeout**, and `Retry-After` honoured on 429.
  No timeout means one slow dependency holds the run open indefinitely.
- **A sidecar `audio_fetch.json` per call**: requested URL, HTTP status,
  `Content-Type`, bytes, `sha256`, decoded duration, timestamp. The sha is the
  real identity — the URL is only a transport key — and pinning it on first
  fetch turns a vendor re-encode into a loud diff instead of a silent swap.
- Key the cache on `resource_id` or `call_id` rather than the raw URL. The
  URLs turned out to be stable and unsigned, so this is now insurance rather
  than a necessity, but it costs nothing and survives a vendor changing shape.
- `data/audio_index.csv` holds only unsigned, deterministic URLs, so it is not
  a credential and may be committed. The API key never goes near it; it lives
  in `.env.local`.

## Three defects, found and fixed (2026-11-22)

These were found by adversarial review of this design, confirmed by reading the
code, and then closed. None was caused by the fetch work; all three were latent
and would only have become harmful once real audio reached the panel. Each fix
is covered by tests that were confirmed to fail when the defect is
reintroduced.

**None of them changed a published number.** The transcript path never used the
affected code, every section split in the panel was already high-confidence,
and the panel was already single-source. The study was re-run after the fixes
and every figure is identical.

### 1. The audio path's baseline was not one speaker — FIXED

`select_spans` applied its speaker filter **inside** `if section ==
Section.QA`. For `Section.PREPARED` it returned every utterance in the section,
and prepared utterances carry no speaker at all, because `attribute_turns`
only ever labelled Q&A.

So the baseline was everything before the Q&A cue — operator boilerplate, IR,
the CFO and the CEO together — while the Q&A side was CEO-only. That is not
"(Q&A) minus (prepared) for the same speaker"; it is a difference across two
speaker populations, the exact contamination the within-call design exists to
prevent. It also defeated the exclusion the transcript path relies on: at JPM,
NVDA, PEP and PG the CFO presents and the CEO only answers, and the audio path
would have differenced a CFO's script against a CEO's answers and reported a
score.

The fix is `diarize.attribute_prepared`, plus applying the filter to both
sections. Prepared remarks have an announced structure — the operator reads
boilerplate, hands to an executive **by name**, who reads until the next
handoff — so each handoff cue names who speaks next, and the cue itself belongs
to whoever is finishing.

The hard part is not finding handoffs but refusing to find them where none
exist. Real prepared remarks in `data/transcripts/` are dense with near-misses:
"turn to the results for the quarter", "Turning to Services", "turn to stores",
"turn to the high teens in Q4". Two requirements separate a handoff from a topic
change: an explicit object ("the call", "it", "the floor") or the word "over",
**and** a name that is actually on this call's roster. An unresolvable name
means no handoff rather than a guessed one.

Where no handoff can be resolved the prepared section keeps the operator, so
`select_spans` returns no baseline and the call is excluded with a warning.
That is the intended outcome: an unattributable baseline is not a baseline.
`speaker is None` is excluded just as firmly, so the invariant does not depend
on `attribute_prepared` having been called first.

`pitch_consistency_warning` was never a sufficient guard for this: it fires
only above 4 semitones, two male executives often sit inside that, it compared
against a mixed-speaker median, and it only appended a string.

### 2. A guessed section boundary counted as usable — FIXED

`CallResult.usable` ignored both `warnings` and `split.confidence`. When no
operator cue matches, `find_section_split` falls back to a positional guess at
40% of the call with `confidence="low"` — and the call was still scored on a
boundary nobody located. `usable` now also requires
`split.confidence == "high"`, so such a call is reported with its warning
instead of scored. Truncated audio would have made this common rather than rare.

### 3. Nothing recorded which path produced a call — FIXED

There was no `input_path` on `CallResult`, none in `results_to_frame`, and
`score_panel` had no notion of provenance. That matters because of how the
panel is scored:

- `min_feature_coverage = 0.5` is computed across the **whole** panel
  (`raw.notna().mean(axis=0)`). With 24 transcript calls and 8 audio calls the
  acoustic features sit at 25% coverage and are silently dropped with a note —
  the audio path's entire advantage gone. At 24 + 32 they reach 57% and are
  kept. **What the composite contains flips with the mix ratio.**
- Channels are averaged over the channels present, so a transcript call is a
  3-channel mean and an audio call a 4-channel mean. The composites are not the
  same quantity.
- Shared features are z-scored over the pooled population, so a source-level
  mean shift (Whisper versus a publisher's transcript) becomes a between-call
  offset in the composite.
- The 32 audio calls would mostly be the *same events* as transcripts already
  in the panel, counting one event twice — on a panel that already worries that
  repeated quarters of one company are not independent.

### The rule this implies, now enforced

**Audio and transcript calls must never be pooled and z-scored together.** This
is the same standard the project already applied when it rejected Motley Fool:
mixing two sources inside one panel measures the sources. The transcript panel
stays the pre-registered primary result; audio is a separate panel with its own
verdict.

`stress.assert_single_provenance` makes this a checked invariant in the spirit
of `assert_no_market_data` rather than a convention. `CallResult.input_path` is
a required field — there is no default, so every construction site has to
declare it — it reaches `calls_diagnostics.csv`, and `score_panel` raises
`MixedProvenanceError` on a mixed panel. A call with no recorded path is also
refused, because silence is not evidence of a single source. `allow_mixed=True`
exists for a deliberately labelled sensitivity analysis and stamps
"MIXED PROVENANCE … Not a primary result" into the panel notes.

Verified against the live panel rather than a fixture: the real 24-call
transcript panel scores clean, and relabelling a single call as audio raises
`this panel mixes input paths {'audio': 1, 'transcript': 23}`.

The honest use of the overlap is not extra rows but a **measurement-validity
test**: where a call exists on both paths, correlate the shared features'
deltas across paths. If the audio path cannot reproduce the transcript path's
deltas on the same call, that is a finding about attribution and ASR error, and
it is the strongest available evidence about whether the two paths measure the
same thing.

## What this does not fix

- **Not a credits fix.** This changes what credits buy, not how many there are.
  `ir-events` is one call per company rather than per call, which is cheaper per
  quarter covered, but the audio path then spends hours of local CPU.
- **Not a sample-size fix.** Transcript usability was 24 of 31 (77%). Thirty-two
  audio calls at a similar rate gives roughly 25 usable — still under
  `min_calls_for_inference = 30`. Pooling would "fix" that by manufacturing n,
  which is the precise reason provenance needs a hard guard rather than a note.
## The unknown, now settled (2026-11-24)

`events/ir-events` was called for AAPL (NASDAQ, 30 credits, 12 rows) and one
audio URL was fetched by hand. Both halves of the answer matter, and they
point in opposite directions.

**The URLs are simple.** They are deterministic API endpoints built from the
company key and the resource id, not signed CDN links:

```
https://api.fiscal.ai/v1/company/ir-events/audio/q3-2026?companyKey=NASDAQ_AAPL
```

No token, no expiry parameter, and a plain GET returns `400` with **zero**
redirects. So three of the fetcher's designed complications simply do not
apply: there is no signed query string to poison the cache key, no short-lived
link to race against a multi-hour Whisper run, and no cross-host redirect that
would strip an Authorization header. Keying the cache on `resource_id` is
right, and the manifest is not a credential.

**But the bytes need a key we do not have.** The response body is exactly:

```json
{"errors":[{"message":"Missing api key"}]}
```

Alexandria hands over the *address* of the audio, not the audio. Fetching it
needs a direct Fiscal.ai subscription, which is a different thing from the
Firecrawl credits that buy transcripts.

**What this means for the build.** The fetcher is now small and fully
specified — and it cannot run. Writing it would add a script that returns
`400` on every call until somebody buys a key, with no way to test it against
the real thing. That is speculative work, so it is not built. The design above
stands as the specification for the day a key exists; `FISCAL_AI_API_KEY` in
`.env.local` is where it would go.

The honest summary: the audio path is blocked on a credential, not on
engineering. The transcript path remains the one that works, and the study's
verdict rests on it.

## The synthetic fixtures need regenerating

`data/audio/synthetic_*.wav` were generated before the handoff fix and contain
no handoff line: the operator's introduction runs straight into the prepared
remarks. Under the corrected filter their prepared section cannot be
attributed, so all six are now excluded rather than scored — correctly, and for
the same reason a real call without a handoff would be.

`scripts/make_synthetic_calls.py` now emits "I will now turn the call over to
Jane Harper, Chief Executive Officer." Re-running it (Windows SAPI) regenerates
the six WAVs and restores the end-to-end audio check. The nine cached
transcripts in `.cache/callstress/transcripts` are keyed by audio hash, so they
will be recomputed rather than reused. Until that is run, the audio path's
end-to-end demo is stale; nothing in the transcript study depends on it.

## Scope

Ingest only. No in-process catalogue call, nothing writing audio outside
`data/audio/`, and no change to the priors or the event study. The verdict in
`ml_pipeline/PIPELINE.md` is unaffected: the three fixes above touched no code
the transcript path uses, and re-running the study reproduced every figure
exactly.
