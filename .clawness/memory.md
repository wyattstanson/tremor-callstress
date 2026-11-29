# Project memory

## Lessons
- Venv must sit at a short path; nested venv trips Windows MAX_PATH and numba/_typeconv fails, killing librosa.
- np.savez_compressed appends .npz to a path arg; write via an open handle or atomic .npz.tmp rename breaks.
- stress.assert_no_market_data must run before filtering to known features, else the leakage guard never fires.
- ProsusAI/finbert id2label is {0:positive,1:negative,2:neutral}; resolve labels by name or sentiment inverts.
- Acoustic extract() needs a shared reference_hz across sections or f0_median_st is 0 by construction.
- Tremor light-theme stress tokens fail AA as small-text fills; put the hue on a dot (callstress/report.py .pill).
- timing_features takes one word-list PER utterance; flattening across answers invents giant phantom pauses.
- fiscal-ai events/transcript gives speaker roles + Q&A boundary + paragraph timings; replaces diarize.py guessing.
- Some CEOs (JPM's Dimon) deliver zero prepared remarks; the within-call baseline is impossible, exclude the call.
- CFO-delivers-prepared-remarks hits JPM/NVDA/PEP/PG: ~23% of calls have no CEO baseline, a selection bias.
- Quarters repeat per company; use eventstudy.company_level_test, call-level p-values are optimistic.
- Motley Fool condenses prepared remarks (AAPL 233w vs 2219w); unusable for prepared-vs-QA differencing.
- Cross-check a new transcript source against a call you already have before trusting it.
- `next dev` HMR socket is blocked in the preview pane and hydration stalls; verify the web UI with `next start`.
- node --test runs .ts natively on Node 24; tsconfig needs allowImportingTsExtensions for the .ts import.
- npx-spawned dev servers outlive TaskStop and keep the port; start the next one on a new port.
- npm is npm.cmd on Windows; Popen needs ["cmd","/c","npm",...] or CreateProcess raises FileNotFoundError.
- A `--` inside an XML comment kills an .svg loaded via <img>/<link rel=icon>; next build never catches it (tests/test_web_assets.py).
- node --test strip-only rejects TS parameter properties (constructor(readonly x)); declare fields explicitly.
- Next bakes rewrites() into .next/routes-manifest.json at build; TREMOR_API at `next start` is ignored (run_platform preflight).
- A grid with only grid-template-rows gets an auto column = max-content; an SVG viewBox then blows the layout out (globals.css .term).
- web/app/tokens.css is generated from callstress/tremor.py; hand edits vanish on the next gen_web_tokens.py run.
- Artifacts block every external stylesheet but fonts.googleapis.com (CSP, silent); inline other faces as data URIs.
- Windows App Control intermittently blocks venv DLLs (scipy _max_len_seq_inner, torch_python.dll): slow run + failures. Re-run.
- Patching builtins.__import__ does not block importlib.import_module; use a sys.meta_path finder, or a subprocess.
- Playwright MCP window runs rAF at ~2 fps, so motion looks frozen there; measure it in the visible preview pane.
- AnimatePresence initial={false} skips the entrance of every nested motion component, not just its own child.
