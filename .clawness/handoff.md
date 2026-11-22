# Handoff: finish collecting the earnings-call panel

Collecting real earnings-call transcripts to get `callstress` past its 30-call
inference floor. Still stopped at 31 transcripts (24 usable): Firecrawl credits
are still exhausted.

**Blocked, 2026-11-22.** The 8-transcript batch was submitted as ONE
`alexandria_library_read` call and refused before any provider ran:

> This request needs up to 240 credits reserved. No provider was executed.
> The connected Firecrawl account does not have enough credits ... Daily MCP
> credits refresh in 5h 50m (i.e. ~2026-11-22 22:40 local).

Nothing was spent and nothing was fetched. Do not retry it unchanged until
credits refresh.

**Next action (unchanged).** One `alexandria_library_read` call, provider
`fiscal-ai`, capability `events/transcript`, 8 options objects in this order
(30 credits each, 240 total):
MCD q3-2026, q2-2026, q1-2026 · JNJ q3-2026, q2-2026, q1-2026 · UNH q3-2026,
q2-2026 — each `{"ticker": "...", "exchange": "NYSE", "eventKey": "..."}`.
The ~1.7 MB response lands in a tool-results file. Then:
`python scripts/split_transcript_batch.py <that file> MCD:q3-2026 MCD:q2-2026 MCD:q1-2026 JNJ:q3-2026 JNJ:q2-2026 JNJ:q1-2026 UNH:q3-2026 UNH:q2-2026`
then `python scripts/run_transcript_study.py`, using the venv at
`C:\Users\Aryansh Sinha\.venvs\callstress` (project-local venvs break: this
path is long enough that numba's DLL exceeds Windows MAX_PATH).

**Expect ~23% of calls to be excluded**, not lost: at JPM, NVDA, PEP and PG the
CFO delivers the prepared remarks and the CEO only appears in Q&A, so there is
no within-call baseline. That is handled and warned about, not a bug to fix.

**State as of 2026-11-22 (verified, 24 calls / 9 companies).** 256 tests pass.
Verdict UNDERPOWERED. Call-level: [0,0] rho -0.135 perm_p 0.787; [0,1] rho
-0.190 perm_p 0.696; [0,5] rho -0.104 perm_p 0.972; placebo [-5,-1] rho +0.120
perm_p 0.816. Company-level (conservative): [0,0] and [0,1] rho -0.133
perm_p 0.742 (n=9); [0,5] rho +0.048 perm_p 0.936 (n=8); placebo rho +0.217
perm_p 0.587. Null at every window, placebo clean.
`company_level_test` is printed to stdout only, never written to `out/` — to
recover it, load `out_real/merged.csv` and call `eventstudy.company_level_test`.

**Uncommitted:** everything. The repo root is the user's home directory with no
commits, so nothing has been committed all session — do not `git commit` here
without asking.

**Open questions.** Motley Fool was already tried and rejected (it condenses
prepared remarks, see `.clawness/memory.md`). Do not switch sources to work
around the credit limit.

**Autostart:** no — wait for the user, credits are the blocker.
