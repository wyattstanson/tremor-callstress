# Handoff: panel cleared the floor, verdict is now a reported null

The 8-transcript expansion landed (MCD/JNJ/UNH, 240 credits, 8 of 8). Panel is
**32 usable of 39, from 12 companies**, and the verdict moved from UNDERPOWERED
to **NO PREDICTIVE POWER DETECTED**. The null itself did not change; 32 calls
just clears the project's own 30-call floor, so the p-values can now be read as
evidence instead of description. Placebo stays clean. 402 tests pass.

Call level: [0,0] +0.033/0.737 · [0,1] -0.037/0.547 · [0,5] +0.012/0.895 (n=30)
· placebo -0.051/0.916. Company level (conservative): [0,0] +0.119/0.716 ·
[0,1] +0.196/0.537 · [0,5] +0.300/0.366 (n=11) · placebo +0.175/0.581.
`company_level_test` prints to stdout and is never saved — recover it by
loading `out_real/merged.csv` and calling `eventstudy.company_level_test`.

**Next action.** Nothing is half-finished; the study is complete and committed.
The open build task is the audio ingest designed in `ENGINE.md`, and it is
gated on one unknown: fetch a single real Fiscal.ai resource URL from
`events/ir-events` by hand and see whether it needs a key, expires, or
redirects. That answer decides how much of the fetcher is needed. Do not build
it before checking.

**Open questions.** Gate A stays unapproved — 32 calls clears the correlation
floor but is far short of the 200-400 a fitted model needs, so approving it is
the user's call, not a default. Also unresolved, both minor: `out_synthetic/`
is untracked and not in `.gitignore` (unlike `out/`), and `extract_roster`
misparses the new synthetic handoff line into a junk roster entry named "Chief
Executive Officer" (harmless today — it captures 0 spans and the CEO still
resolves by full name).

**Autostart:** no
