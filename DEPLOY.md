# Deploying the hosted build

The container serves the study, the calls, the market terminal and the stack
probe. It does not transcribe. That is the whole shape of it, and the rest of
this file is why and how.

The Live page still transcribes, in the visitor's browser instead
(`web/lib/asr/`): Whisper `base.en`, or `tiny.en` on a phone, on WebAssembly
in a worker. The weights (about 73 MB or 39 MB) download once from Hugging
Face and stay cached; the ONNX runtime is served from `/ort/`, copied out of
`node_modules` at build by `web/scripts/vendor-ort.mjs`. No audio reaches
this server. Measured before choosing this: the free instance has 0.1 CPU,
where `base` would need about ten seconds per three-second chunk and the
study's `small` about thirty, inside 512 MB the API already uses a quarter of.

## What goes up, and what does not

| Route | Hosted | Why |
|---|---|---|
| `/api/panel`, `/api/calls/{id}` | yes | the completed study, read from CSVs in `out_real/` |
| `/api/candles`, `/api/intraday`, `/api/tape`, `/api/market` | yes | live yfinance, behind a short TTL cache |
| `/api/health`, `/api/mode` | yes | the probe, and which build this is |
| `/api/transcribe` | **403** | runs Whisper on whatever arrives |
| `/api/listen/*`, `/ws/transcribe` | **403** | same, per three-second chunk |

`TREMOR_PUBLIC=1` is what makes the difference. Middleware refuses the
disabled paths before the request body is read, so a 200 MB upload is
turned away rather than received and then rejected. The Live view asks
`/api/mode` on load and stops offering what the build cannot do, instead of
discovering it by getting a 403 after asking the visitor for a microphone.

## Why there is no rate limiter

Behind a platform proxy the remote address is the proxy's unless the
forwarded headers are trusted, and trusting them without knowing the
deployment is how a limiter becomes bypassable with one header. The cost
this would bound is the upstream one — yfinance rate-limits and bans — and
the TTL cache bounds that directly: ten seconds for intraday, sixty for the
tape, both shorter than the client's own poll, so caching never makes the
page staler than it would have been. The hundredth visitor in a quarter
minute costs nothing upstream.

Add a limiter when you know the proxy in front of this and can trust its
headers. Until then it would be security theatre with a config file.

## One process, one runtime

Every route in the Next app prerenders, so `TREMOR_EXPORT=1 npm run build`
writes static files to `web/out` and FastAPI serves them beside its own
routes. The image has no Node in it. `/api` is same-origin rather than
proxied, which also removes the baked-rewrite trap that bites locally:
`rewrites()` is frozen into `routes-manifest.json` at build time, so a
`--prod` run on a different API port silently talks to the wrong backend.
There is no rewrite here to get wrong.

## Why the image is small

`torch`, `transformers`, `faster-whisper` and `librosa` are not installed.
Every one of them is imported lazily inside the function that uses it, and
in public mode none of those functions is reachable: transcription is
refused at the edge, and the study that needed FinBERT already ran — its
results ship as CSVs. The `public` extra in `pyproject.toml` is the runtime
set. This is roughly 400 MB instead of roughly 3 GB, which is the
difference between a cheap host and an expensive one.

The image installs that list and nothing else:
`scripts/public_requirements.py` prints it, pip installs it with `-r`, and
the project runs from source on `PYTHONPATH`. It does **not** run
`pip install ".[public]"`. An extra adds to a project's base dependencies,
never replaces them, so that command installs torch and the rest as well.
The first live deploy did exactly that, and `/api/health` took 22 seconds
importing models it could never use. `tests/test_deploy_image.py` fails if
the Dockerfile goes back to it.

The Stack view still probes honestly and will report those four as absent.
That is the truth about this container, not a fault in it.

## Deploy to Render (no card)

Live at <https://tremor-callstress.onrender.com>, from `main`.

Render's free web service needs no payment method, which is why it is the
primary target. `render.yaml` at the repo root is a Blueprint: Render reads
it and builds the image from the Dockerfile on its own servers, so nothing
here needs Docker locally.

1. Push the repo to GitHub. **Keep it private.** It tracks real earnings-call
   transcripts under `data/transcripts/` and a saved Motley Fool page under
   `data/fool/`; that is third-party text, fine to store, not to publish. The
   deployed site does not serve them: the image copies only `out_real/`.
2. On render.com: New, then Blueprint, then pick the repo. Render finds
   `render.yaml` and proposes one free web service, `tremor-callstress`.
3. Apply. The first build takes a few minutes; later pushes redeploy on
   their own.

Free-plan limits worth knowing: 512 MB RAM and 0.1 CPU, which the lean image
fits; it sleeps after 15 minutes without traffic and takes about a minute to
wake, so the first visitor after a quiet spell waits.

`PORT` is not set in the Blueprint on purpose. Render injects `PORT=10000`,
which overrides the image's default of 8080, and the container binds
`0.0.0.0:$PORT`.

## Deploy to Fly

Fly needs a card for new accounts and has no free tier for them (December
2026), so this is the paid alternative rather than the default.


```
fly launch --no-deploy --copy-config    # once; edit `app` in fly.toml first
fly deploy
```

`fly.toml` asks for `shared-cpu-1x` with 512 MB and lets the machine stop
when idle, so an unread hour costs nothing and a cold start is a few
seconds of Python import.

Keep it to one machine. The TTL cache is per-process, so a second machine
doubles the yfinance traffic the cache exists to prevent. Move the cache out
of memory before scaling out.

## Deploy anywhere else

The image takes `$PORT` and needs nothing else:

```
docker build -t tremor .
docker run -p 8080:8080 -e PORT=8080 tremor
```

Render, Railway, Cloud Run and Container Apps all take that directly. On
Cloud Run set concurrency to 40 and minimum instances to 0 to match the Fly
settings above.

## Before the first deploy

1. The study must be in `out_real/` — `merged.csv`, `test_results.csv`,
   `summary.json`. The image copies them; nothing in the container
   recomputes them. Regenerate with `python scripts/run_transcript_study.py`.
2. Check what you are publishing. The panel names real companies and real
   chief executives with a vocal-stress score attached. The finding is a
   null result and the page says so in its first line, but it is still a
   measurement published about named people. Read the verdict page once
   before the hostname is public.
3. Rename `app` in `fly.toml`. It is the hostname.

## Verifying a deployment

```
curl -s https://YOUR-HOST/api/mode
curl -s -o /dev/null -w '%{http_code}\n' -X POST https://YOUR-HOST/api/transcribe   # 403
curl -s -o /dev/null -w '%{http_code}\n' https://YOUR-HOST/api/panel                # 200
curl -s -o /dev/null -w '%{http_code}\n' https://YOUR-HOST/nope                     # 404
curl -s https://YOUR-HOST/api/health    # asr, acoustic, text: ok=false, in well under a second
```

If `/api/health` reports the models present, or takes seconds, the image
installed the full stack and is carrying gigabytes it never uses.

The last one should return the product's own 404 page, not a server default:
FastAPI serves the export's `404.html` for unknown paths.

## Running the whole tool

Nothing above applies locally. `python scripts/run_platform.py` starts the
API and the Next dev server with every route enabled, microphone included.
`--prod` uses a production build instead; preflight will tell you if a port
is held or if the build's baked API port disagrees with the one you asked
for.
