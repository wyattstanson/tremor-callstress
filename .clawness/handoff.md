# Handoff: build and test the deploy image after a Windows restart

Docker Desktop could not start: every AF_UNIX socket it created was unreadable
(Error 1920), with 46 Windows-update file operations pending a restart. The
user restarted to clear that. Stale socket folders were already moved aside
(`%LOCALAPPDATA%\Docker\run.stale-20261129-210421`,
`docker-secrets-engine.stale-20261129-211048`); they can be deleted once
Docker works.

**Next action.** Launch `C:\Program Files\Docker\Docker\Docker Desktop.exe`,
wait for `docker info` to report a server, then from the repo root run
`docker build -t tremor .` and `docker run -d -p 8080:8080 --name tremor-test tremor`.
Probe: `/` 200, `/api/mode` public true, `/api/panel` 200, POST
`/api/transcribe` 403, `/nope` 404 (the exported 404 page), and report
`docker images tremor` size (expected ~400 MB). Fix whatever the build turns
up, commit, then `docker rm -f tremor-test`.

If Docker fails again with Error 1920 on a socket created *after* the restart,
it is an OS problem, not stale files: stop and tell the user, and offer
`fly deploy` (Fly builds the image remotely; no local Docker needed).

Already fixed without Docker: the public extra lacked python-multipart, so the image
would have crashed at boot; tests/test_lean_runtime.py now allowlists the exact
dependency closure. Stage 1 (clean `npm ci` + `TREMOR_EXPORT=1 npm run build`) was
rehearsed outside Docker on 2026-12-01 and passes; the unverified part is stage 2's
`pip install ".[public]"` on python:3.13.18-slim. Note `run\` holds a broken
`dockerInference` from 2026-11-29; move run\ aside if Docker trips on it.
Uncommitted: nothing. Open questions: none.

**Autostart:** yes
