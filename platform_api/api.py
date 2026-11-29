"""FastAPI surface for the Tremor platform.

Thin on purpose: every route calls into `service`, which is where the logic
and the tests live. Two properties this layer must not break.

PHASE SEPARATION. `/api/panel` serves scores that were computed blind to the
market, joined to returns for display only. `/api/market/{ticker}` is a
separate route returning prices. There is no route that accepts a return and
produces a score, and there must never be one.

ONE MODEL, ONE CACHE. Transcription goes through `callstress`'s connector
bundle rather than loading Whisper here, so the platform and the study share
the model, the content-hash cache and the settings. A second upload of the
same bytes is a cache hit, not a second GPU-minute.
"""
from __future__ import annotations

import asyncio
import logging
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import (
    FastAPI,
    HTTPException,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from callstress.config import Settings
from platform_api import live, public, service

log = logging.getLogger(__name__)

OUT_DIR = Path("out_real")

#: The exported UI, when one has been built. In the deploy image this
#: service serves the whole app: every Next route prerenders, so there is no
#: Node runtime and /api is same-origin rather than proxied.
WEB_DIR = Path("web/out")

# The Next.js dev server. Narrow on purpose: the API reads local research
# data and runs local models, so it should not be callable from any origin.
# The public build serves its own UI from the same origin, so it needs no
# cross-origin allowance at all.
ALLOWED_ORIGINS = ["http://localhost:3000", "http://127.0.0.1:3000"]

PUBLIC = public.is_public()

#: Shared by every cached route. Only consulted in public mode: locally a
#: stale intraday bar is worse than a Yahoo request.
CACHE = public.TTLCache()


def _cached(key: tuple, ttl: float, produce):
    """Run `produce`, through the cache when this is the public build."""
    if not PUBLIC:
        return produce()
    return CACHE.get_or_call(key, ttl, produce)


def _require_private() -> None:
    """Refuse a route the public build does not serve.

    A backstop. The middleware below turns these requests away before the
    router sees them; this is what would still refuse if that were ever
    removed or misconfigured.
    """
    if PUBLIC:
        raise HTTPException(status_code=403, detail=public.DISABLED_DETAIL)


# A 50-minute call at a sane bitrate is well under this. The cap exists so an
# upload cannot fill the disk before the decoder ever sees it.
MAX_UPLOAD_BYTES = 200 * 1024 * 1024

AUDIO_SUFFIXES = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".webm", ".mp4", ".aac"}

app = FastAPI(
    title="Tremor",
    version="0.1.0",
    description="Earnings-call vocal stress, scored blind to the market.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


if PUBLIC:

    @app.middleware("http")
    async def refuse_disabled_routes(request: Request, call_next):
        """Turn away the compute-spending routes before the body is read.

        Registered only in the public build, so the local tool pays nothing
        for it, not even a string comparison per request. It has to sit
        here, below the app, rather than beside the other public-mode
        helpers above it: a decorator cannot reference an app that does not
        exist yet, and the first draft of this crashed the process at
        import with NameError.
        """
        if public.is_disabled_path(request.url.path):
            return JSONResponse(status_code=403, content={"detail": public.DISABLED_DETAIL})
        return await call_next(request)


def _settings() -> Settings:
    return Settings.load()


@app.get("/api/health")
def get_health() -> dict[str, Any]:
    """Probe every model boundary without downloading anything."""
    try:
        probes = service.health(_settings())
    except Exception as exc:  # a health route must never 500
        log.warning("health probe failed: %s", exc)
        return {"ok": False, "connectors": [], "error": str(exc)}
    return {"ok": all(p["ok"] for p in probes), "connectors": probes, "public": PUBLIC}


@app.get("/api/mode")
def get_mode() -> dict[str, Any]:
    """Which build this is, so the UI can stop offering what it cannot do.

    A client that discovers the public build by getting a 403 from the
    record button has already asked the visitor for their microphone. This
    route is how the Live view knows before it offers.
    """
    return {
        "public": PUBLIC,
        "transcription": not PUBLIC,
        "detail": public.DISABLED_DETAIL if PUBLIC else "all routes available",
    }


@app.get("/api/panel")
def get_panel() -> dict[str, Any]:
    """The completed study: verdict, caveats, windows and scored calls."""
    try:
        return _cached(
            ("panel", str(OUT_DIR)), public.PANEL_TTL, lambda: service.load_panel(OUT_DIR).as_dict()
        )
    except service.PanelUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/calls/{call_id}")
def get_call(call_id: str) -> dict[str, Any]:
    """One scored call, with the panel context needed to read it."""
    panel = service.load_panel(OUT_DIR)
    for row in panel.rows:
        if row.call_id == call_id:
            return {
                "call": asdict(row),
                "panel": {
                    "n_calls": panel.n_calls,
                    "verdict": panel.verdict,
                    "cleared_floor": panel.cleared_floor,
                },
            }
    raise HTTPException(status_code=404, detail=f"no scored call {call_id!r}")


@app.get("/api/market/{ticker}")
def get_market(ticker: str, start: str, end: str) -> dict[str, Any]:
    """Daily closes for one symbol.

    A separate route from the panel on purpose: this is the only place in the
    API that touches a price, and nothing downstream of it scores anything.
    """
    from callstress.connectors import build_connectors

    try:
        closes = build_connectors(_settings()).market.daily_closes(ticker, start, end)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"market data unavailable: {exc}") from exc
    return {
        "ticker": ticker.upper(),
        "points": [
            {"date": str(idx)[:10], "close": float(v)} for idx, v in closes.items()
        ],
    }


@app.get("/api/candles/{ticker}")
def get_candles(ticker: str, start: str, end: str) -> dict[str, Any]:
    """Daily OHLCV for one symbol. Display only, like /api/market."""
    try:
        return _cached(
            ("candles", ticker.upper(), start, end),
            public.CANDLE_TTL,
            lambda: service.candles(ticker, start, end, _settings()),
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"candles unavailable: {exc}") from exc


@app.get("/api/intraday/{ticker}")
def get_intraday(ticker: str, interval: str = "5m", period: str = "1d") -> dict[str, Any]:
    """Intraday OHLCV for the latest session, with a `live` flag read off the data.

    Uncached downstream, so polling this is what makes the terminal move. When
    the market is shut the bars are real and `live` is false; the UI says so
    rather than inventing ticks to look busy.
    """
    try:
        return _cached(
            ("intraday", ticker.upper(), interval, period),
            public.INTRADAY_TTL,
            lambda: service.intraday(ticker, _settings(), interval=interval, period=period),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"intraday unavailable: {exc}") from exc


@app.get("/api/tape")
def get_tape() -> dict[str, Any]:
    """Last close and change for every issuer in the panel, for the ticker strip."""
    try:
        panel = service.load_panel(OUT_DIR)
    except service.PanelUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    tickers = sorted({row.ticker for row in panel.rows})
    return _cached(
        ("tape", tuple(tickers)), public.TAPE_TTL, lambda: service.tape(_settings(), tickers)
    )


# --------------------------------------------------------------------------- #
# live microphone
#
# Three small routes instead of a websocket: Next proxies /api/* in both dev
# and prod, so these are same-origin wherever the launcher put the ports.
# platform_api/live.py explains the rest of the reasoning.
# --------------------------------------------------------------------------- #
LIVE = live.SessionStore()

#: One chunk is a few seconds of 16 kHz mono PCM, about 96 KB at 3s. The cap
#: is generous enough for a slow client that batches two, and small enough
#: that a bad request cannot allocate a gigabyte.
MAX_CHUNK_BYTES = 4 * 1024 * 1024


@app.post("/api/listen/start")
def post_listen_start() -> dict[str, Any]:
    """Open a recording session and tell the client how to feed it."""
    _require_private()
    session = LIVE.start()
    return {
        "session_id": session.session_id,
        "sample_rate": live.SAMPLE_RATE,
        "chunk_seconds": live.CHUNK_SECONDS,
        "format": "pcm_s16le_mono",
        "max_seconds": LIVE.max_seconds,
    }


@app.post("/api/listen/{session_id}/chunk")
async def post_listen_chunk(session_id: str, request: Request) -> dict[str, Any]:
    """Accept one chunk of PCM, return its transcript and acoustic readout.

    Transcribing the chunk alone rather than the whole buffer keeps the cost
    per chunk flat: re-reading the entire recording every three seconds is
    quadratic and falls behind the speaker within a minute.
    """
    _require_private()
    raw = await request.body()
    if len(raw) > MAX_CHUNK_BYTES:
        raise HTTPException(status_code=413, detail=f"chunk over {MAX_CHUNK_BYTES} bytes")
    try:
        session = LIVE.append(session_id, raw)
    except live.LiveSessionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    chunk = live.pcm16_to_float32(raw)
    acoustics = await asyncio.to_thread(live.acoustic_snapshot, chunk, live.SAMPLE_RATE)
    text = ""
    if chunk.size >= live.SAMPLE_RATE // 2:  # under half a second has no words in it
        try:
            result = await asyncio.to_thread(
                service.transcribe_samples, chunk, _settings(), f"live:{session_id[:8]}"
            )
            text = result["text"]
        except Exception as exc:  # noqa: BLE001 - a bad chunk must not end the session
            log.exception("live chunk transcription failed")
            return {
                "elapsed_s": round(session.seconds, 2),
                "text": "",
                "acoustics": acoustics,
                "error": str(exc)[:200],
            }
    return {
        "elapsed_s": round(session.seconds, 2),
        "text": text,
        "acoustics": acoustics,
    }


@app.post("/api/listen/{session_id}/stop")
async def post_listen_stop(session_id: str) -> dict[str, Any]:
    """Close the session and report the whole recording's acoustics.

    The full-recording numbers are not the chunk numbers averaged: a median
    f0 over ten minutes is not the mean of ten medians, and pause structure
    only exists across chunk boundaries.
    """
    _require_private()
    try:
        session = LIVE.close(session_id)
    except live.LiveSessionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    samples = session.samples
    acoustics = await asyncio.to_thread(live.acoustic_snapshot, samples, session.sample_rate)
    LIVE.drop(session_id)
    return {
        "session_id": session_id,
        "duration_s": round(session.seconds, 2),
        "acoustics": acoustics,
        # Said plainly because the whole platform is about one number, and
        # this is not it.
        "note": (
            "Raw channel readings only. The stress score is a within-call "
            "difference — a speaker's Q&A against their own prepared remarks — "
            "so it needs a full call with both sections, not a microphone."
        ),
    }


def _save_upload(upload: UploadFile) -> Path:
    """Stream an upload to a temp file, enforcing the type and size caps.

    Streamed rather than read whole: a 200 MB call should not have to fit in
    memory before we find out the suffix is wrong.
    """
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in AUDIO_SUFFIXES:
        raise HTTPException(
            status_code=415,
            detail=f"unsupported audio type {suffix!r}; expected one of "
            f"{', '.join(sorted(AUDIO_SUFFIXES))}",
        )
    tmp = Path(tempfile.mkdtemp(prefix="tremor-upload-")) / f"audio{suffix}"
    written = 0
    with open(tmp, "wb") as fh:
        while chunk := upload.file.read(1 << 20):
            written += len(chunk)
            if written > MAX_UPLOAD_BYTES:
                fh.close()
                shutil.rmtree(tmp.parent, ignore_errors=True)
                raise HTTPException(
                    status_code=413,
                    detail=f"audio exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB",
                )
            fh.write(chunk)
    if written == 0:
        shutil.rmtree(tmp.parent, ignore_errors=True)
        raise HTTPException(status_code=400, detail="empty upload")
    return tmp


@app.post("/api/transcribe")
async def post_transcribe(file: UploadFile) -> JSONResponse:
    """Transcribe an uploaded call with the real Whisper engine.

    Runs in a worker thread: faster-whisper is CPU-bound and synchronous, and
    holding the event loop for the length of a call would stall every other
    request including the health probe.
    """
    _require_private()
    tmp = _save_upload(file)
    try:
        payload = await asyncio.to_thread(service.transcribe, tmp, _settings())
    except Exception as exc:
        log.exception("transcription failed")
        raise HTTPException(status_code=422, detail=f"could not transcribe: {exc}") from exc
    finally:
        shutil.rmtree(tmp.parent, ignore_errors=True)
    return JSONResponse(payload)


@app.websocket("/ws/transcribe")
async def ws_transcribe(socket: WebSocket) -> None:
    """Stream stage progress while a call is transcribed.

    Whisper on CPU runs well under realtime, so a 50-minute call is minutes of
    silence on a plain POST. The socket reports each stage as it starts, which
    is the difference between a UI that looks hung and one that looks busy.
    """
    await socket.accept()
    tmp_dir: Path | None = None
    try:
        meta = await socket.receive_json()
        path = Path(str(meta.get("path", "")))
        if not path.exists():
            await socket.send_json({"stage": "error", "detail": f"no such file: {path}"})
            return

        await socket.send_json({"stage": "decoding", "detail": str(path.name)})
        settings = _settings()
        payload = await asyncio.to_thread(service.transcribe, path, settings)

        await socket.send_json(
            {
                "stage": "transcribed",
                "model": payload["model"],
                "n_words": payload["n_words"],
                "duration_s": payload["duration_s"],
            }
        )
        for utterance in payload["utterances"]:
            await socket.send_json({"stage": "utterance", "utterance": utterance})
            await asyncio.sleep(0)  # yield so a slow client cannot block the loop
        await socket.send_json({"stage": "done", "n_utterances": payload["n_utterances"]})
    except WebSocketDisconnect:
        log.info("transcription client disconnected")
    except Exception as exc:
        log.exception("ws transcription failed")
        try:
            await socket.send_json({"stage": "error", "detail": str(exc)})
        except Exception:
            pass
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)


# --------------------------------------------------------------------------- #
# the exported UI
#
# Mounted last, so every /api and /ws route above is matched first and the
# catch-all below can never shadow one. In the deploy image this is the whole
# front end: `TREMOR_EXPORT=1 npm run build` prerenders the app to web/out,
# which means no Node in the container and no proxy hop — /api is genuinely
# same-origin rather than rewritten into place.
# --------------------------------------------------------------------------- #
def mount_web(directory: Path = WEB_DIR) -> bool:
    """Serve a built UI if one is present. Returns whether it mounted.

    Absent locally, where Next serves the app itself and proxies here, so
    this is a no-op rather than an error. A missing export in the image is
    caught by the Dockerfile build, not at runtime.
    """
    index = directory / "index.html"
    if not index.is_file():
        log.info("no exported UI at %s; serving the API only", directory)
        return False

    from fastapi.staticfiles import StaticFiles

    class SpaFiles(StaticFiles):
        """Static files that fall back to the export's own 404 page.

        StaticFiles raises a bare 404 for an unknown path. The export ships
        a real one at 404.html — the product's own page listing the five
        views — and serving that instead is the difference between a dead
        end and a way back.
        """

        async def get_response(self, path: str, scope):  # type: ignore[override]
            response = await super().get_response(path, scope)
            if response.status_code == 404:
                fallback = await super().get_response("404.html", scope)
                fallback.status_code = 404
                return fallback
            return response

    app.mount("/", SpaFiles(directory=str(directory), html=True), name="web")
    log.info("serving the exported UI from %s", directory)
    return True


mount_web()
