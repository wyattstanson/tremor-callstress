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

from fastapi import FastAPI, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from callstress.config import Settings
from platform_api import service

log = logging.getLogger(__name__)

OUT_DIR = Path("out_real")

# The Next.js dev server. Narrow on purpose: the API reads local research data
# and runs local models, so it should not be callable from any origin.
ALLOWED_ORIGINS = ["http://localhost:3000", "http://127.0.0.1:3000"]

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
    return {"ok": all(p["ok"] for p in probes), "connectors": probes}


@app.get("/api/panel")
def get_panel() -> dict[str, Any]:
    """The completed study: verdict, caveats, windows and scored calls."""
    try:
        return service.load_panel(OUT_DIR).as_dict()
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
