"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiError,
  listenChunk,
  getMode,
  listenStart,
  listenStop,
  transcribe,
  type Acoustics,
  type Mode,
  type Transcript,
} from "@/lib/api";
import { MicRecorder } from "@/lib/mic";
import { Voiceprint } from "@/components/Icons";

type FileStatus =
  | { kind: "idle" }
  | { kind: "running"; file: string }
  | { kind: "done"; transcript: Transcript }
  | { kind: "error"; detail: string };

type MicState = "off" | "starting" | "on" | "stopping";

interface Line {
  at: number;
  text: string;
}

/**
 * Live transcription, two ways in.
 *
 * THE MICROPHONE. Audio is tapped in an AudioWorklet, resampled to 16 kHz,
 * packed as signed 16-bit PCM and posted in three-second chunks. The server
 * runs the same faster-whisper connector the study uses and returns that
 * chunk's words plus its measured acoustics. Nothing is written to disk and
 * nothing leaves the machine: lib/mic.ts and platform_api/live.py each say
 * why, at the point where it matters.
 *
 * WHAT THE NUMBERS ARE. Level, f0 and voiced share are measurements of the
 * audio, and that is all they are. The product's stress score is a
 * within-call difference — a speaker's Q&A against their own prepared
 * remarks — so it cannot exist for a microphone that has heard one of the
 * two. The panel says so rather than showing a number that would be read as
 * one, because a live "stress: 0.42" would be the most believable lie this
 * interface could tell.
 *
 * THE FILE PATH is unchanged: whole call in, whole transcript out, cached by
 * content hash so a second run of the same bytes returns at once.
 */
export default function LiveView() {
  const [status, setStatus] = useState<FileStatus>({ kind: "idle" });
  const [over, setOver] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const startedAt = useRef<number>(0);
  const [elapsed, setElapsed] = useState(0);

  // Asked once, before anything is offered. A visitor who finds out the
  // hosted build has no transcription by getting a 403 from the record
  // button has already been asked for their microphone.
  const [mode, setMode] = useState<Mode | null>(null);
  useEffect(() => {
    let cancelled = false;
    getMode()
      .then((m) => !cancelled && setMode(m))
      .catch(() => !cancelled && setMode(null));
    return () => {
      cancelled = true;
    };
  }, []);
  const offline = mode !== null && !mode.transcription;

  const [mic, setMic] = useState<MicState>("off");
  const [micError, setMicError] = useState<string | null>(null);
  const [level, setLevel] = useState(-120);
  const [lines, setLines] = useState<Line[]>([]);
  const [acoustics, setAcoustics] = useState<Acoustics | null>(null);
  const [heard, setHeard] = useState(0);
  const recorder = useRef<MicRecorder | null>(null);
  const sessionId = useRef<string | null>(null);
  /** Chunks in flight, so the UI can say it is still catching up on stop. */
  const inFlight = useRef(0);

  const run = useCallback(async (file: File) => {
    setStatus({ kind: "running", file: file.name });
    startedAt.current = Date.now();
    setElapsed(0);
    const tick = window.setInterval(
      () => setElapsed(Math.round((Date.now() - startedAt.current) / 1000)),
      1000,
    );
    try {
      setStatus({ kind: "done", transcript: await transcribe(file) });
    } catch (err) {
      setStatus({ kind: "error", detail: describe(err, "transcription failed") });
    } finally {
      window.clearInterval(tick);
    }
  }, []);

  const startMic = useCallback(async () => {
    setMicError(null);
    setMic("starting");
    setLines([]);
    setAcoustics(null);
    setHeard(0);
    try {
      const session = await listenStart();
      sessionId.current = session.session_id;
      const rec = new MicRecorder(
        {
          onLevel: setLevel,
          onChunk: (pcm, seconds) => {
            const id = sessionId.current;
            if (!id) return;
            setHeard((s) => s + seconds);
            inFlight.current += 1;
            listenChunk(id, pcm)
              .then((res) => {
                setAcoustics(res.acoustics);
                if (res.text.trim()) {
                  setLines((prev) => [
                    ...prev,
                    { at: Math.max(0, res.elapsed_s - seconds), text: res.text.trim() },
                  ]);
                }
              })
              .catch((err: unknown) => setMicError(describe(err, "a chunk was dropped")))
              .finally(() => {
                inFlight.current -= 1;
              });
          },
        },
        session.chunk_seconds,
      );
      await rec.start();
      recorder.current = rec;
      setMic("on");
    } catch (err) {
      setMic("off");
      setMicError(describe(err, "could not open the microphone"));
    }
  }, []);

  const stopMic = useCallback(async () => {
    setMic("stopping");
    try {
      await recorder.current?.stop();
      recorder.current = null;
      const id = sessionId.current;
      sessionId.current = null;
      if (id) {
        const done = await listenStop(id);
        setAcoustics(done.acoustics);
      }
    } catch (err) {
      setMicError(describe(err, "the session did not close cleanly"));
    } finally {
      setLevel(-120);
      setMic("off");
    }
  }, []);

  // A tab closed mid-recording would otherwise leave the track live and the
  // server session resident until it is swept.
  useEffect(() => {
    return () => {
      void recorder.current?.stop();
      recorder.current = null;
    };
  }, []);

  const meter = Math.max(0, Math.min(1, (level + 60) / 60));

  return (
    <div className="view">
      <section className="band band--base">
        <div className="inner">
          <span className="label">Live</span>
          <h1 className="display-lg" style={{ marginTop: "var(--space-3)" }}>
            Listen, or transcribe a call
          </h1>
          <p className="note" style={{ marginTop: "var(--space-4)" }}>
            Both paths run faster-whisper locally through the same connector the study
            uses, so the platform and the research share one model, one cache and one
            set of settings. Nothing is uploaded anywhere, and live audio is never
            written to disk.
          </p>

          {/* ---- microphone ---- */}
          <div className="rec" style={{ marginTop: "var(--space-8)" }}>
            <div className="rec__top">
              <button
                type="button"
                className={mic === "on" ? "rec__btn rec__btn--on" : "rec__btn"}
                onClick={() => (mic === "on" ? void stopMic() : void startMic())}
                disabled={offline || mic === "starting" || mic === "stopping"}
                aria-pressed={mic === "on"}
              >
                <span className="rec__dot" aria-hidden="true" />
                {mic === "on"
                  ? "Stop listening"
                  : mic === "starting"
                    ? "Opening the microphone…"
                    : mic === "stopping"
                      ? "Finishing…"
                      : "Start listening"}
              </button>

              <div className="rec__meter" aria-hidden="true">
                <span style={{ transform: `scaleX(${meter})` }} />
              </div>
              <span className="rec__level data-sm mono-nums">
                {level <= -120 ? "–∞" : level.toFixed(0)} dBFS
              </span>
              <span className="rec__clock data-sm mono-nums">{clock(heard)}</span>
            </div>

            {offline ? (
              <p className="note rec__hint">
                This is the hosted build, which does not transcribe. Whisper runs on
                the CPU of whoever hosts it, so an open microphone endpoint is a
                stranger&rsquo;s button for spending someone else&rsquo;s money. Clone the
                repository and run <code className="data-md">python scripts/run_platform.py</code>{" "}
                for the whole tool, microphone included.
              </p>
            ) : micError ? (
              <p className="note rec__err">{micError}</p>
            ) : (
              <p className="note rec__hint">
                Three-second chunks, 16 kHz mono. Whisper runs below realtime on CPU, so
                words arrive a beat behind the speaker.
              </p>
            )}

            <div className="rec__grid">
              <Readout
                label="Level"
                value={acoustics ? `${acoustics.level_dbfs.toFixed(0)}` : "–"}
                unit="dBFS RMS"
              />
              <Readout
                label="Pitch"
                value={acoustics?.f0_median_hz != null ? acoustics.f0_median_hz.toFixed(0) : "–"}
                unit={acoustics?.f0_method ? `Hz median · ${acoustics.f0_method}` : "Hz median"}
              />
              <Readout
                label="Pitch spread"
                value={acoustics?.f0_iqr_hz != null ? acoustics.f0_iqr_hz.toFixed(0) : "–"}
                unit="Hz IQR"
              />
              <Readout
                label="Voiced"
                value={acoustics ? `${Math.round(acoustics.voiced_fraction * 100)}` : "–"}
                unit="% of frames above the floor"
              />
            </div>

            <p className="rec__caveat">
              <b>These are measurements, not a score.</b> The stress number this platform
              reports is a within-call difference — a speaker&rsquo;s Q&amp;A against their
              own prepared remarks, z-scored across the panel. A microphone has heard one
              stretch of speech and no baseline, so there is nothing here to difference.
              Showing a live &ldquo;stress&rdquo; figure would be inventing one.
            </p>

            {lines.length > 0 ? (
              <div className="card feed rec__feed" aria-live="polite">
                {lines.map((l, i) => (
                  <div className="feed__line" key={`${l.at}-${i}`}>
                    <span className="feed__t data-sm">{clock(l.at)}</span>
                    <span className="feed__text">{l.text}</span>
                  </div>
                ))}
              </div>
            ) : null}
          </div>

          {/* ---- file ---- */}
          <h2 className="display-md" style={{ marginTop: "var(--space-10)" }}>
            Or run a whole recording
          </h2>
          <div
            className="dropzone"
            data-over={over}
            style={{ marginTop: "var(--space-5)" }}
            onDragOver={(e) => {
              e.preventDefault();
              setOver(true);
            }}
            onDragLeave={() => setOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setOver(false);
              const file = e.dataTransfer.files?.[0];
              if (file) void run(file);
            }}
          >
            <Voiceprint live={status.kind === "running"} />
            <p className="note" style={{ margin: "var(--space-5) auto 0", maxWidth: "40ch" }}>
              Drop a call recording here, or choose a file. WAV, MP3, M4A, FLAC, OGG,
              WebM or MP4, up to 200&nbsp;MB.
            </p>
            <input
              ref={input}
              type="file"
              accept=".wav,.mp3,.m4a,.flac,.ogg,.opus,.webm,.mp4,.aac"
              hidden
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) void run(file);
              }}
            />
            <div
              className="hero__actions"
              style={{ justifyContent: "center", marginTop: "var(--space-6)" }}
            >
              <button
                type="button"
                className="btn btn--primary"
                onClick={() => input.current?.click()}
                disabled={offline || status.kind === "running"}
              >
                {status.kind === "running" ? "Transcribing…" : "Choose a recording"}
              </button>
            </div>
          </div>

          {status.kind === "running" ? (
            <div className="card" style={{ marginTop: "var(--space-6)" }}>
              <span className="label">Running</span>
              <p className="note" style={{ marginTop: "var(--space-3)" }}>
                {status.file} — {elapsed}s elapsed. Whisper runs below realtime on CPU,
                so a full call takes minutes. The same file a second time is a cache hit
                and returns at once.
              </p>
            </div>
          ) : null}

          {status.kind === "error" ? (
            <div
              className="card"
              style={{ marginTop: "var(--space-6)", borderColor: "var(--signal-miss)" }}
            >
              <span className="label" style={{ color: "var(--signal-miss)" }}>
                Could not transcribe
              </span>
              <p className="note" style={{ marginTop: "var(--space-3)" }}>{status.detail}</p>
            </div>
          ) : null}

          {status.kind === "done" ? <Result transcript={status.transcript} /> : null}
        </div>
      </section>
    </div>
  );
}

function describe(err: unknown, fallback: string): string {
  if (err instanceof ApiError) return `${err.message} (HTTP ${err.status})`;
  if (err instanceof DOMException && err.name === "NotAllowedError") {
    return "microphone permission was declined — allow it in the browser's site settings";
  }
  if (err instanceof DOMException && err.name === "NotFoundError") {
    return "no microphone was found on this machine";
  }
  return err instanceof Error ? err.message : fallback;
}

function clock(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

function Readout({ label, value, unit }: { label: string; value: string; unit: string }) {
  return (
    <div className="rec__cell">
      <span className="label">{label}</span>
      <span className="data-lg mono-nums">{value}</span>
      <span className="caption">{unit}</span>
    </div>
  );
}

function Result({ transcript }: { transcript: Transcript }) {
  return (
    <div style={{ marginTop: "var(--space-8)" }}>
      <div className="strip">
        <Stat
          label="Model"
          value={transcript.model.split("/")[1] ?? transcript.model}
          foot={transcript.model}
        />
        <Stat label="Audio" value={`${Math.round(transcript.duration_s)}s`} foot="decoded at 16 kHz mono" />
        <Stat label="Words" value={String(transcript.n_words)} foot="all with timings" />
        <Stat
          label="Language"
          value={(transcript.language ?? "–").toUpperCase()}
          foot="detected by the model"
        />
      </div>

      <h2 className="display-md" style={{ marginTop: "var(--space-10)" }}>
        Transcript
      </h2>
      <p className="caption" style={{ marginTop: "var(--space-2)" }}>
        sha256 {transcript.audio_sha256.slice(0, 16)}… — the cache key, so this call is
        never transcribed twice
      </p>

      <div className="card feed" style={{ marginTop: "var(--space-5)" }}>
        {transcript.utterances.map((u, i) => (
          <div
            className="feed__line"
            key={`${u.start}-${i}`}
            style={{ animationDelay: `${Math.min(i * 18, 600)}ms` }}
          >
            <span className="feed__t data-sm">{clock(u.start)}</span>
            <span className="feed__text">{u.text}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

function Stat({ label, value, foot }: { label: string; value: string; foot: string }) {
  return (
    <div className="stat">
      <span className="label stat__label">{label}</span>
      <span className="data-lg stat__value mono-nums">{value}</span>
      <span className="caption stat__foot">{foot}</span>
    </div>
  );
}
