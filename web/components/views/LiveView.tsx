"use client";

import { useCallback, useRef, useState } from "react";
import { ApiError, transcribe, type Transcript } from "@/lib/api";
import { Voiceprint } from "@/components/Icons";

type Status =
  | { kind: "idle" }
  | { kind: "running"; file: string }
  | { kind: "done"; transcript: Transcript }
  | { kind: "error"; detail: string };

/**
 * Live transcription against the real faster-whisper engine.
 *
 * Honest about what it is: Whisper on CPU runs well under realtime, so a long
 * call takes minutes. Rather than a spinner that implies something faster, the
 * panel states the model, the audio length and that the work is local. The
 * second run of the same file returns instantly because the backend caches by
 * audio content hash, and the UI says so rather than pretending it got quicker.
 */
export default function LiveView() {
  const [status, setStatus] = useState<Status>({ kind: "idle" });
  const [over, setOver] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const startedAt = useRef<number>(0);
  const [elapsed, setElapsed] = useState(0);

  const run = useCallback(async (file: File) => {
    setStatus({ kind: "running", file: file.name });
    startedAt.current = Date.now();
    setElapsed(0);
    const tick = window.setInterval(
      () => setElapsed(Math.round((Date.now() - startedAt.current) / 1000)),
      1000,
    );
    try {
      const transcript = await transcribe(file);
      setStatus({ kind: "done", transcript });
    } catch (err) {
      const detail =
        err instanceof ApiError
          ? `${err.message} (HTTP ${err.status})`
          : err instanceof Error
            ? err.message
            : "transcription failed";
      setStatus({ kind: "error", detail });
    } finally {
      window.clearInterval(tick);
    }
  }, []);

  const onDrop = (event: React.DragEvent) => {
    event.preventDefault();
    setOver(false);
    const file = event.dataTransfer.files?.[0];
    if (file) void run(file);
  };

  return (
    <div className="view">
      <section className="band band--base">
        <div className="inner">
          <span className="label">Live</span>
          <h1 className="display-lg" style={{ marginTop: "var(--space-3)" }}>
            Transcribe a call
          </h1>
          <p className="note" style={{ marginTop: "var(--space-4)" }}>
            Runs faster-whisper locally through the same connector the study uses, so
            the platform and the research share one model, one cache and one set of
            settings. Nothing is uploaded anywhere.
          </p>

          <div
            className="dropzone"
            data-over={over}
            style={{ marginTop: "var(--space-8)" }}
            onDragOver={(e) => {
              e.preventDefault();
              setOver(true);
            }}
            onDragLeave={() => setOver(false)}
            onDrop={onDrop}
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
            <div className="hero__actions" style={{ justifyContent: "center", marginTop: "var(--space-6)" }}>
              <button
                type="button"
                className="btn btn--primary"
                onClick={() => input.current?.click()}
                disabled={status.kind === "running"}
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
                so a full call takes minutes. The same file a second time is a cache
                hit and returns at once.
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

function Result({ transcript }: { transcript: Transcript }) {
  return (
    <div style={{ marginTop: "var(--space-8)" }}>
      <div className="strip">
        <Stat label="Model" value={transcript.model.split("/")[1] ?? transcript.model} foot={transcript.model} />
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
          <div className="feed__line" key={`${u.start}-${i}`} style={{ animationDelay: `${Math.min(i * 18, 600)}ms` }}>
            <span className="feed__t data-sm">
              {String(Math.floor(u.start / 60)).padStart(2, "0")}:
              {String(Math.floor(u.start % 60)).padStart(2, "0")}
            </span>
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
