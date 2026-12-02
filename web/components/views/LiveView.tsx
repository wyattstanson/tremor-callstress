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
import { emptyStats, measure, merge, toAcoustics, type Stats } from "@/lib/asr/acoustics";
import { browserAsr, decode16k, engineSupported, type EngineState } from "@/lib/asr/client";
import { countWords, hex, shouldTranscribe } from "@/lib/asr/engine";
import {
  MicRecorder,
  chooseInput,
  inputLabel,
  micErrorMessage,
  type InputDevice,
  type MicInfo,
} from "@/lib/mic";
import { Voiceprint } from "@/components/Icons";
import PageHead from "@/components/PageHead";
import Reveal from "@/components/motion/Reveal";
import Title from "@/components/motion/Title";
import { mulberry32 } from "@/lib/seismo";

type Engine = "server" | "browser" | "none";

type FileStatus =
  | { kind: "idle" }
  | { kind: "running"; file: string; done?: number; total?: number }
  | { kind: "done"; transcript: Transcript; engine: Engine; ms?: number }
  | { kind: "error"; detail: string };

type MicState = "off" | "starting" | "on" | "stopping";

interface Line {
  at: number;
  text: string;
}

/** The server's own upload cap, and an hour of audio for the browser:
 *  an hour at 16 kHz is 230 MB of samples in a tab, and past that a phone
 *  runs out of memory before Whisper runs out of patience. */
const MAX_FILE_BYTES = 200 * 2 ** 20;
const MAX_BROWSER_SECONDS = 60 * 60;

/** The visitor's microphone choices, kept in this browser between visits. */
const MIC_KEY = "tremor.mic.device";
const PROCESSING_KEY = "tremor.mic.processing";

type Permission = "granted" | "denied" | "prompt" | "unknown";

/**
 * Live transcription, two ways in, on one of two engines.
 *
 * RUN LOCALLY, the server does the work: the same faster-whisper connector
 * the study uses, fed three-second chunks of 16 kHz PCM from an
 * AudioWorklet, returning each chunk's words and measured acoustics.
 *
 * ON THE HOSTED BUILD the server does not transcribe: it has a tenth of a
 * CPU, and an open Whisper endpoint is a stranger's button for spending
 * someone else's money. There Whisper runs in the visitor's own browser,
 * in a worker, on WebAssembly (lib/asr/). The audio never leaves the
 * device, the model downloads once and stays cached, and the page says
 * plainly that it is a smaller Whisper than the study's.
 *
 * WHAT THE NUMBERS ARE. Level, f0 and voiced share are measurements of the
 * audio, and that is all they are. The product's stress score is a
 * within-call difference — a speaker's Q&A against their own prepared
 * remarks — so it cannot exist for a microphone that has heard one of the
 * two. The panel says so rather than showing a number that would be read as
 * one, because a live "stress: 0.42" would be the most believable lie this
 * interface could tell.
 */
export default function LiveView() {
  const [status, setStatus] = useState<FileStatus>({ kind: "idle" });
  const [over, setOver] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const startedAt = useRef<number>(0);
  const [elapsed, setElapsed] = useState(0);

  // Asked once, before anything is offered: which engine this build has.
  const [mode, setMode] = useState<Mode | null>(null);
  const [supported, setSupported] = useState(true);
  useEffect(() => {
    setSupported(engineSupported());
    let cancelled = false;
    getMode()
      .then((m) => !cancelled && setMode(m))
      .catch(() => !cancelled && setMode(null));
    return () => {
      cancelled = true;
    };
  }, []);
  const engine: Engine = mode !== null && !mode.transcription ? (supported ? "browser" : "none") : "server";
  const browser = engine === "browser";
  const offline = engine === "none";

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
  /** Browser engine: seconds recorded so far, and the whole session's sums. */
  const clockAt = useRef(0);
  const session = useRef<Stats>(emptyStats());
  const listening = useRef(false);

  // The real device: which input, whether the browser cleans it up, what
  // the site is allowed, and what the recorder actually opened.
  const [devices, setDevices] = useState<InputDevice[]>([]);
  const [deviceId, setDeviceId] = useState<string | undefined>(undefined);
  const [processing, setProcessing] = useState(true);
  const [permission, setPermission] = useState<Permission>("unknown");
  const [micInfo, setMicInfo] = useState<MicInfo | null>(null);
  const refreshDevices = useRef<() => Promise<void>>(async () => undefined);
  useEffect(() => {
    const md = typeof navigator !== "undefined" ? navigator.mediaDevices : undefined;
    let alive = true;
    const saved = localStorage.getItem(MIC_KEY);
    setProcessing(localStorage.getItem(PROCESSING_KEY) !== "0");
    const refresh = async () => {
      if (!md?.enumerateDevices) return;
      const list = (await md.enumerateDevices())
        .filter((d) => d.kind === "audioinput")
        .map((d) => ({ deviceId: d.deviceId, label: d.label }));
      if (!alive) return;
      setDevices(list);
      setDeviceId((prev) => chooseInput(list, prev ?? saved));
    };
    refreshDevices.current = refresh;
    void refresh();
    md?.addEventListener?.("devicechange", refresh);
    let status: PermissionStatus | null = null;
    navigator.permissions
      ?.query({ name: "microphone" as PermissionName })
      .then((s) => {
        if (!alive) return;
        status = s;
        setPermission(s.state);
        s.onchange = () => {
          setPermission(s.state);
          void refresh();
        };
      })
      .catch(() => undefined); // Firefox before 131 cannot be asked
    return () => {
      alive = false;
      md?.removeEventListener?.("devicechange", refresh);
      if (status) status.onchange = null;
    };
  }, []);

  // Inputs the visitor can pick. Before permission the browser lists them
  // without ids or names, and the default and Windows' "communications"
  // aliases repeat a real device, so neither is offered twice.
  const choices = devices.filter((d) => d.deviceId && d.deviceId !== "default" && d.deviceId !== "communications");

  // The browser engine's progress, and its transcript lines as they land.
  const [engineState, setEngineState] = useState<EngineState | null>(null);
  useEffect(() => {
    if (!browser) return;
    const asr = browserAsr();
    setEngineState({ ...asr.state });
    return asr.subscribe((m) => {
      setEngineState({ ...asr.state });
      if (m.type === "text" && listening.current) {
        setLines((prev) => [...prev, { at: m.at, text: m.text }]);
      }
      if (m.type === "error" && m.id === undefined && listening.current) setMicError(m.message);
    });
  }, [browser]);

  const tickFrom = () => {
    startedAt.current = Date.now();
    setElapsed(0);
    return window.setInterval(() => setElapsed(Math.round((Date.now() - startedAt.current) / 1000)), 1000);
  };

  const runOnServer = useCallback(async (file: File) => {
    setStatus({ kind: "running", file: file.name });
    const tick = tickFrom();
    try {
      setStatus({ kind: "done", transcript: await transcribe(file), engine: "server" });
    } catch (err) {
      setStatus({ kind: "error", detail: describe(err, "transcription failed") });
    } finally {
      window.clearInterval(tick);
    }
  }, []);

  const runInBrowser = useCallback(async (file: File) => {
    if (file.size > MAX_FILE_BYTES) {
      setStatus({ kind: "error", detail: `${file.name} is over 200 MB` });
      return;
    }
    setStatus({ kind: "running", file: file.name });
    const tick = tickFrom();
    try {
      const asr = browserAsr();
      asr.load(); // the download overlaps the decode
      const bytes = await file.arrayBuffer();
      const sha = hex(await crypto.subtle.digest("SHA-256", bytes));
      const audio = await decode16k(bytes).catch(() => {
        throw new Error(`this browser could not decode ${file.name}; try WAV or MP3`);
      });
      const seconds = audio.length / 16_000;
      if (seconds > MAX_BROWSER_SECONDS) {
        throw new Error(`${file.name} is ${Math.round(seconds / 60)} minutes; the in-browser engine takes up to 60`);
      }
      const { windows, ms } = await asr.transcribeFile(audio, (_w, done, total) =>
        setStatus({ kind: "running", file: file.name, done, total }),
      );
      const utterances = windows
        .filter((w) => w.text)
        .map((w) => ({ start: w.start, end: w.end, text: w.text, words: [] }));
      setStatus({
        kind: "done",
        engine: "browser",
        ms,
        transcript: {
          model: asr.model.id,
          language: "en",
          duration_s: seconds,
          audio_sha256: sha,
          n_utterances: utterances.length,
          n_words: utterances.reduce((n, u) => n + countWords(u.text), 0),
          utterances,
        },
      });
    } catch (err) {
      setStatus({ kind: "error", detail: describe(err, "transcription failed") });
    } finally {
      window.clearInterval(tick);
    }
  }, []);

  const run = browser ? runInBrowser : runOnServer;

  const startOnServer = useCallback(async () => {
    const s = await listenStart();
    sessionId.current = s.session_id;
    return new MicRecorder(
      {
        onLevel: setLevel,
        onError: setMicError,
        onChunk: (pcm, seconds) => {
          const id = sessionId.current;
          if (!id) return;
          setHeard((h) => h + seconds);
          inFlight.current += 1;
          listenChunk(id, pcm)
            .then((res) => {
              setAcoustics(res.acoustics);
              if (res.text.trim()) {
                setLines((prev) => [...prev, { at: Math.max(0, res.elapsed_s - seconds), text: res.text.trim() }]);
              }
            })
            .catch((err: unknown) => setMicError(describe(err, "a chunk was dropped")))
            .finally(() => {
              inFlight.current -= 1;
            });
        },
      },
      s.chunk_seconds,
    );
  }, []);

  const startInBrowser = useCallback(() => {
    const asr = browserAsr();
    asr.load();
    clockAt.current = 0;
    session.current = emptyStats();
    return new MicRecorder(
      {
        onLevel: setLevel,
        onError: setMicError,
        onChunk: (_pcm, seconds, samples) => {
          // Measured here, before the worker sees it, so the readouts stay
          // live while a slow device is busy inside a model call.
          const stats = measure(samples);
          session.current = merge(session.current, stats);
          const reading = toAcoustics(stats);
          setAcoustics(reading);
          const at = clockAt.current;
          clockAt.current += seconds;
          setHeard(clockAt.current);
          if (shouldTranscribe(reading.voiced_fraction)) asr.push(samples, at, seconds, reading.voiced_fraction);
        },
      },
      3,
    );
  }, []);

  const startMic = useCallback(async () => {
    setMicError(null);
    setMic("starting");
    setLines([]);
    setAcoustics(null);
    setHeard(0);
    setMicInfo(null);
    try {
      const rec = browser ? startInBrowser() : await startOnServer();
      listening.current = true;
      setMicInfo(await rec.start({ deviceId, processing }));
      recorder.current = rec;
      setMic("on");
      // Names and ids appear only once permission is granted.
      void refreshDevices.current();
    } catch (err) {
      listening.current = false;
      setMic("off");
      setMicError(describe(err, "could not open the microphone"));
    }
  }, [browser, startInBrowser, startOnServer, deviceId, processing]);

  const stopMic = useCallback(async () => {
    setMic("stopping");
    try {
      await recorder.current?.stop();
      recorder.current = null;
      if (browser) {
        // The whole session's readout, then wait for the last words.
        setAcoustics(toAcoustics(session.current));
        await browserAsr().flush();
      } else {
        const id = sessionId.current;
        sessionId.current = null;
        if (id) setAcoustics((await listenStop(id)).acoustics);
      }
    } catch (err) {
      setMicError(describe(err, "the session did not close cleanly"));
    } finally {
      listening.current = false;
      setLevel(-120);
      setMic("off");
    }
  }, [browser]);

  // A tab closed mid-recording would otherwise leave the track live and the
  // server session resident until it is swept.
  useEffect(() => {
    return () => {
      listening.current = false;
      void recorder.current?.stop();
      recorder.current = null;
    };
  }, []);

  const meter = Math.max(0, Math.min(1, (level + 60) / 60));
  const loadingModel = browser && engineState?.phase === "loading";

  return (
    <div className="view">
      <PageHead
        seed={23}
        frame={{ origin: "0% 100%", zoom: 1.9 }}
        eyebrow={browser ? "Live · Whisper in your browser" : "Live · faster-whisper on this machine"}
        title="Listen, or transcribe a call"
        lede={
          browser ? (
            <p>
              On this hosted site Whisper runs inside your browser, on your own device. No audio is
              uploaded, to this server or anywhere else. It is a smaller model than the study&rsquo;s
              faster-whisper on a server, so expect a rougher transcript.
            </p>
          ) : (
            <p>
              Both paths run faster-whisper locally through the same connector the study uses, so
              the platform and the research share one model, one cache and one set of settings.
              Nothing is uploaded anywhere, and live audio is never written to disk.
            </p>
          )
        }
      >
        {browser && engineState ? <EngineCard state={engineState} /> : null}
        {offline ? (
          <div className="offline">
            <span className="tag">Hosted build · this browser can&rsquo;t run it</span>
            <p>
              The hosted site transcribes in your browser, which needs Web Workers and WebAssembly.
              This browser exposes neither. A current Chrome, Edge, Firefox or Safari will, or run{" "}
              <code>python scripts/run_platform.py</code> for the full tool.
            </p>
          </div>
        ) : null}
      </PageHead>

      <section className="workband">
        <div className="inner">
          {/* ---- microphone ---- */}
          <Reveal className={offline ? "instr instr--offline" : "instr"}>
            <Oscillo level={meter} state={offline ? "offline" : mic === "on" ? "on" : "idle"} />

            {offline ? null : (
              <div className="micset">
                <label className="micset__pick">
                  <span>Microphone</span>
                  <select
                    value={deviceId ?? ""}
                    disabled={mic !== "off"}
                    onChange={(e) => {
                      const v = e.target.value || undefined;
                      setDeviceId(v);
                      if (v) localStorage.setItem(MIC_KEY, v);
                      else localStorage.removeItem(MIC_KEY);
                    }}
                  >
                    <option value="">System default</option>
                    {choices.map((d, i) => (
                      <option key={d.deviceId} value={d.deviceId}>
                        {inputLabel(d, i)}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="micset__toggle">
                  <input
                    type="checkbox"
                    checked={processing}
                    disabled={mic !== "off"}
                    onChange={(e) => {
                      setProcessing(e.target.checked);
                      localStorage.setItem(PROCESSING_KEY, e.target.checked ? "1" : "0");
                    }}
                  />
                  <span>
                    Voice processing <em>echo and noise reduction · off to capture this device&rsquo;s speakers</em>
                  </span>
                </label>
                <p className="micset__state" aria-live="polite">
                  {micState(micInfo, permission, choices.length)}
                </p>
              </div>
            )}

            <div className="instr__bar">
              <button
                type="button"
                className={mic === "on" ? "rec__btn rec__btn--on" : "rec__btn"}
                onClick={() => (mic === "on" ? void stopMic() : void startMic())}
                disabled={offline || mic === "starting" || mic === "stopping"}
                aria-pressed={mic === "on"}
              >
                <span className="rec__dot" aria-hidden="true" />
                {offline
                  ? "Microphone unavailable here"
                  : mic === "on"
                    ? "Stop listening"
                    : mic === "starting"
                      ? "Opening the microphone…"
                      : mic === "stopping"
                        ? "Finishing the last words…"
                        : "Start listening"}
              </button>
              <span className="instr__meta mono-nums">
                {level <= -120 ? "–∞" : level.toFixed(0)} dBFS
              </span>
              <span className="instr__meta mono-nums">{clock(heard)}</span>
            </div>

            {micError ? (
              <p className="instr__err">{micError}</p>
            ) : offline ? null : browser ? (
              <p className="instr__hint">
                {loadingModel && mic === "on"
                  ? `Listening. The model is still downloading (${downloadText(engineState)}); words will appear once it is in, from the start of the recording.`
                  : "Three-second chunks at 16 kHz, transcribed on this device. A slower device sends what has piled up as one batch, so words can arrive in bursts, but it never falls further behind."}
              </p>
            ) : (
              <p className="instr__hint">
                Three-second chunks, 16 kHz mono. Whisper runs below realtime on CPU, so words
                arrive a beat behind the speaker.
              </p>
            )}

            <div className="figs figs--sm">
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

            <p className="instr__caveat">
              <b>These are measurements, not a score.</b> The stress number this platform reports
              is a within-call difference — a speaker&rsquo;s Q&amp;A against their own prepared
              remarks, z-scored across the panel. A microphone has heard one stretch of speech and
              no baseline, so there is nothing here to difference. Showing a live
              &ldquo;stress&rdquo; figure would be inventing one.
            </p>

            {lines.length > 0 ? (
              <div className="feed rec__feed" aria-live="polite">
                {lines.map((l, i) => (
                  <div className="feed__line" key={`${l.at}-${i}`}>
                    <span className="feed__t data-sm">{clock(l.at)}</span>
                    <span className="feed__text">{l.text}</span>
                  </div>
                ))}
              </div>
            ) : null}
          </Reveal>

          {/* ---- file ---- */}
          <div className="split">
            <div className="split__head">
              <p className="chapter__n">
                <span className="mono-nums">02</span>
                <span>A whole recording</span>
              </p>
              <Title className="chapter__title" text="Or run a whole call" />
              <Reveal delay={0.15} y={12}>
                <p className="chapter__lede">
                  {browser
                    ? "Whole call in, whole transcript out, decoded and transcribed on this device in thirty-second windows. The file is never uploaded."
                    : "Whole call in, whole transcript out, cached by content hash so the same bytes a second time return at once."}
                </p>
              </Reveal>
            </div>

            <Reveal delay={0.1}>
              <div
                className={offline ? "drop drop--offline" : "drop"}
                data-over={over}
                onDragOver={(e) => {
                  e.preventDefault();
                  if (!offline) setOver(true);
                }}
                onDragLeave={() => setOver(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setOver(false);
                  const file = e.dataTransfer.files?.[0];
                  if (file && !offline && status.kind !== "running") void run(file);
                }}
              >
                <Voiceprint live={status.kind === "running"} />
                <p className="drop__text">
                  {offline
                    ? "This browser can't decode and transcribe a recording here."
                    : "Drop a call recording here, or choose a file."}
                </p>
                <p className="drop__formats mono-nums">
                  {browser
                    ? "WAV · MP3 · M4A · FLAC · OGG · WebM, as your browser decodes them · up to 60 min"
                    : "WAV · MP3 · M4A · FLAC · OGG · WebM · MP4 · up to 200 MB"}
                </p>
                <input
                  ref={input}
                  type="file"
                  accept=".wav,.mp3,.m4a,.flac,.ogg,.opus,.webm,.mp4,.aac"
                  hidden
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    e.target.value = "";
                    if (file) void run(file);
                  }}
                />
                <button
                  type="button"
                  className="cta cta--solid"
                  onClick={() => input.current?.click()}
                  disabled={offline || status.kind === "running"}
                >
                  {status.kind === "running" ? "Transcribing…" : "Choose a recording"}
                </button>
              </div>
            </Reveal>
          </div>

          {status.kind === "running" ? (
            <div className="notice" role="status">
              <span className="eyebrow eyebrow--quiet">
                <i aria-hidden="true" />
                Running
              </span>
              <p>
                {browser
                  ? status.total
                    ? `${status.file}: window ${status.done} of ${status.total}, ${elapsed}s elapsed. Each window is thirty seconds of audio, transcribed on this device.`
                    : `${status.file}: ${loadingModel ? `downloading the model (${downloadText(engineState)})` : "decoding"}, ${elapsed}s elapsed.`
                  : `${status.file}: ${elapsed}s elapsed. Whisper runs below realtime on CPU, so a full call takes minutes. The same file a second time is a cache hit and returns at once.`}
              </p>
            </div>
          ) : null}

          {status.kind === "error" ? (
            <div className="notice notice--err" role="alert">
              <span className="eyebrow eyebrow--quiet">
                <i aria-hidden="true" />
                Could not transcribe
              </span>
              <p>{status.detail}</p>
            </div>
          ) : null}

          {status.kind === "done" ? <Result transcript={status.transcript} engine={status.engine} ms={status.ms} /> : null}
        </div>
      </section>
    </div>
  );
}

/** One line on the microphone: what is open, or what the visitor needs to know first. */
function micState(info: MicInfo | null, permission: Permission, inputs: number): string {
  if (info) {
    const into =
      info.graphRate === 16_000 ? "resampled to 16 kHz by the browser" : `${info.graphRate / 1000} kHz, resampled to 16 kHz here`;
    const from = info.deviceRate ? `${info.deviceRate / 1000} kHz in, ` : "";
    return `${info.label || "Microphone"} · ${from}${into} · processing ${info.processing ? "on" : "off"}, gain control off`;
  }
  if (permission === "denied") {
    return "The microphone is blocked for this site. Allow it from the icon left of the address bar, then press Start.";
  }
  if (permission === "granted") {
    return inputs ? `${inputs} input${inputs === 1 ? "" : "s"} on this device. Automatic gain stays off, so Level is the voice, not the browser's volume control.` : "Allowed. Using the system default input.";
  }
  return "Your browser asks for the microphone when you press Start. Device names appear once you allow it.";
}

function downloadText(state: EngineState | null): string {
  if (!state || !state.total) return "starting";
  const mb = (b: number) => Math.round(b / 2 ** 20);
  return `${Math.round((state.loaded / state.total) * 100)}%, ${mb(state.loaded)} of ${mb(state.total)} MB`;
}

/** Which model, where it runs, and how far its download has got. */
function EngineCard({ state }: { state: EngineState }) {
  const pct = state.total ? Math.min(100, (state.loaded / state.total) * 100) : 0;
  return (
    <div className="engine" aria-live="polite">
      <span className="tag">Hosted build · runs on your device</span>
      <p className="engine__line">
        <b>{state.model.label}</b>
        <span>WebAssembly · 8-bit</span>
        <span>
          {state.phase === "idle"
            ? `about ${state.model.approxMb} MB, downloaded once when you start, then cached`
            : state.phase === "loading"
              ? `downloading ${downloadText(state)}`
              : state.phase === "ready"
                ? `ready${state.loadMs ? `, loaded in ${(state.loadMs / 1000).toFixed(1)}s` : ""}`
                : (state.error ?? "failed to load")}
        </span>
      </p>
      {state.phase === "loading" ? (
        <span className="engine__bar" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(pct)} aria-label="Model download">
          <i style={{ width: `${pct}%` }} />
        </span>
      ) : null}
      <p className="engine__note">
        Weights come from Hugging Face; the runtime is served by this site. Audio stays in this tab.
      </p>
    </div>
  );
}

function describe(err: unknown, fallback: string): string {
  if (err instanceof ApiError) return `${err.message} (HTTP ${err.status})`;
  if (err instanceof DOMException) return micErrorMessage(err.name, err.message);
  return err instanceof Error ? err.message : fallback;
}

function clock(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

/** One fixed silhouette for the bars, so the instrument has a shape at rest. */
const PROFILE = (() => {
  const rand = mulberry32(2026);
  return Array.from({ length: 72 }, (_, i) => {
    const x = i / 71;
    const hump = Math.sin(Math.PI * x) ** 0.8;
    return Number((0.18 + 0.82 * hump * (0.45 + rand() * 0.55)).toFixed(3));
  });
})();

/**
 * The instrument: the product's voiceprint mark, scaled up into the meter.
 *
 * At rest the bars breathe slowly, so the screen reads as ready rather than
 * dead. Listening, every bar scales with the input level through one custom
 * property on the container, which is the only thing that changes per
 * update: the browser rescales the bars on the compositor and no bar
 * re-renders. Where nothing can listen the bars lie flat and dim, because
 * the instrument should not pretend otherwise.
 */
function Oscillo({ level, state }: { level: number; state: "idle" | "on" | "offline" }) {
  return (
    <div
      className={`osc osc--${state}`}
      style={{ ["--lvl" as string]: state === "on" ? Math.max(0.06, level).toFixed(3) : "1" }}
      aria-hidden="true"
    >
      {PROFILE.map((p, i) => (
        <i key={i} style={{ ["--p" as string]: p, ["--d" as string]: `${(i % 12) * 0.11}s` }} />
      ))}
    </div>
  );
}

function Readout({ label, value, unit }: { label: string; value: string; unit: string }) {
  return (
    <div className="fig">
      <span className="fig__rule fig__rule--static" aria-hidden="true" />
      <span className="fig__label">{label}</span>
      <span className="fig__value mono-nums">{value}</span>
      <span className="fig__foot">{unit}</span>
    </div>
  );
}

function Result({ transcript, engine, ms }: { transcript: Transcript; engine: Engine; ms?: number }) {
  const here = engine === "browser";
  return (
    <div className="result">
      <div className="figs figs--sm">
        <Readout
          label="Model"
          value={transcript.model.split("/")[1] ?? transcript.model}
          unit={here ? `in this browser${ms ? `, ${(ms / 1000).toFixed(0)}s` : ""}` : transcript.model}
        />
        <Readout label="Audio" value={`${Math.round(transcript.duration_s)}s`} unit="decoded at 16 kHz mono" />
        <Readout
          label="Words"
          value={String(transcript.n_words)}
          unit={here ? "counted from the text" : "all with timings"}
        />
        <Readout
          label="Language"
          value={(transcript.language ?? "–").toUpperCase()}
          unit={here ? "an English-only model" : "detected by the model"}
        />
      </div>

      <Title className="chapter__title result__title" text="Transcript" />
      <p className="result__hash mono-nums">
        {here
          ? `sha256 ${transcript.audio_sha256.slice(0, 16)}… of the file you chose. It was read in this tab and never uploaded.`
          : `sha256 ${transcript.audio_sha256.slice(0, 16)}… — the cache key, so this call is never transcribed twice`}
      </p>

      <div className="feed">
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
