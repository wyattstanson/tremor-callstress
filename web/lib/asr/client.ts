/* The main thread's handle on the transcription worker.

   One instance for the whole page: the model is tens of megabytes and a
   few seconds to initialise, so it is loaded once and kept, and leaving the
   Live tab and coming back does not pay for it again. The worker is created
   on first use, never at page load, so a visitor who never opens Live never
   downloads a byte of it. */

import { resampleTo16k } from "../mic.ts";
import {
  mixdown,
  ortPaths,
  pickModel,
  type DeviceHints,
  type FromWorker,
  type ModelSpec,
  type ToWorker,
} from "./engine.ts";

export type Phase = "idle" | "loading" | "ready" | "error";

export interface EngineState {
  phase: Phase;
  model: ModelSpec;
  /** Bytes, from the library's own download accounting. */
  loaded: number;
  total: number;
  loadMs?: number;
  error?: string;
}

export interface FileWindow {
  start: number;
  end: number;
  text: string;
}

type Listener = (message: FromWorker) => void;

/** Whether this browser can run the engine at all. */
export function engineSupported(): boolean {
  return typeof Worker !== "undefined" && typeof WebAssembly === "object" && typeof OfflineAudioContext !== "undefined";
}

function hints(): DeviceHints {
  const nav = navigator as Navigator & { deviceMemory?: number };
  const mobile =
    /Android|iPhone|iPad|iPod|Mobile/i.test(nav.userAgent) ||
    (typeof matchMedia !== "undefined" && matchMedia("(pointer: coarse)").matches);
  return { memoryGb: nav.deviceMemory, cores: nav.hardwareConcurrency || undefined, mobile };
}

class BrowserAsr {
  readonly model: ModelSpec;
  state: EngineState;
  private worker: Worker | null = null;
  private listeners = new Set<Listener>();
  private nextId = 1;

  constructor() {
    this.model = pickModel(hints());
    this.state = { phase: "idle", model: this.model, loaded: 0, total: 0 };
  }

  subscribe(fn: Listener): () => void {
    this.listeners.add(fn);
    return () => {
      this.listeners.delete(fn);
    };
  }

  /** Start the download if it has not started. Safe to call repeatedly;
   *  after a failure it tries again. */
  load(): void {
    if (this.state.phase === "loading" || this.state.phase === "ready") return;
    this.state = { phase: "loading", model: this.model, loaded: 0, total: 0 };
    this.post({
      type: "load",
      model: this.model,
      // Decided here, not in the worker: a worker's navigator has no
      // vendor, so Safari cannot be told apart from inside it.
      wasm: ortPaths(new URL("/ort/", location.href).href, navigator.userAgent, navigator.vendor ?? "", "gpu" in navigator),
    });
    this.emit({ type: "progress", loaded: 0, total: 0 });
  }

  /** One chunk of 16 kHz mono audio, `at` seconds into the recording, with
   *  its voiced share so the worker can tell filler from speech. */
  push(samples: Float32Array, at: number, seconds: number, voiced: number): void {
    this.load();
    const audio = new Float32Array(samples); // a copy, so the buffer can be transferred
    this.post({ type: "chunk", audio, at, seconds, voiced }, [audio.buffer]);
  }

  /** Resolves once every chunk sent so far has been transcribed. */
  flush(): Promise<void> {
    return new Promise((resolve) => {
      const off = this.subscribe((m) => {
        if (m.type === "idle" || (m.type === "error" && m.id === undefined && this.state.phase === "error")) {
          off();
          resolve();
        }
      });
      this.post({ type: "flush" });
    });
  }

  /** A whole recording, transcribed in thirty-second windows. */
  transcribeFile(audio: Float32Array, onWindow: (w: FileWindow, done: number, total: number) => void) {
    this.load();
    const id = this.nextId++;
    return new Promise<{ windows: FileWindow[]; ms: number }>((resolve, reject) => {
      const out: FileWindow[] = [];
      const off = this.subscribe((m) => {
        if (m.type === "file-progress" && m.id === id) {
          const w = { start: m.start, end: m.end, text: m.text };
          out.push(w);
          onWindow(w, m.done, m.total);
        } else if (m.type === "file-done" && m.id === id) {
          off();
          resolve({ windows: out, ms: m.ms });
        } else if (m.type === "error" && (m.id === id || (m.id === undefined && this.state.phase === "error"))) {
          off();
          reject(new Error(m.message));
        }
      });
      this.post({ type: "file", id, audio }, [audio.buffer]);
    });
  }

  private ensure(): Worker {
    if (!this.worker) {
      this.worker = new Worker(new URL("./whisper.worker.ts", import.meta.url), { type: "module" });
      this.worker.onmessage = (e: MessageEvent<FromWorker>) => this.receive(e.data);
      this.worker.onerror = (e) => {
        e.preventDefault();
        this.receive({ type: "error", message: e.message || "the transcription worker failed to start" });
      };
    }
    return this.worker;
  }

  private post(message: ToWorker, transfer: Transferable[] = []): void {
    this.ensure().postMessage(message, transfer);
  }

  private receive(m: FromWorker): void {
    if (m.type === "progress" && this.state.phase === "loading") {
      this.state = { ...this.state, loaded: m.loaded, total: m.total };
    } else if (m.type === "ready") {
      this.state = { ...this.state, phase: "ready", loadMs: m.ms };
    } else if (m.type === "error" && m.id === undefined && this.state.phase === "loading") {
      this.state = { ...this.state, phase: "error", error: m.message };
    }
    this.emit(m);
  }

  private emit(m: FromWorker): void {
    for (const fn of [...this.listeners]) fn(m);
  }
}

let instance: BrowserAsr | null = null;

export function browserAsr(): BrowserAsr {
  instance ??= new BrowserAsr();
  return instance;
}

/**
 * A recording file to 16 kHz mono, decoded by the browser itself.
 *
 * Asked for at 16 kHz so the browser's own resampler does the work; where a
 * browser refuses that rate for an offline context, it decodes at its
 * default and the linear resampler the microphone uses covers the rest.
 */
export async function decode16k(bytes: ArrayBuffer): Promise<Float32Array> {
  let ctx: OfflineAudioContext;
  try {
    ctx = new OfflineAudioContext(1, 1, 16_000);
  } catch {
    ctx = new OfflineAudioContext(1, 1, 44_100);
  }
  const buf = await ctx.decodeAudioData(bytes.slice(0));
  const channels = Array.from({ length: buf.numberOfChannels }, (_, c) => buf.getChannelData(c));
  return resampleTo16k(mixdown(channels), buf.sampleRate);
}
