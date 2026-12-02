/* The transcription worker: Whisper on WebAssembly, off the main thread.

   Only the model lives here. The decisions it follows (batching, windows,
   text cleanup) are in engine.ts, tested; the acoustic readouts are
   computed on the main thread before audio is ever posted, so the meters
   stay live while a slow device is busy inside a model call.

   ONE LANE. Live batches and whole-file windows go through a single
   promise chain, because the runtime has one thread: two model calls at
   once would not run in parallel, they would just both run slowly. */

import { env, pipeline } from "@huggingface/transformers";
import {
  BATCH_MAX_SECONDS,
  SAMPLE_RATE,
  cleanText,
  isFiller,
  takeBatch,
  windows,
  type FromWorker,
  type Pending,
  type ToWorker,
} from "./engine";

type Output = { text: string } | { text: string }[];
type Asr = (audio: Float32Array) => Promise<Output>;

const scope = self as unknown as {
  postMessage: (message: FromWorker) => void;
  addEventListener: (type: "message", fn: (event: MessageEvent<ToWorker>) => void) => void;
  crossOriginIsolated?: boolean;
};
const send = (m: FromWorker) => scope.postMessage(m);

// Weights come from the Hugging Face hub and are cached by the browser.
// Nothing is looked for on this site, which serves no model files.
env.allowLocalModels = false;

let asr: Promise<Asr> | null = null;
let queue: Pending[] = [];
let lane: Promise<void> = Promise.resolve();
let scheduled = false;
let flushWanted = false;

function describe(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

function load(msg: Extract<ToWorker, { type: "load" }>): void {
  if (asr) return;
  const wasm = env.backends.onnx.wasm;
  if (wasm) {
    // The runtime from this site rather than its default CDN, and one
    // thread unless the page is cross-origin isolated (it is not).
    wasm.wasmPaths = msg.wasm;
    wasm.numThreads = scope.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  }
  const t0 = performance.now();
  const loading = pipeline("automatic-speech-recognition", msg.model.id, {
    dtype: msg.model.dtype,
    device: "wasm",
    progress_callback: (p: { status: string; loaded?: number; total?: number }) => {
      if (p.status === "progress_total" && p.total) send({ type: "progress", loaded: p.loaded ?? 0, total: p.total });
    },
  }).then((pipe) => {
    send({ type: "ready", model: msg.model.id, ms: Math.round(performance.now() - t0) });
    return pipe as unknown as Asr;
  });
  asr = loading;
  loading.catch((err: unknown) => {
    // Forget the failed load so the next start can try again, and release
    // anyone waiting on a flush.
    asr = null;
    queue = [];
    send({ type: "error", message: `could not load the model: ${describe(err)}` });
    if (flushWanted) {
      flushWanted = false;
      send({ type: "idle" });
    }
  });
}

const textOf = (out: Output) => cleanText(Array.isArray(out) ? out.map((o) => o.text).join(" ") : out.text);

/** Run the next batch on the lane. Scheduled as a macrotask so chunks that
 *  arrived during the last model call are in the queue before it is read. */
function schedule(): void {
  if (scheduled) return;
  scheduled = true;
  setTimeout(() => {
    scheduled = false;
    lane = lane.then(drainOnce);
  }, 0);
}

async function drainOnce(): Promise<void> {
  if (!asr) {
    if (flushWanted && queue.length === 0) {
      flushWanted = false;
      send({ type: "idle" });
    }
    return;
  }
  let pipe: Asr;
  try {
    pipe = await asr;
  } catch {
    return; // the load's own handler has reported it
  }
  const { batch, rest } = takeBatch(queue, BATCH_MAX_SECONDS);
  queue = rest;
  if (batch) {
    const t0 = performance.now();
    try {
      const text = textOf(await pipe(batch.audio));
      // Stock filler from mostly-quiet audio is Whisper filling silence,
      // not someone speaking; it is dropped rather than shown as words.
      if (text && !isFiller(text, batch.voiced)) {
        send({ type: "text", at: batch.at, seconds: batch.seconds, text, ms: Math.round(performance.now() - t0) });
      }
    } catch (err) {
      send({ type: "error", message: `a batch failed: ${describe(err)}` });
    }
  }
  if (queue.length) schedule();
  else if (flushWanted) {
    flushWanted = false;
    send({ type: "idle" });
  }
}

async function transcribeFile(id: number, audio: Float32Array): Promise<void> {
  if (!asr) {
    send({ type: "error", id, message: "the model is not loaded" });
    return;
  }
  try {
    const pipe = await asr;
    const parts = windows(audio.length);
    const t0 = performance.now();
    for (let i = 0; i < parts.length; i++) {
      const w = parts[i]!;
      const text = textOf(await pipe(audio.subarray(w.start, w.end)));
      send({
        type: "file-progress",
        id,
        done: i + 1,
        total: parts.length,
        start: w.start / SAMPLE_RATE,
        end: w.end / SAMPLE_RATE,
        text,
      });
    }
    send({ type: "file-done", id, ms: Math.round(performance.now() - t0) });
  } catch (err) {
    send({ type: "error", id, message: describe(err) });
  }
}

scope.addEventListener("message", (event) => {
  const msg = event.data;
  switch (msg.type) {
    case "load":
      load(msg);
      return;
    case "chunk":
      queue.push({ audio: msg.audio, at: msg.at, seconds: msg.seconds, voiced: msg.voiced });
      schedule();
      return;
    case "flush":
      flushWanted = true;
      schedule();
      return;
    case "file":
      lane = lane.then(() => transcribeFile(msg.id, msg.audio));
      return;
  }
});
