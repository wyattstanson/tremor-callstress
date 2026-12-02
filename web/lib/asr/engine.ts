/* The rules of the in-browser transcription engine, kept pure.

   On the hosted build the server does not run Whisper: a free instance has
   a tenth of a CPU, and an open transcription endpoint spends whoever hosts
   it. So the hosted Live page runs Whisper in the visitor's own browser,
   in a worker, on WebAssembly. Everything that decides how is here, where
   it can be tested without a browser: which model a device gets, which
   runtime file loads, how waiting audio is batched, how a long recording is
   windowed and what is stripped from the model's output. The worker and
   its client only carry messages. */

/* ---- models ------------------------------------------------------------- */

export interface ModelSpec {
  id: string;
  label: string;
  /** 8-bit weights: the WebAssembly runtime's fast path, and the smallest. */
  dtype: "q8";
  /** Download size of the encoder and decoder at that dtype, rounded. */
  approxMb: number;
}

/** English-only checkpoints: the panel is US earnings calls. Sizes are the
 *  q8 encoder plus decoder as published on the Hugging Face hub. */
export const MODELS = {
  base: { id: "onnx-community/whisper-base.en", label: "Whisper base.en", dtype: "q8", approxMb: 73 },
  tiny: { id: "onnx-community/whisper-tiny.en", label: "Whisper tiny.en", dtype: "q8", approxMb: 39 },
} as const satisfies Record<string, ModelSpec>;

export interface DeviceHints {
  /** navigator.deviceMemory, in GB. Chromium only; undefined elsewhere. */
  memoryGb?: number;
  cores?: number;
  /** A touch-first device: a phone or tablet. */
  mobile: boolean;
}

/**
 * base.en on a desktop, tiny.en on anything small.
 *
 * Without cross-origin isolation the runtime has one thread, so the model
 * has to fit a single core's budget. base.en keeps up on a laptop; on a
 * phone it falls behind the speaker, and tiny.en at half the download is
 * the one that stays close to live.
 */
export function pickModel(d: DeviceHints): ModelSpec {
  if (d.mobile) return MODELS.tiny;
  if (d.memoryGb !== undefined && d.memoryGb < 4) return MODELS.tiny;
  if (d.cores !== undefined && d.cores < 4) return MODELS.tiny;
  return MODELS.base;
}

/* ---- the runtime file --------------------------------------------------- */

/**
 * Safari before 26, by the same test transformers.js uses. It has to run on
 * the main thread: a worker's navigator has no `vendor`, so the library's
 * own check, run inside the worker, would always say "not Safari".
 */
export function safariBelow26(userAgent: string, vendor: string): boolean {
  const isSafari =
    vendor.indexOf("Apple") > -1 &&
    !/CriOS|FxiOS|EdgiOS|OPiOS|mercury|brave/i.test(userAgent) &&
    !userAgent.includes("Chrome") &&
    !userAgent.includes("Android");
  if (!isSafari) return false;
  const m = /Version\/(\d+)/.exec(userAgent);
  return m ? Number(m[1]) < 26 : false;
}

/**
 * Where the ONNX runtime's WebAssembly loads from: this site, not a CDN.
 *
 * transformers.js defaults to jsDelivr, which would make the page execute a
 * third party's code. The same two files are copied out of node_modules at
 * build (scripts/vendor-ort.mjs) and served from /ort/. The variant follows
 * the library's own rule: the asyncify build, except on Safari before 26
 * without WebGPU, which gets the plain one.
 */
export function ortPaths(base: string, userAgent: string, vendor: string, hasWebGPU: boolean) {
  const prefix = base.endsWith("/") ? base : `${base}/`;
  const suffix = safariBelow26(userAgent, vendor) && !hasWebGPU ? "" : ".asyncify";
  return {
    mjs: `${prefix}ort-wasm-simd-threaded${suffix}.mjs`,
    wasm: `${prefix}ort-wasm-simd-threaded${suffix}.wasm`,
  };
}

/* ---- live batching ------------------------------------------------------ */

export const SAMPLE_RATE = 16_000;

/** Whisper reads 30-second windows; a little headroom under that. */
export const BATCH_MAX_SECONDS = 28;

export interface Pending {
  audio: Float32Array;
  /** Seconds from the start of the recording. */
  at: number;
  seconds: number;
  /** Share of 25 ms frames above the -45 dBFS floor, from the acoustics. */
  voiced: number;
}

/**
 * Everything waiting, joined into one call, up to the window.
 *
 * Whisper pads every call to thirty seconds, so one call on nine seconds of
 * audio costs about what one call on three does. A device that keeps up
 * sends three-second chunks; one that falls behind sends what has piled up
 * as a single call, and so catches up instead of drifting further behind
 * with every chunk. Order is kept and nothing is dropped.
 */
export function takeBatch(queue: Pending[], maxSeconds = BATCH_MAX_SECONDS): {
  batch: Pending | null;
  rest: Pending[];
} {
  if (queue.length === 0) return { batch: null, rest: [] };
  let n = 1;
  let seconds = queue[0]!.seconds;
  while (n < queue.length && seconds + queue[n]!.seconds <= maxSeconds) {
    seconds += queue[n]!.seconds;
    n += 1;
  }
  const parts = queue.slice(0, n);
  const audio = new Float32Array(parts.reduce((k, p) => k + p.audio.length, 0));
  let at = 0;
  for (const p of parts) {
    audio.set(p.audio, at);
    at += p.audio.length;
  }
  // The batch's voiced share, weighted by how long each part is.
  const voiced = seconds > 0 ? parts.reduce((v, p) => v + p.voiced * p.seconds, 0) / seconds : 0;
  return { batch: { audio, at: parts[0]!.at, seconds, voiced }, rest: queue.slice(n) };
}

/**
 * Whether a batch is worth a model call. Whisper asked to transcribe
 * near-silence invents words ("Thank you." is the classic), so audio with
 * almost no frames above the floor is skipped, as the server's VAD would.
 */
export function shouldTranscribe(voicedFraction: number, minVoiced = 0.08): boolean {
  return voicedFraction >= minVoiced;
}

/** What Whisper says to near-silence, normalised. Found on a real laptop
 *  microphone: a quiet room came back as "you", twice. */
const FILLERS = new Set([
  "you",
  "thank you",
  "thanks",
  "thank you for watching",
  "thanks for watching",
  "bye",
  "so",
  "okay",
]);

/**
 * Whether a model output is filler rather than speech: one of Whisper's
 * stock phrases, from audio that was mostly below the floor. The same
 * words from audio that was mostly voiced are kept, because then someone
 * probably said them.
 */
export function isFiller(text: string, voiced: number, maxVoiced = 0.3): boolean {
  if (voiced >= maxVoiced) return false;
  const bare = text
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s']/gu, " ")
    .replace(/\s+/g, " ")
    .trim();
  return bare === "" || FILLERS.has(bare);
}

/* ---- whole recordings ---------------------------------------------------- */

/** Thirty-second windows over a recording, by sample index. A tail under a
 *  quarter second has no words in it and is dropped. */
export function windows(total: number, sampleRate = SAMPLE_RATE, seconds = 30) {
  const size = Math.round(sampleRate * seconds);
  const out: { start: number; end: number }[] = [];
  for (let start = 0; start < total; start += size) {
    const end = Math.min(total, start + size);
    if (end - start >= sampleRate / 4) out.push({ start, end });
  }
  return out;
}

/** Average the channels of a decoded file into one. */
export function mixdown(channels: Float32Array[]): Float32Array {
  if (channels.length === 0) return new Float32Array(0);
  if (channels.length === 1) return channels[0]!;
  const n = Math.min(...channels.map((c) => c.length));
  const out = new Float32Array(n);
  for (const c of channels) for (let i = 0; i < n; i++) out[i]! += c[i]! / channels.length;
  return out;
}

/* ---- output ---------------------------------------------------------------- */

/**
 * The model's text with its non-speech tags removed: "[BLANK_AUDIO]",
 * "[MUSIC]", "(laughs)". Square brackets always go; parentheses only when
 * they hold three words or fewer, since a parenthetical a speaker actually
 * said is longer than a sound label.
 */
export function cleanText(raw: string): string {
  return raw
    .replace(/\[[^\]]*\]/g, " ")
    .replace(/\(\s*[^()\s]+(?:\s+[^()\s]+){0,2}\s*\)/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

export function countWords(text: string): number {
  const t = text.trim();
  return t ? t.split(/\s+/).length : 0;
}

/** Hex SHA-256, for the file readout. */
export function hex(buffer: ArrayBuffer): string {
  return [...new Uint8Array(buffer)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

/* ---- messages ------------------------------------------------------------ */

export type ToWorker =
  | { type: "load"; model: ModelSpec; wasm: { mjs: string; wasm: string } }
  | { type: "chunk"; audio: Float32Array; at: number; seconds: number; voiced: number }
  | { type: "flush" }
  | { type: "file"; id: number; audio: Float32Array };

export type FromWorker =
  | { type: "progress"; loaded: number; total: number }
  | { type: "ready"; model: string; ms: number }
  | { type: "text"; at: number; seconds: number; text: string; ms: number }
  | { type: "idle" }
  | { type: "file-progress"; id: number; done: number; total: number; start: number; end: number; text: string }
  | { type: "file-done"; id: number; ms: number }
  | { type: "error"; message: string; id?: number };
