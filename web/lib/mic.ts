/* Microphone capture: resampling, PCM packing and chunk framing.

   The maths is separated from the Web Audio plumbing so it can be tested
   without a browser. Everything below `TARGET_RATE` is pure; the recorder at
   the bottom is the only part that touches a device. */

/** What platform_api/live.py and the ASR connector both require. */
export const TARGET_RATE = 16_000;

/**
 * Resample mono float audio to 16 kHz by linear interpolation.
 *
 * Linear, not sinc: the destination is Whisper, which was trained on 16 kHz
 * audio of exactly this quality, and the aliasing a better kernel would
 * remove sits above the band the model uses. A proper filter here would cost
 * main-thread time every few seconds and change nothing in the transcript.
 *
 * Returns the input untouched when it is already at the target rate, which is
 * the usual case: the AudioContext is asked for 16 kHz and Chromium obliges.
 */
export function resampleTo16k(input: Float32Array, inputRate: number): Float32Array {
  if (inputRate === TARGET_RATE || input.length === 0) return input;
  if (!(inputRate > 0)) throw new RangeError(`bad sample rate ${inputRate}`);
  const ratio = inputRate / TARGET_RATE;
  const outLength = Math.floor(input.length / ratio);
  const out = new Float32Array(outLength);
  for (let i = 0; i < outLength; i++) {
    const src = i * ratio;
    const lo = Math.floor(src);
    const hi = Math.min(lo + 1, input.length - 1);
    const frac = src - lo;
    out[i] = input[lo]! * (1 - frac) + input[hi]! * frac;
  }
  return out;
}

/**
 * Float samples to signed 16-bit little-endian PCM.
 *
 * Clamped before scaling: a sample above 1.0 (which a gain stage can produce)
 * would otherwise wrap to a large negative value and arrive as a click. The
 * positive and negative sides use different scales because the int16 range is
 * asymmetric — 32767 up, 32768 down — and using one for both either clips the
 * peak or leaves a bit of headroom unused on every sample.
 */
export function floatToPcm16(samples: Float32Array): ArrayBuffer {
  const out = new DataView(new ArrayBuffer(samples.length * 2));
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]!));
    out.setInt16(i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return out.buffer;
}

/** Peak level in dBFS, for the meter. Silence reads -120, never -Infinity. */
export function peakDbfs(samples: Float32Array): number {
  let peak = 0;
  for (let i = 0; i < samples.length; i++) {
    const a = Math.abs(samples[i]!);
    if (a > peak) peak = a;
  }
  if (peak < 1e-6) return -120;
  return Math.round(20 * Math.log10(peak) * 10) / 10;
}

/**
 * Accumulates frames and hands back whole chunks.
 *
 * The worklet delivers 128-sample quanta, 125 a second; posting each one
 * would be 125 requests a second. This buffers until a chunk's worth exists
 * and then releases exactly that, keeping the remainder, so chunk boundaries
 * stay on a fixed grid rather than drifting with frame arrival.
 */
export class ChunkBuffer {
  private held: Float32Array[] = [];
  private count = 0;
  readonly chunkSamples: number;

  // Fields are declared and assigned rather than written as constructor
  // parameter properties: these tests run under `node --test` with
  // type-stripping, which erases annotations and cannot emit the assignment
  // a parameter property implies.
  constructor(chunkSamples: number) {
    if (!(chunkSamples > 0)) throw new RangeError("chunkSamples must be positive");
    this.chunkSamples = chunkSamples;
  }

  get pending(): number {
    return this.count;
  }

  push(frame: Float32Array): void {
    if (frame.length === 0) return;
    this.held.push(frame);
    this.count += frame.length;
  }

  /** Every complete chunk available now, oldest first. */
  take(): Float32Array[] {
    const out: Float32Array[] = [];
    while (this.count >= this.chunkSamples) {
      const joined = this.flatten();
      out.push(joined.subarray(0, this.chunkSamples));
      const rest = joined.subarray(this.chunkSamples);
      this.held = rest.length ? [new Float32Array(rest)] : [];
      this.count = rest.length;
    }
    return out;
  }

  /** Whatever is left, for the final partial chunk when recording stops. */
  drain(): Float32Array {
    const out = this.flatten();
    this.held = [];
    this.count = 0;
    return out;
  }

  private flatten(): Float32Array {
    if (this.held.length === 1) return this.held[0]!;
    const joined = new Float32Array(this.count);
    let at = 0;
    for (const f of this.held) {
      joined.set(f, at);
      at += f.length;
    }
    this.held = [joined];
    return joined;
  }
}

export interface RecorderHandlers {
  /** `samples` is the same chunk as float, for a reader that measures or
   *  transcribes it here rather than posting it. */
  onChunk: (pcm: ArrayBuffer, seconds: number, samples: Float32Array) => void;
  onLevel?: (dbfs: number) => void;
  onError?: (message: string) => void;
}

/**
 * Microphone to 16 kHz PCM chunks.
 *
 * getUserMedia needs a secure context, which localhost counts as, so this
 * works against the dev server without a certificate. Echo cancellation and
 * noise suppression are left on: the measurements this feeds are a live
 * readout, not study features, and a browser's own cleanup is better than a
 * laptop fan in every chunk.
 */
export class MicRecorder {
  private ctx: AudioContext | null = null;
  private stream: MediaStream | null = null;
  private node: AudioWorkletNode | null = null;
  private buffer: ChunkBuffer | null = null;
  private stopped = true;

  private readonly handlers: RecorderHandlers;
  private readonly chunkSeconds: number;

  constructor(handlers: RecorderHandlers, chunkSeconds = 3) {
    this.handlers = handlers;
    this.chunkSeconds = chunkSeconds;
  }

  get recording(): boolean {
    return !this.stopped;
  }

  async start(): Promise<void> {
    if (!this.stopped) return;
    if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
      throw new Error("this browser exposes no microphone API");
    }
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
    });
    // Ask for the rate we want. Where the browser refuses, resampleTo16k
    // covers the difference rather than sending the model the wrong rate.
    this.ctx = new AudioContext({ sampleRate: TARGET_RATE });
    await this.ctx.audioWorklet.addModule("/pcm-worklet.js");

    this.buffer = new ChunkBuffer(Math.round(TARGET_RATE * this.chunkSeconds));
    const source = this.ctx.createMediaStreamSource(this.stream);
    this.node = new AudioWorkletNode(this.ctx, "pcm-tap");
    const rate = this.ctx.sampleRate;

    this.node.port.onmessage = (event: MessageEvent<Float32Array>) => {
      if (this.stopped || !this.buffer) return;
      const frame = resampleTo16k(event.data, rate);
      this.handlers.onLevel?.(peakDbfs(frame));
      this.buffer.push(frame);
      for (const chunk of this.buffer.take()) {
        this.handlers.onChunk(floatToPcm16(chunk), chunk.length / TARGET_RATE, chunk);
      }
    };
    source.connect(this.node);
    // Not connected to the destination: routing the microphone to the
    // speakers is a feedback loop. The worklet still runs, because it has an
    // input and posts messages rather than producing output.
    this.stopped = false;
  }

  /** Stop capture and flush the final partial chunk. */
  async stop(): Promise<void> {
    if (this.stopped) return;
    this.stopped = true;
    const tail = this.buffer?.drain();
    if (tail && tail.length > TARGET_RATE / 4) {
      this.handlers.onChunk(floatToPcm16(tail), tail.length / TARGET_RATE, tail);
    }
    this.node?.port.close();
    this.node?.disconnect();
    this.stream?.getTracks().forEach((t) => t.stop());
    await this.ctx?.close();
    this.ctx = null;
    this.node = null;
    this.stream = null;
    this.buffer = null;
  }
}
