/* Live acoustic readouts, measured in the browser.

   A port of the live measurements in platform_api/live.py, for the hosted
   build, where the server does not transcribe and the audio never leaves
   the visitor's device. Same definitions, same floors, same rounding: the
   level is RMS in dBFS with silence at -120, "voiced" is the share of 25 ms
   frames above -45 dBFS, and pitch is a YIN estimate kept only between 70
   and 1000 Hz.

   ONE DIFFERENCE, NAMED. The server's pitch comes from librosa.yin, which
   returns a number for every frame including silent ones and relies on the
   70-1000 Hz rail to throw the silent ones away. This version skips frames
   under the energy floor before estimating, which is cheaper and drops the
   same frames by a different route. The method is reported as "YIN
   (browser)" so a reader can tell the two apart.

   Everything here is a measurement of the audio. None of it is a stress
   score, for the reason the Live page gives: the score is a within-call
   difference and a microphone has no baseline. */

import type { Acoustics } from "../api.ts";

export const SAMPLE_RATE = 16_000;

/** Energy frames for the voiced share, as in live.voiced_fraction. */
const FRAME_MS = 25;
const FLOOR_DB = -45;

/** C2 and C6, the band librosa.yin is given on the server. */
const FMIN = 65.41;
const FMAX = 1046.5;

/** What the server keeps after YIN: anything else is a rail or a glitch. */
const F0_LO = 70;
const F0_HI = 1000;

export const PITCH_METHOD = "YIN (browser)";

/**
 * Running sums for a stretch of audio, mergeable across chunks.
 *
 * The session readout on stop is computed from these, not by averaging the
 * chunk readouts: a median over ten minutes is not the mean of the medians.
 */
export interface Stats {
  samples: number;
  sumSq: number;
  peak: number;
  frames: number;
  voicedFrames: number;
  f0: number[];
}

export function emptyStats(): Stats {
  return { samples: 0, sumSq: 0, peak: 0, frames: 0, voicedFrames: 0, f0: [] };
}

export function measure(x: Float32Array, sampleRate = SAMPLE_RATE): Stats {
  let sumSq = 0;
  let peak = 0;
  for (let i = 0; i < x.length; i++) {
    const v = x[i]!;
    sumSq += v * v;
    const a = Math.abs(v);
    if (a > peak) peak = a;
  }

  const frame = Math.max(1, Math.round((sampleRate * FRAME_MS) / 1000));
  const frames = Math.floor(x.length / frame);
  let voicedFrames = 0;
  for (let f = 0; f < frames; f++) {
    let e = 0;
    for (let j = f * frame; j < (f + 1) * frame; j++) e += x[j]! * x[j]!;
    if (db(Math.sqrt(e / frame)) > FLOOR_DB) voicedFrames += 1;
  }

  // The server will not estimate pitch from under half a second.
  const f0 =
    x.length >= sampleRate / 2 ? yin(x, sampleRate).filter((v) => v > F0_LO && v < F0_HI) : [];

  return { samples: x.length, sumSq, peak, frames, voicedFrames, f0 };
}

export function merge(a: Stats, b: Stats): Stats {
  return {
    samples: a.samples + b.samples,
    sumSq: a.sumSq + b.sumSq,
    peak: Math.max(a.peak, b.peak),
    frames: a.frames + b.frames,
    voicedFrames: a.voicedFrames + b.voicedFrames,
    f0: a.f0.concat(b.f0),
  };
}

/** The readout the Live page shows, in the server's own shape. */
export function toAcoustics(s: Stats, sampleRate = SAMPLE_RATE): Acoustics {
  const rms = s.samples ? Math.sqrt(s.sumSq / s.samples) : 0;
  const voiced = s.frames ? round(s.voicedFrames / s.frames, 3) : 0;
  const sorted = [...s.f0].sort((p, q) => p - q);
  const has = sorted.length > 0;
  return {
    seconds: round(s.samples / sampleRate, 2),
    level_dbfs: rms <= 1e-6 ? -120 : round(db(rms), 1),
    peak_dbfs: s.peak <= 1e-6 ? -120 : round(db(s.peak), 1),
    f0_median_hz: has ? round(percentile(sorted, 0.5), 1) : null,
    f0_iqr_hz: has ? round(percentile(sorted, 0.75) - percentile(sorted, 0.25), 1) : null,
    f0_method: has ? PITCH_METHOD : null,
    voiced_fraction: voiced,
    silent_fraction: round(1 - voiced, 3),
  };
}

interface YinOptions {
  fmin?: number;
  fmax?: number;
  /** Integration window, samples. 32 ms at 16 kHz. */
  window?: number;
  hop?: number;
  threshold?: number;
}

/**
 * Fundamental frequency per frame, by YIN (de Cheveigné & Kawahara, 2002).
 *
 * Difference function, cumulative-mean normalisation, the first dip under
 * the threshold walked down to its minimum (or the global minimum when no
 * dip clears it, as librosa does), then a parabola through the three points
 * around it for sub-sample precision. Frames under the energy floor come
 * back as NaN rather than as a guess.
 */
export function yin(x: Float32Array, sampleRate: number, opts: YinOptions = {}): number[] {
  const fmin = opts.fmin ?? FMIN;
  const fmax = opts.fmax ?? FMAX;
  const window = opts.window ?? 512;
  const hop = opts.hop ?? 512;
  const threshold = opts.threshold ?? 0.1;
  const tauMin = Math.max(2, Math.floor(sampleRate / fmax));
  const tauMax = Math.ceil(sampleRate / fmin);
  const span = window + tauMax + 1;
  const d = new Float64Array(tauMax + 2);
  const out: number[] = [];

  for (let start = 0; start + span <= x.length; start += hop) {
    let e = 0;
    for (let j = 0; j < window; j++) e += x[start + j]! * x[start + j]!;
    if (db(Math.sqrt(e / window)) <= FLOOR_DB) {
      out.push(Number.NaN);
      continue;
    }

    for (let tau = 1; tau <= tauMax + 1; tau++) {
      let s = 0;
      for (let j = 0; j < window; j++) {
        const diff = x[start + j]! - x[start + j + tau]!;
        s += diff * diff;
      }
      d[tau] = s;
    }
    // Cumulative mean normalised difference, in place.
    let running = 0;
    d[0] = 1;
    for (let tau = 1; tau <= tauMax + 1; tau++) {
      running += d[tau]!;
      d[tau] = running > 0 ? (d[tau]! * tau) / running : 1;
    }

    let best = -1;
    for (let tau = tauMin; tau <= tauMax; tau++) {
      if (d[tau]! < threshold) {
        while (tau + 1 <= tauMax && d[tau + 1]! < d[tau]!) tau++;
        best = tau;
        break;
      }
    }
    if (best < 0) {
      best = tauMin;
      for (let tau = tauMin + 1; tau <= tauMax; tau++) if (d[tau]! < d[best]!) best = tau;
    }

    const a = d[best - 1]!;
    const b = d[best]!;
    const c = d[best + 1]!;
    const denom = a - 2 * b + c;
    const shift = denom !== 0 ? Math.max(-1, Math.min(1, (0.5 * (a - c)) / denom)) : 0;
    out.push(sampleRate / (best + shift));
  }
  return out;
}

/** numpy.percentile's default (linear) on an already-sorted array. */
export function percentile(sorted: number[], q: number): number {
  if (sorted.length === 0) return Number.NaN;
  const at = (sorted.length - 1) * q;
  const lo = Math.floor(at);
  const hi = Math.ceil(at);
  return sorted[lo]! + (sorted[hi]! - sorted[lo]!) * (at - lo);
}

function db(amplitude: number): number {
  return 20 * Math.log10(Math.max(amplitude, 1e-12));
}

function round(v: number, digits: number): number {
  const k = 10 ** digits;
  return Math.round(v * k) / k;
}
