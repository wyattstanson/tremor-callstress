/* node --test. The browser's acoustic readouts must say what the server's
   would for the same audio: same floors, same rounding, same shape. */

import test from "node:test";
import assert from "node:assert/strict";

import { PITCH_METHOD, emptyStats, measure, merge, percentile, toAcoustics, yin } from "./acoustics.ts";

const SR = 16_000;
const sine = (hz: number, seconds: number, amp = 0.5) =>
  Float32Array.from({ length: Math.round(SR * seconds) }, (_, i) => amp * Math.sin((2 * Math.PI * hz * i) / SR));
const silence = (seconds: number) => new Float32Array(Math.round(SR * seconds));
const join = (...parts: Float32Array[]) => {
  const out = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.length;
  }
  return out;
};

test("YIN finds the pitch of a tone to within a hertz", () => {
  for (const hz of [110, 220, 440]) {
    const f0 = yin(sine(hz, 1), SR).filter(Number.isFinite);
    const sorted = [...f0].sort((a, b) => a - b);
    assert.ok(Math.abs(percentile(sorted, 0.5) - hz) < 1, `${hz} Hz read as ${percentile(sorted, 0.5)}`);
  }
});

test("YIN leaves silent frames as NaN rather than guessing", () => {
  const f0 = yin(silence(1), SR);
  assert.ok(f0.length > 0);
  assert.ok(f0.every(Number.isNaN));
});

test("a tone reads at its true level, peak and pitch", () => {
  const a = toAcoustics(measure(sine(220, 1, 0.5)));
  assert.equal(a.level_dbfs, -9, "RMS of a 0.5 sine is 0.354, -9.0 dBFS");
  assert.equal(a.peak_dbfs, -6);
  assert.ok(Math.abs(a.f0_median_hz! - 220) < 1);
  assert.ok(a.f0_iqr_hz! < 1, "a steady tone has almost no spread");
  assert.equal(a.f0_method, PITCH_METHOD);
  assert.equal(a.voiced_fraction, 1);
  assert.equal(a.silent_fraction, 0);
  assert.equal(a.seconds, 1);
});

test("silence reads -120 and has no pitch, as on the server", () => {
  const a = toAcoustics(measure(silence(2)));
  assert.equal(a.level_dbfs, -120);
  assert.equal(a.peak_dbfs, -120);
  assert.equal(a.f0_median_hz, null);
  assert.equal(a.f0_method, null);
  assert.equal(a.voiced_fraction, 0);
});

test("half tone, half silence is half voiced", () => {
  const a = toAcoustics(measure(join(sine(200, 1), silence(1))));
  assert.equal(a.voiced_fraction, 0.5);
  assert.equal(a.silent_fraction, 0.5);
});

test("under half a second gets no pitch, as the server refuses one", () => {
  const a = toAcoustics(measure(sine(220, 0.4)));
  assert.equal(a.f0_median_hz, null);
  assert.ok(a.level_dbfs > -120, "but it still has a level");
});

test("merged stats equal the stats of the joined audio", () => {
  const x = sine(180, 1.5);
  const y = join(silence(0.5), sine(300, 1, 0.2));
  const merged = toAcoustics(merge(measure(x), measure(y)));
  const whole = toAcoustics(measure(join(x, y)));
  assert.equal(merged.level_dbfs, whole.level_dbfs);
  assert.equal(merged.peak_dbfs, whole.peak_dbfs);
  assert.equal(merged.seconds, whole.seconds);
  assert.ok(Math.abs(merged.voiced_fraction - whole.voiced_fraction) < 0.01);
  assert.deepEqual(toAcoustics(merge(emptyStats(), measure(x))), toAcoustics(measure(x)));
});

test("the session median is the median of all frames, not of chunk medians", () => {
  // Two chunks of 100 Hz and one of 400 Hz: the chunk medians average to
  // 200, the true median is 100.
  const s = [100, 100, 400].map((hz) => measure(sine(hz, 1))).reduce(merge, emptyStats());
  assert.ok(Math.abs(toAcoustics(s).f0_median_hz! - 100) < 1);
});

test("percentile interpolates linearly, as numpy does", () => {
  assert.equal(percentile([1, 2, 3, 4], 0.5), 2.5);
  assert.equal(percentile([1, 2, 3, 4], 0.25), 1.75);
  assert.ok(Number.isNaN(percentile([], 0.5)));
});
