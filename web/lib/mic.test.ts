/* node --test. Audio conversion is the one place in the client where a bug
   is inaudible to review: wrong endianness, a wrong scale or a dropped
   remainder all produce a buffer of plausible-looking numbers that Whisper
   then transcribes as nonsense. Each of those gets a case. */

import test from "node:test";
import assert from "node:assert/strict";

import {
  ChunkBuffer,
  chooseInput,
  inputLabel,
  micConstraints,
  micErrorMessage,
  TARGET_RATE,
  floatToPcm16,
  peakDbfs,
  resampleTo16k,
} from "./mic.ts";

test("audio already at the target rate is passed through untouched", () => {
  const input = new Float32Array([0.1, -0.2, 0.3]);
  assert.equal(resampleTo16k(input, TARGET_RATE), input, "no copy, no interpolation");
});

test("resampling 48k to 16k keeps one sample in three", () => {
  const input = Float32Array.from({ length: 48 }, (_, i) => i / 48);
  const out = resampleTo16k(input, 48_000);
  assert.equal(out.length, 16);
  assert.ok(Math.abs(out[0]! - input[0]!) < 1e-6);
  assert.ok(Math.abs(out[1]! - input[3]!) < 1e-6, "index 1 of the output is index 3 of the input");
});

test("resampling preserves duration, which is what the server times chunks by", () => {
  const seconds = 0.5;
  for (const rate of [44_100, 48_000, 22_050]) {
    const input = new Float32Array(Math.round(rate * seconds));
    const out = resampleTo16k(input, rate);
    const got = out.length / TARGET_RATE;
    assert.ok(Math.abs(got - seconds) < 0.002, `${rate}Hz gave ${got}s, not ${seconds}s`);
  }
});

test("resampling interpolates rather than picking the nearest sample", () => {
  // 32k -> 16k lands exactly on input samples, so use a ratio that does not.
  const input = new Float32Array([0, 1, 0, 1, 0, 1]);
  const out = resampleTo16k(input, 24_000);
  assert.ok(out.some((v) => v > 0 && v < 1), "every value snapped to an input sample");
});

test("an impossible sample rate is rejected, not silently divided by", () => {
  assert.throws(() => resampleTo16k(new Float32Array([1]), 0), RangeError);
});

test("PCM is little-endian signed 16-bit", () => {
  const view = new DataView(floatToPcm16(new Float32Array([1, -1, 0])));
  assert.equal(view.byteLength, 6, "two bytes a sample");
  assert.equal(view.getInt16(0, true), 32767, "full scale positive");
  assert.equal(view.getInt16(2, true), -32768, "full scale negative");
  assert.equal(view.getInt16(4, true), 0);
  assert.notEqual(view.getInt16(0, false), 32767, "big-endian would read differently");
});

test("samples beyond full scale clamp instead of wrapping", () => {
  const view = new DataView(floatToPcm16(new Float32Array([1.8, -2.5])));
  assert.equal(view.getInt16(0, true), 32767, "1.8 must not wrap to a negative");
  assert.equal(view.getInt16(2, true), -32768);
});

test("a half-scale sample lands halfway, not at a third or double", () => {
  const view = new DataView(floatToPcm16(new Float32Array([0.5])));
  assert.ok(Math.abs(view.getInt16(0, true) - 16383) <= 1);
});

test("peak level reads the loudest sample, not the average", () => {
  assert.equal(peakDbfs(new Float32Array([0, 0, 0, 1])), 0, "full scale is 0 dBFS");
  assert.ok(Math.abs(peakDbfs(new Float32Array([0.5])) + 6) < 0.1, "half scale is about -6");
});

test("silence reads as a finite floor, because -Infinity will not serialise", () => {
  assert.equal(peakDbfs(new Float32Array(64)), -120);
  assert.equal(peakDbfs(new Float32Array(0)), -120);
});

test("the chunk buffer releases whole chunks and keeps the remainder", () => {
  const buf = new ChunkBuffer(10);
  buf.push(new Float32Array(4));
  assert.deepEqual(buf.take(), [], "four of ten is not a chunk yet");
  buf.push(new Float32Array(9));
  const out = buf.take();
  assert.equal(out.length, 1);
  assert.equal(out[0]!.length, 10);
  assert.equal(buf.pending, 3, "the remaining three stay for the next chunk");
});

test("one oversized frame yields several chunks in order", () => {
  const buf = new ChunkBuffer(4);
  buf.push(Float32Array.from([1, 2, 3, 4, 5, 6, 7, 8, 9]));
  const out = buf.take();
  assert.equal(out.length, 2);
  assert.deepEqual(Array.from(out[0]!), [1, 2, 3, 4]);
  assert.deepEqual(Array.from(out[1]!), [5, 6, 7, 8], "chunk two must not re-send chunk one");
  assert.equal(buf.pending, 1);
});

test("chunks are contiguous across frame boundaries, with nothing lost", () => {
  const buf = new ChunkBuffer(5);
  for (let i = 0; i < 4; i++) buf.push(Float32Array.from([i * 3, i * 3 + 1, i * 3 + 2]));
  const chunks = buf.take();
  const seen = [...chunks.flatMap((c) => Array.from(c)), ...Array.from(buf.drain())];
  assert.deepEqual(seen, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], "a sample went missing");
});

test("draining empties the buffer so a second stop sends nothing", () => {
  const buf = new ChunkBuffer(10);
  buf.push(new Float32Array(3));
  assert.equal(buf.drain().length, 3);
  assert.equal(buf.pending, 0);
  assert.equal(buf.drain().length, 0);
});

test("empty frames are ignored rather than counted", () => {
  const buf = new ChunkBuffer(4);
  buf.push(new Float32Array(0));
  assert.equal(buf.pending, 0);
});

test("a nonsensical chunk size is rejected at construction", () => {
  assert.throws(() => new ChunkBuffer(0), RangeError);
});

/* ---- the real device ----------------------------------------------------- */

test("automatic gain is always off, so the level readout measures the voice", () => {
  assert.equal(micConstraints({ processing: true }).autoGainControl, false);
  assert.equal(micConstraints({ processing: false }).autoGainControl, false);
});

test("voice processing switches echo cancellation and noise suppression together", () => {
  const on = micConstraints({ processing: true });
  const off = micConstraints({ processing: false });
  assert.deepEqual([on.echoCancellation, on.noiseSuppression], [true, true]);
  assert.deepEqual([off.echoCancellation, off.noiseSuppression], [false, false]);
  assert.equal(on.channelCount, 1);
});

test("a chosen input is required exactly; the default asks for none", () => {
  assert.deepEqual(micConstraints({ processing: true, deviceId: "abc" }).deviceId, { exact: "abc" });
  assert.equal("deviceId" in micConstraints({ processing: true }), false);
});

test("a saved input is used only while it is still connected", () => {
  const devices = [
    { deviceId: "default", label: "" },
    { deviceId: "usb-1", label: "Desk mic" },
  ];
  assert.equal(chooseInput(devices, "usb-1"), "usb-1");
  assert.equal(chooseInput(devices, "gone"), undefined, "unplugged: fall back to the default");
  assert.equal(chooseInput(devices, null), undefined);
});

test("input labels drop Chrome's USB ids and survive being blanked", () => {
  assert.equal(inputLabel({ deviceId: "x", label: "Yeti Stereo Microphone (046d:0aaf)" }, 0), "Yeti Stereo Microphone");
  assert.equal(inputLabel({ deviceId: "default", label: "" }, 0), "System default");
  assert.equal(inputLabel({ deviceId: "x", label: "" }, 2), "Microphone 3", "no permission yet: no label");
  assert.equal(inputLabel({ deviceId: "default", label: "Default - Microphone Array" }, 0), "Default - Microphone Array");
});

test("every way the microphone can fail says what to do about it", () => {
  assert.match(micErrorMessage("NotAllowedError", ""), /allow it in this site's settings/);
  assert.match(micErrorMessage("NotFoundError", ""), /no microphone/);
  assert.match(micErrorMessage("NotReadableError", ""), /another app/);
  assert.match(micErrorMessage("OverconstrainedError", ""), /no longer connected/);
  assert.equal(micErrorMessage("TypeError", "odd failure"), "odd failure");
  assert.equal(micErrorMessage("TypeError", ""), "the microphone could not be opened");
});
