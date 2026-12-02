/* node --test. The browser engine's decisions: model, runtime file,
   batching, windows and output cleanup. */

import test from "node:test";
import assert from "node:assert/strict";

import {
  MODELS,
  cleanText,
  countWords,
  hex,
  isFiller,
  mixdown,
  ortPaths,
  pickModel,
  safariBelow26,
  shouldTranscribe,
  takeBatch,
  windows,
  type Pending,
} from "./engine.ts";

const CHROME = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36";
const SAFARI_18 = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.2 Safari/605.1.15";
const SAFARI_26 = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.1 Safari/605.1.15";
const IOS_CHROME = "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) CriOS/131.0 Mobile/15E148 Safari/604.1";

test("a desktop gets base.en, a phone or a small machine gets tiny.en", () => {
  assert.equal(pickModel({ mobile: false, memoryGb: 8, cores: 8 }), MODELS.base);
  assert.equal(pickModel({ mobile: false }), MODELS.base, "unknown memory and cores: assume a desktop");
  assert.equal(pickModel({ mobile: true, memoryGb: 8, cores: 8 }), MODELS.tiny);
  assert.equal(pickModel({ mobile: false, memoryGb: 2 }), MODELS.tiny);
  assert.equal(pickModel({ mobile: false, cores: 2 }), MODELS.tiny);
});

test("models are English-only, 8-bit, and say their download size", () => {
  for (const m of Object.values(MODELS)) {
    assert.match(m.id, /^onnx-community\/whisper-\w+\.en$/);
    assert.equal(m.dtype, "q8");
    assert.ok(m.approxMb > 0);
  }
});

test("Safari before 26 is recognised, and nothing else is", () => {
  assert.equal(safariBelow26(SAFARI_18, "Apple Computer, Inc."), true);
  assert.equal(safariBelow26(SAFARI_26, "Apple Computer, Inc."), false);
  assert.equal(safariBelow26(CHROME, "Google Inc."), false);
  assert.equal(safariBelow26(IOS_CHROME, "Apple Computer, Inc."), false, "Chrome on iOS is not Safari");
  assert.equal(safariBelow26(SAFARI_18, ""), false, "a worker has no vendor, which is why this runs on the main thread");
});

test("the runtime loads from this site, asyncify unless old Safari without WebGPU", () => {
  assert.deepEqual(ortPaths("https://x.test/ort", CHROME, "Google Inc.", false), {
    mjs: "https://x.test/ort/ort-wasm-simd-threaded.asyncify.mjs",
    wasm: "https://x.test/ort/ort-wasm-simd-threaded.asyncify.wasm",
  });
  assert.deepEqual(ortPaths("/ort/", SAFARI_18, "Apple Computer, Inc.", false), {
    mjs: "/ort/ort-wasm-simd-threaded.mjs",
    wasm: "/ort/ort-wasm-simd-threaded.wasm",
  });
  assert.equal(ortPaths("/ort/", SAFARI_18, "Apple Computer, Inc.", true).wasm, "/ort/ort-wasm-simd-threaded.asyncify.wasm");
});

const chunk = (at: number, seconds = 3, fill = at, voiced = 0.6): Pending => ({
  audio: new Float32Array(Math.round(seconds * 10)).fill(fill),
  at,
  seconds,
  voiced,
});

test("a batch's voiced share is weighted by how long each part is", () => {
  const { batch } = takeBatch([chunk(0, 3, 0, 0.9), chunk(3, 6, 3, 0.0)]);
  assert.ok(Math.abs(batch!.voiced - 0.3) < 1e-9, `got ${batch!.voiced}`);
});

test("Whisper's stock filler from a quiet room is dropped", () => {
  assert.equal(isFiller("you", 0.05), true, "seen on a real laptop microphone");
  assert.equal(isFiller(" Thank you. ", 0.1), true);
  assert.equal(isFiller("Thanks for watching!", 0.2), true);
  assert.equal(isFiller("", 0.1), true, "nothing at all is not speech either");
});

test("the same words from voiced audio are kept, and real speech is never filler", () => {
  assert.equal(isFiller("Thank you.", 0.7), false, "someone probably said it");
  assert.equal(isFiller("Revenue grew eleven percent", 0.05), false);
  assert.equal(isFiller("you know, margins held", 0.05), false, "only a whole-output match counts");
});

test("a device that keeps up sends one chunk at a time", () => {
  const { batch, rest } = takeBatch([chunk(0)]);
  assert.equal(batch!.at, 0);
  assert.equal(batch!.seconds, 3);
  assert.equal(rest.length, 0);
});

test("a device that fell behind sends what piled up as one call, in order", () => {
  const q = [chunk(0), chunk(3), chunk(6)];
  const { batch, rest } = takeBatch(q);
  assert.equal(batch!.seconds, 9);
  assert.equal(batch!.at, 0, "the batch is timed from its first chunk");
  assert.deepEqual([...batch!.audio.slice(0, 1), ...batch!.audio.slice(30, 31), ...batch!.audio.slice(60, 61)], [0, 3, 6]);
  assert.equal(rest.length, 0);
});

test("a batch never passes the window, and nothing is dropped", () => {
  const q = Array.from({ length: 12 }, (_, i) => chunk(i * 3));
  const first = takeBatch(q, 28);
  assert.equal(first.batch!.seconds, 27);
  assert.equal(first.rest.length, 3);
  const second = takeBatch(first.rest, 28);
  assert.equal(second.batch!.at, 27);
  assert.equal(second.rest.length, 0);
  assert.deepEqual(takeBatch([]), { batch: null, rest: [] });
});

test("one chunk longer than the window still goes, alone", () => {
  const { batch, rest } = takeBatch([chunk(0, 40), chunk(40)], 28);
  assert.equal(batch!.seconds, 40);
  assert.equal(rest.length, 1);
});

test("near-silence is not sent to the model", () => {
  assert.equal(shouldTranscribe(0.02), false);
  assert.equal(shouldTranscribe(0.5), true);
});

test("a recording is cut into thirty-second windows, and a crumb of a tail dropped", () => {
  assert.deepEqual(windows(16_000 * 65), [
    { start: 0, end: 480_000 },
    { start: 480_000, end: 960_000 },
    { start: 960_000, end: 1_040_000 },
  ]);
  assert.equal(windows(16_000 * 30 + 1000).length, 1, "a 60 ms tail has no words");
  assert.deepEqual(windows(0), []);
});

test("channels average into one, and a mono file passes through", () => {
  const l = Float32Array.from([1, 0, -1]);
  const r = Float32Array.from([0, 0, 1]);
  assert.deepEqual([...mixdown([l, r])], [0.5, 0, 0]);
  assert.equal(mixdown([l]), l);
  assert.equal(mixdown([]).length, 0);
});

test("non-speech tags come out of the text, speech stays", () => {
  assert.equal(cleanText(" [BLANK_AUDIO] "), "");
  assert.equal(cleanText("Revenue grew [MUSIC] eleven percent (laughs)."), "Revenue grew eleven percent .");
  assert.equal(
    cleanText("we said (and I want to be clear about this) margins held"),
    "we said (and I want to be clear about this) margins held",
    "a long parenthetical is speech",
  );
});

test("words are counted and bytes hex-encoded", () => {
  assert.equal(countWords("  Revenue grew eleven percent. "), 4);
  assert.equal(countWords(""), 0);
  assert.equal(hex(Uint8Array.from([0, 15, 255]).buffer), "000fff");
});
