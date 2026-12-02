// Copy the ONNX runtime's WebAssembly into public/ort/ before a build.
//
// transformers.js would otherwise load these from jsDelivr, so the Live
// page would execute a third party's code. Served from this site instead,
// the only thing fetched from elsewhere is the model weights, which are
// data. The copy is generated, not committed (see .gitignore): the files are
// ~40 MB and must match the installed library exactly.
//
// The version check is the point of this script. The worker hands these
// files to the onnxruntime-web that transformers.js bundled; a runtime from
// a different release fails at load with an error about missing exports,
// on a visitor's machine, long after the build said it was fine.

import { copyFileSync, existsSync, mkdirSync, readFileSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const web = join(dirname(fileURLToPath(import.meta.url)), "..");
const transformers = join(web, "node_modules", "@huggingface", "transformers");

const FILES = [
  "ort-wasm-simd-threaded.asyncify.mjs",
  "ort-wasm-simd-threaded.asyncify.wasm",
  "ort-wasm-simd-threaded.mjs",
  "ort-wasm-simd-threaded.wasm",
];

function fail(message) {
  console.error(`vendor-ort: ${message}`);
  process.exit(1);
}

if (!existsSync(transformers)) fail("@huggingface/transformers is not installed; run npm ci");

const wanted = JSON.parse(readFileSync(join(transformers, "package.json"), "utf8")).dependencies?.["onnxruntime-web"];
if (!wanted) fail("transformers.js no longer declares onnxruntime-web; check how it loads its runtime");

// The copy transformers.js resolves: its own nested one if npm nested it,
// otherwise the hoisted one.
const candidates = [
  join(transformers, "node_modules", "onnxruntime-web"),
  join(web, "node_modules", "onnxruntime-web"),
];
const ort = candidates.find((dir) => existsSync(join(dir, "package.json")));
if (!ort) fail("onnxruntime-web is not installed");

const found = JSON.parse(readFileSync(join(ort, "package.json"), "utf8")).version;
if (found !== wanted) fail(`transformers.js wants onnxruntime-web ${wanted}, found ${found} at ${ort}`);

const out = join(web, "public", "ort");
mkdirSync(out, { recursive: true });
let bytes = 0;
for (const name of FILES) {
  const from = join(ort, "dist", name);
  if (!existsSync(from)) fail(`${name} is missing from onnxruntime-web ${found}`);
  copyFileSync(from, join(out, name));
  bytes += statSync(from).size;
}
console.log(`vendor-ort: onnxruntime-web ${found}, ${FILES.length} files, ${(bytes / 2 ** 20).toFixed(1)} MB -> public/ort/`);
