// Fetching the dictionary and the ONNX files, and creating the WebAssembly sessions.

import * as ort from "onnxruntime-web/wasm";
import wasmUrl from "onnxruntime-web/ort-wasm-simd-threaded.wasm?url";
import { Engine, type Meta } from "./engine";
import { G2P, parseCmudict, type Dictionary } from "./frontend/g2p";
import { SYMBOLS } from "./frontend/symbols";

export type Assets =
  | { dictionary: Dictionary; model: Engine }
  | { dictionary: Dictionary | null; model: null; reason: string };

/** Every request goes through here so the page also works under a sub-path such as /banshee-44/. */
export function assetUrl(path: string, base: string = import.meta.env.BASE_URL): string {
  return base.replace(/\/?$/, "/") + path.replace(/^\/+/, "");
}

/** Dev servers answer missing files with index.html, so check that the body is what we expect. */
async function fetchText(path: string, looksRight: (text: string) => boolean) {
  try {
    const response = await fetch(assetUrl(path));
    if (!response.ok) return null;
    const text = await response.text();
    return looksRight(text) ? text : null;
  } catch {
    return null;
  }
}

export async function loadDictionary(): Promise<Dictionary | null> {
  const text = await fetchText("cmudict.dict", (t) => !t.trimStart().startsWith("<"));
  return text ? parseCmudict(text) : null;
}

export async function loadMeta(): Promise<Meta | null> {
  const text = await fetchText("model/meta.json", (t) => t.trimStart().startsWith("{"));
  return text ? (JSON.parse(text) as Meta) : null;
}

/** Download progress as a fraction in 0..1; `total` is the sum of the sizes announced so far. */
export function progressFraction(loaded: number, total: number): number {
  if (total <= 0) return 0;
  return Math.min(1, loaded / Math.max(total, loaded));
}

/** Fetch a file, reporting bytes as they arrive. */
async function download(
  path: string,
  onBytes: (delta: number) => void,
  onSize: (size: number) => void,
): Promise<Uint8Array> {
  const response = await fetch(assetUrl(path));
  if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
  onSize(Number(response.headers.get("content-length")) || 0);
  if (!response.body) {
    const whole = new Uint8Array(await response.arrayBuffer());
    onBytes(whole.length);
    return whole;
  }
  const reader = response.body.getReader();
  const parts: Uint8Array[] = [];
  let length = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    length += value.length;
    onBytes(value.length);
  }
  const whole = new Uint8Array(length);
  let at = 0;
  for (const part of parts) {
    whole.set(part, at);
    at += part.length;
  }
  return whole;
}

async function session(bytes: Uint8Array) {
  // One thread: multi-threaded WebAssembly needs cross-origin isolation headers.
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = { wasm: wasmUrl };
  return ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
}

export async function loadEngine(
  dictionary: Dictionary,
  meta: Meta,
  onProgress?: (fraction: number) => void,
): Promise<Engine> {
  if (meta.symbols.join("|") !== SYMBOLS.join("|")) {
    throw new Error("model symbol table does not match the page's frontend");
  }
  let loaded = 0;
  let total = 0;
  const files = await Promise.all(
    meta.files.map((file) =>
      download(
        "model/" + file,
        (delta) => {
          loaded += delta;
          onProgress?.(progressFraction(loaded, total));
        },
        (size) => {
          total += size;
        },
      ),
    ),
  );
  const [encoder, decoder, vocoder] = await Promise.all(files.map(session));
  onProgress?.(1);
  return new Engine(meta, new G2P(dictionary), { encoder, decoder, vocoder });
}
