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

async function session(file: string) {
  // One thread: multi-threaded WebAssembly needs cross-origin isolation headers.
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = { wasm: wasmUrl };
  return ort.InferenceSession.create(assetUrl("model/" + file), { executionProviders: ["wasm"] });
}

export async function loadEngine(dictionary: Dictionary, meta: Meta): Promise<Engine> {
  if (meta.symbols.join("|") !== SYMBOLS.join("|")) {
    throw new Error("model symbol table does not match the page's frontend");
  }
  const [encoder, decoder, vocoder] = await Promise.all(meta.files.map(session));
  return new Engine(meta, new G2P(dictionary), { encoder, decoder, vocoder });
}
