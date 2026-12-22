// Synthesis pipeline: text -> phonemes -> encoder -> upsample -> decoder -> vocoder -> samples.
// The sessions are passed in, so tests can run it without WebAssembly.

import { Tensor } from "onnxruntime-web/wasm";
import { G2P } from "./frontend/g2p";
import { encode } from "./frontend/symbols";

export interface Meta {
  sample_rate: number;
  n_fft: number;
  hop_length: number;
  n_mels: number;
  symbols: string[];
  sentence_pause: number;
  comma_pause: number;
  max_chunk_chars: number;
  files: string[];
}

export interface Session {
  run(feeds: Record<string, Tensor>): Promise<Record<string, Tensor>>;
}

export interface Sessions {
  encoder: Session;
  decoder: Session;
  vocoder: Session;
}

const PEAK_LIMIT = 0.98;

/** Repeat each row of means by its duration; also give each frame its position in the token. */
export function expand(
  means: Float32Array,
  durations: Float32Array,
  nMels: number,
): { frames: Float32Array; phase: Float32Array; count: number } {
  const counts = Array.from(durations, Math.trunc);
  const total = counts.reduce((a, b) => a + b, 0);
  const frames = new Float32Array(total * nMels);
  const phase = new Float32Array(total);
  let at = 0;
  counts.forEach((n, token) => {
    const row = means.subarray(token * nMels, (token + 1) * nMels);
    for (let k = 0; k < n; k++) {
      frames.set(row, (at + k) * nMels);
      phase[at + k] = (k + 0.5) / n;
    }
    at += n;
  });
  return { frames, phase, count: total };
}

export function limitPeak(wav: Float32Array): Float32Array {
  let peak = 0;
  for (const v of wav) peak = Math.max(peak, Math.abs(v));
  if (peak <= PEAK_LIMIT) return wav;
  const scale = PEAK_LIMIT / peak;
  return wav.map((v) => v * scale);
}

/** (T, mels) row-major -> (mels, T) row-major. */
function transpose(x: Float32Array, rows: number, cols: number): Float32Array {
  const out = new Float32Array(x.length);
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) out[c * rows + r] = x[r * cols + c];
  return out;
}

export class Engine {
  constructor(
    readonly meta: Meta,
    private g2p: G2P,
    private sessions: Sessions,
  ) {}

  /** Audio for one already-normalised chunk of text, without the trailing pause. */
  async chunk(text: string, speed = 1): Promise<Float32Array> {
    const { n_mels: nMels } = this.meta;
    const ids = encode(this.g2p.phonemize(text));
    const tokens = new Tensor("int64", BigInt64Array.from(ids, BigInt), [1, ids.length]);
    const speedTensor = new Tensor("float32", new Float32Array([speed]), [1]);
    const enc = await this.sessions.encoder.run({ tokens, speed: speedTensor });

    const { frames, phase, count } = expand(
      enc.means.data as Float32Array,
      enc.durations.data as Float32Array,
      nMels,
    );
    const dec = await this.sessions.decoder.run({
      expanded: new Tensor("float32", frames, [1, count, nMels]),
      phase: new Tensor("float32", phase, [1, count]),
    });
    let mel = transpose(dec.mel.data as Float32Array, count, nMels); // (mels, T)
    let length = count;
    if (length < 2) {
      // The inverse STFT needs two frames; the Python path repeats a one frame mel the same way.
      const doubled = new Float32Array(nMels * 2);
      for (let m = 0; m < nMels; m++) doubled.fill(mel[m], m * 2, m * 2 + 2);
      mel = doubled;
      length = 2;
    }
    const out = await this.sessions.vocoder.run({ mel: new Tensor("float32", mel, [1, nMels, length]) });
    return limitPeak(out.wav.data as Float32Array);
  }

  pauseSamples(chunk: string): number {
    const seconds = chunk.endsWith(",") ? this.meta.comma_pause : this.meta.sentence_pause;
    return Math.floor(seconds * this.meta.sample_rate);
  }
}
