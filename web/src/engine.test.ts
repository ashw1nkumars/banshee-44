import { readFileSync } from "node:fs";
import { Tensor } from "onnxruntime-web/wasm";
import { describe, expect, it } from "vitest";
import fixtures from "./frontend/fixtures.json";
import { Engine, expand, limitPeak, type Meta, type Session } from "./engine";
import { G2P, parseCmudict } from "./frontend/g2p";
import { SYMBOLS } from "./frontend/symbols";

const meta: Meta = {
  sample_rate: 22050,
  n_fft: 1024,
  hop_length: 256,
  n_mels: 4,
  symbols: SYMBOLS,
  sentence_pause: 0.18,
  comma_pause: 0.08,
  max_chunk_chars: 220,
  files: [],
};

const g2p = new G2P(
  parseCmudict(
    readFileSync(new URL("../../tests/fixtures/cmudict_excerpt.dict", import.meta.url), "utf8"),
  ),
);

describe("expand", () => {
  it("matches the Python reference", () => {
    const { means, durations, frames, phase } = fixtures.expand;
    const out = expand(Float32Array.from(means.flat()), Float32Array.from(durations), 4);
    expect(out.count).toBe(6);
    expect(Array.from(out.frames)).toEqual(frames.flat().map((v) => Math.fround(v)));
    out.phase.forEach((v, i) => expect(v).toBeCloseTo(phase[i], 6));
  });
});

describe("limitPeak", () => {
  it("scales loud audio below full scale and leaves quiet audio alone", () => {
    expect(Math.max(...limitPeak(Float32Array.from([5, -2, 1])))).toBeCloseTo(0.98, 6);
    const quiet = Float32Array.from([0.5, -0.2]);
    expect(limitPeak(quiet)).toBe(quiet);
  });
});

describe("Engine.chunk", () => {
  function fakeSessions(durationPerToken: number) {
    const seen: Record<string, number[]> = {};
    const encoder: Session = {
      async run(feeds) {
        const n = feeds.tokens.dims[1];
        seen.tokens = [n];
        return {
          means: new Tensor("float32", new Float32Array(n * 4).fill(0.5), [1, n, 4]),
          durations: new Tensor("float32", new Float32Array(n).fill(durationPerToken), [1, n]),
        };
      },
    };
    const decoder: Session = {
      async run(feeds) {
        seen.expanded = [...feeds.expanded.dims];
        return { mel: new Tensor("float32", feeds.expanded.data as Float32Array, feeds.expanded.dims) };
      },
    };
    const vocoder: Session = {
      async run(feeds) {
        seen.mel = [...feeds.mel.dims];
        const frames = feeds.mel.dims[2];
        return { wav: new Tensor("float32", new Float32Array((frames - 1) * 256).fill(3), [1, (frames - 1) * 256]) };
      },
    };
    return { sessions: { encoder, decoder, vocoder }, seen };
  }

  it("wires the three graphs with consistent shapes and limits the peak", async () => {
    const { sessions, seen } = fakeSessions(3);
    const engine = new Engine(meta, g2p, sessions);
    const wav = await engine.chunk("hello world.");
    const tokens = seen.tokens[0];
    expect(seen.expanded).toEqual([1, tokens * 3, 4]);
    expect(seen.mel).toEqual([1, 4, tokens * 3]);
    expect(wav.length).toBe((tokens * 3 - 1) * 256);
    expect(Math.max(...wav)).toBeCloseTo(0.98, 6);
  });

  it("repeats a single frame so the vocoder gets two", async () => {
    const { sessions, seen } = fakeSessions(1);
    const wav = await new Engine(meta, g2p, sessions).chunk("a");
    expect(seen.mel).toEqual([1, 4, 2]);
    expect(wav.length).toBe(256);
  });

  it("uses a shorter pause after a comma", () => {
    const engine = new Engine(meta, g2p, fakeSessions(1).sessions);
    expect(engine.pauseSamples("hello,")).toBeLessThan(engine.pauseSamples("hello."));
  });
});
