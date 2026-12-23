import { describe, expect, it } from "vitest";
import { bandsFromSpectrum } from "./bands";
import {
  BAND_COUNT,
  BLEND_MS,
  PEAK_DISPLACEMENT,
  POINT_COUNT,
  bandLevel,
  buildLattice,
  forcedBands,
  orbFrame,
  parseForce,
  smoothBands,
  stepMix,
  targetMix,
  type Mix,
  type OrbState,
} from "./sphere";
import { orbRadius } from "./Orb";

const lattice = buildLattice();
const silent = new Float32Array(BAND_COUNT);
const frameFor = (state: OrbState, time: number, bands: ArrayLike<number> = silent, spin = 1) =>
  orbFrame(lattice, { time, spin, mix: targetMix(state), bands, radius: 100 });

describe("lattice", () => {
  it("has about 700 points, all on the unit sphere", () => {
    expect(lattice.count).toBe(POINT_COUNT);
    for (let i = 0; i < lattice.count; i++) {
      expect(Math.hypot(lattice.x[i], lattice.y[i], lattice.z[i])).toBeCloseTo(1, 5);
    }
  });
});

describe("orbFrame", () => {
  it("is a pure function of its input", () => {
    const a = frameFor("composing", 3.3);
    const b = frameFor("composing", 3.3);
    expect(Array.from(a.x)).toEqual(Array.from(b.x));
    expect(Array.from(a.alpha)).toEqual(Array.from(b.alpha));
  });

  it("makes near points larger and brighter than far ones, inside the 1.0 to 2.2 px range", () => {
    const f = frameFor("idle", 0);
    expect(Math.min(...f.r)).toBeGreaterThanOrEqual(1);
    expect(Math.max(...f.r)).toBeLessThanOrEqual(2.2 + 1e-6);
    expect(Math.min(...f.alpha)).toBeGreaterThanOrEqual(0.25 - 1e-6);
    expect(Math.max(...f.alpha)).toBeLessThanOrEqual(1);
  });

  it("breathes by about 1.5 percent while idle", () => {
    const extent = (t: number) => Math.max(...frameFor("idle", t).x.map(Math.abs));
    const a = extent(1.25);
    const b = extent(3.75);
    expect(a / b).toBeGreaterThan(1.02);
    expect(a / b).toBeLessThan(1.04);
  });

  it("stands still and dims to 30 percent without a model", () => {
    const a = frameFor("nomodel", 0);
    const b = frameFor("nomodel", 17.7);
    expect(Array.from(a.x)).toEqual(Array.from(b.x));
    expect(Array.from(a.y)).toEqual(Array.from(b.y));
    const idle = frameFor("idle", 0);
    expect(Math.max(...a.alpha)).toBeCloseTo(Math.max(...idle.alpha) * 0.3, 2);
  });

  it("moves points along the surface and sweeps a band while composing", () => {
    const idle = frameFor("idle", 2.2);
    const swirl = frameFor("composing", 2.2);
    expect(swirl.x.some((v, i) => Math.abs(v - idle.x[i]) > 1)).toBe(true);
    const later = frameFor("composing", 2.7);
    expect(Math.max(...swirl.alpha.map((v, i) => Math.abs(v - later.alpha[i])))).toBeGreaterThan(0.1);
  });

  it("pushes points outward with the audio level, by at most 18 percent", () => {
    const quiet = frameFor("speaking", 1, silent);
    const loud = frameFor("speaking", 1, new Float32Array(BAND_COUNT).fill(1));
    let grew = 0;
    let max = 0;
    for (let i = 0; i < lattice.count; i++) {
      const before = Math.hypot(quiet.x[i], quiet.y[i]);
      const after = Math.hypot(loud.x[i], loud.y[i]);
      if (after > before + 1e-3) grew++;
      max = Math.max(max, Math.hypot(loud.x[i] - quiet.x[i], loud.y[i] - quiet.y[i]));
    }
    expect(grew).toBeGreaterThan(lattice.count * 0.5);
    expect(max).toBeLessThanOrEqual(100 * PEAK_DISPLACEMENT * 1.01);
  });

  it("moves the equator for low bands and the poles for high bands", () => {
    const low = new Float32Array(BAND_COUNT);
    low[0] = 1;
    const high = new Float32Array(BAND_COUNT);
    high[BAND_COUNT - 1] = 1;
    expect(bandLevel(0, low)).toBe(1);
    expect(bandLevel(1, low)).toBe(0);
    expect(bandLevel(1, high)).toBe(1);
    expect(bandLevel(0, high)).toBe(0);
    const base = frameFor("speaking", 1, silent);
    const shift = (bands: Float32Array, wantEquator: boolean) => {
      const f = frameFor("speaking", 1, bands);
      let total = 0;
      for (let i = 0; i < lattice.count; i++) {
        const equator = Math.abs(lattice.y[i]) < 0.3;
        const pole = Math.abs(lattice.y[i]) > 0.8;
        if (wantEquator ? equator : pole) total += Math.hypot(f.x[i] - base.x[i], f.y[i] - base.y[i]);
      }
      return total;
    };
    expect(shift(low, true)).toBeGreaterThan(shift(low, false) * 5);
    expect(shift(high, false)).toBeGreaterThan(shift(high, true) * 2);
  });
});

describe("blending and smoothing", () => {
  it("takes 400 ms to cross-fade between states", () => {
    const target = targetMix("speaking");
    let mix: Mix = targetMix("idle");
    mix = stepMix(mix, target, BLEND_MS / 2);
    expect(mix.speaking).toBeCloseTo(0.5, 5);
    expect(mix.idle).toBeCloseTo(0.5, 5);
    mix = stepMix(mix, target, BLEND_MS);
    expect(mix).toEqual(target);
  });

  it("attacks faster than it releases", () => {
    const up = smoothBands(new Float32Array(BAND_COUNT), new Float32Array(BAND_COUNT).fill(1), 60);
    const down = smoothBands(new Float32Array(BAND_COUNT).fill(1), silent, 60);
    expect(up[0]).toBeGreaterThan(0.6);
    expect(1 - down[0]).toBeLessThan(0.35);
    expect(up[0]).toBeGreaterThan(1 - down[0]);
  });
});

describe("forced state for screenshots", () => {
  it("parses the query string", () => {
    expect(parseForce("?orb=speaking&level=0.7&t=12")).toEqual({ state: "speaking", level: 0.7, time: 12 });
    expect(parseForce("?orb=nomodel")).toEqual({ state: "nomodel", level: 0.6, time: null });
    expect(parseForce("?orb=bogus")).toBeNull();
    expect(parseForce("")).toBeNull();
    expect(parseForce("?orb=speaking&level=9")?.level).toBe(1);
  });

  it("gives deterministic bands that fall from low to high frequencies", () => {
    const a = forcedBands(0.7);
    expect(Array.from(a)).toEqual(Array.from(forcedBands(0.7)));
    expect(a[0]).toBeGreaterThan(a[BAND_COUNT - 1]);
    expect(Math.max(...a)).toBeLessThanOrEqual(0.7 + 1e-6);
  });
});

describe("bandsFromSpectrum", () => {
  const bins = 512;
  const rate = 22050;
  it("reads silence as zeros", () => {
    expect(Math.max(...bandsFromSpectrum(new Uint8Array(bins), rate))).toBe(0);
  });
  it("puts low-frequency energy in low bands and high in high bands", () => {
    const binHz = rate / 2 / bins;
    const low = new Uint8Array(bins);
    low[Math.round(150 / binHz)] = 200;
    const high = new Uint8Array(bins);
    high[Math.round(6000 / binHz)] = 200;
    const lo = bandsFromSpectrum(low, rate);
    const hi = bandsFromSpectrum(high, rate);
    expect(lo.findIndex((v) => v > 0)).toBeLessThan(6);
    expect(hi.findIndex((v) => v > 0)).toBeGreaterThan(16);
    expect(Math.max(...lo)).toBeLessThanOrEqual(1);
  });
});

describe("orbRadius", () => {
  it("uses 34 percent of the shorter stage side on desktop", () => {
    expect(orbRadius(700, 400, 1440)).toBeCloseTo(136);
  });
  it("uses 30 percent of the viewport width on phones", () => {
    expect(orbRadius(390, 344, 390)).toBeCloseTo(117);
  });
});
