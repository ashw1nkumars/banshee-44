import { describe, expect, it } from "vitest";
import { barCount, barPeaks, seekTime, spanSeconds } from "./bars";

describe("waveform bars", () => {
  it("fits 2 px bars with 2 px gaps", () => {
    expect(barCount(400)).toBe(100);
    expect(barCount(1)).toBe(1);
  });

  it("keeps a fixed time scale until the audio is longer than six seconds", () => {
    expect(spanSeconds(2)).toBe(6);
    expect(spanSeconds(9)).toBe(9);
  });

  it("marks bars past the audio as empty and takes the peak of the rest", () => {
    const rate = 100;
    const chunk = new Float32Array(300); // 3 s
    chunk[10] = 0.5;
    chunk[250] = -0.9;
    const peaks = barPeaks([chunk], rate, 60, 6); // 10 samples per bar
    expect(peaks[1]).toBeCloseTo(0.5);
    expect(peaks[25]).toBeCloseTo(0.9);
    expect(peaks[0]).toBe(0);
    expect(Number.isNaN(peaks[40])).toBe(true);
  });

  it("maps a click to seconds and stays inside the audio", () => {
    expect(seekTime(100, 400, 4)).toBeCloseTo(1.5);
    expect(seekTime(400, 400, 4)).toBeCloseTo(3.95);
    expect(seekTime(-10, 400, 4)).toBe(0);
  });
});
