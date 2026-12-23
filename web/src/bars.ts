export const BAR_WIDTH = 2;
export const BAR_GAP = 2;
export const MIN_SECONDS = 6;

/** How many bars fit across a width. */
export function barCount(width: number): number {
  return Math.max(1, Math.floor((width + BAR_GAP) / (BAR_WIDTH + BAR_GAP)));
}

/** Seconds covered by the whole row: at least MIN_SECONDS so the scale does not jump early on. */
export function spanSeconds(totalSeconds: number): number {
  return Math.max(totalSeconds, MIN_SECONDS);
}

/**
 * Peak level per bar over a fixed time scale. Bars past the end of the audio are NaN, so the
 * caller can draw them as empty. Levels are in 0..1.
 */
export function barPeaks(chunks: Float32Array[], sampleRate: number, bars: number, span: number): Float32Array {
  const out = new Float32Array(bars).fill(Number.NaN);
  const samplesPerBar = (span * sampleRate) / bars;
  const total = chunks.reduce((n, c) => n + c.length, 0);
  const filled = Math.min(bars, Math.ceil(total / samplesPerBar));
  for (let b = 0; b < filled; b++) out[b] = 0;
  let offset = 0;
  for (const chunk of chunks) {
    const step = Math.max(1, Math.floor(samplesPerBar / 64));
    for (let i = 0; i < chunk.length; i += step) {
      const bar = Math.floor((offset + i) / samplesPerBar);
      if (bar >= bars) break;
      const v = Math.abs(chunk[i]);
      if (v > out[bar]) out[bar] = v;
    }
    offset += chunk.length;
  }
  return out;
}

/** Seconds for a click or touch at `x` within a row of `width`, kept inside the audio. */
export function seekTime(x: number, width: number, totalSeconds: number): number {
  const t = (x / Math.max(1, width)) * spanSeconds(totalSeconds);
  return Math.min(Math.max(0, t), Math.max(0, totalSeconds - 0.05));
}
