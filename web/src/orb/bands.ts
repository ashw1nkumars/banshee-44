import { BAND_COUNT } from "./sphere";

const LOW_HZ = 80;
const HIGH_HZ = 8000;
const GAIN = 1.5;

/**
 * Fold an AnalyserNode byte spectrum into BAND_COUNT levels in 0..1 on a log frequency axis
 * (80 Hz to 8 kHz), taking the loudest bin in each band. Low bands come first.
 */
export function bandsFromSpectrum(
  spectrum: Uint8Array,
  sampleRate: number,
  out: Float32Array = new Float32Array(BAND_COUNT),
): Float32Array {
  const binHz = sampleRate / 2 / spectrum.length;
  const ratio = HIGH_HZ / LOW_HZ;
  for (let b = 0; b < BAND_COUNT; b++) {
    const from = LOW_HZ * ratio ** (b / BAND_COUNT);
    const to = LOW_HZ * ratio ** ((b + 1) / BAND_COUNT);
    const first = Math.max(0, Math.floor(from / binHz));
    const last = Math.min(spectrum.length - 1, Math.max(first, Math.ceil(to / binHz) - 1));
    let peak = 0;
    for (let k = first; k <= last; k++) peak = Math.max(peak, spectrum[k]);
    out[b] = Math.min(1, (peak / 255) * GAIN);
  }
  return out;
}
