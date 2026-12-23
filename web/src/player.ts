// Gapless playback of chunks as they are synthesized, using the Web Audio clock.
// Everything plays through an AnalyserNode so the orb can follow the real signal.

import { bandsFromSpectrum } from "./orb/bands";
import { BAND_COUNT } from "./orb/sphere";

interface Segment {
  index: number;
  start: number;
  end: number;
  source: AudioBufferSourceNode;
}

export interface Position {
  /** which sentence is audible */
  index: number;
  /** seconds into that sentence's audio */
  offset: number;
}

export class Player {
  private ctx: AudioContext | null = null;
  private analyser: AnalyserNode | null = null;
  private spectrum = new Uint8Array(0);
  private segments: Segment[] = [];
  private nextStart = 0;

  constructor(private sampleRate: number) {}

  private context(): { ctx: AudioContext; analyser: AnalyserNode } {
    if (!this.ctx || !this.analyser) {
      this.ctx = new AudioContext();
      this.analyser = this.ctx.createAnalyser();
      this.analyser.fftSize = 1024;
      this.analyser.smoothingTimeConstant = 0;
      this.analyser.minDecibels = -85;
      this.analyser.maxDecibels = -25;
      this.analyser.connect(this.ctx.destination);
      this.spectrum = new Uint8Array(this.analyser.frequencyBinCount);
    }
    return { ctx: this.ctx, analyser: this.analyser };
  }

  /** Queue samples after whatever is already scheduled. `index` names the sentence they belong to. */
  async enqueue(samples: Float32Array, index = 0): Promise<number> {
    const { ctx, analyser } = this.context();
    if (ctx.state === "suspended") await ctx.resume();
    const buffer = ctx.createBuffer(1, samples.length, this.sampleRate);
    buffer.copyToChannel(samples as Float32Array<ArrayBuffer>, 0);
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(analyser);
    this.nextStart = Math.max(this.nextStart, ctx.currentTime + 0.02);
    const start = this.nextStart;
    source.start(start);
    this.nextStart += buffer.duration;
    this.segments.push({ index, start, end: this.nextStart, source });
    return buffer.duration;
  }

  /** Seconds of audio still waiting to play. */
  get remaining(): number {
    return this.ctx ? Math.max(0, this.nextStart - this.ctx.currentTime) : 0;
  }

  /** The sentence being heard right now, or null when nothing is playing. */
  current(): Position | null {
    if (!this.ctx) return null;
    const now = this.ctx.currentTime;
    const seg = this.segments.find((s) => now >= s.start && now < s.end);
    return seg ? { index: seg.index, offset: now - seg.start } : null;
  }

  /** Current spectrum folded into BAND_COUNT levels, read from the playback path. */
  bands(out: Float32Array = new Float32Array(BAND_COUNT)): Float32Array {
    if (!this.ctx || !this.analyser) return out.fill(0);
    this.analyser.getByteFrequencyData(this.spectrum as Uint8Array<ArrayBuffer>);
    return bandsFromSpectrum(this.spectrum, this.ctx.sampleRate, out);
  }

  stop(): void {
    for (const { source } of this.segments) {
      try {
        source.stop();
      } catch {
        // already finished
      }
    }
    this.segments = [];
    this.nextStart = 0;
    const ctx = this.ctx;
    this.ctx = null;
    this.analyser = null;
    void ctx?.close().catch(() => undefined);
  }
}
