// Gapless playback of chunks as they are synthesized, using the Web Audio clock.

export class Player {
  private ctx: AudioContext | null = null;
  private sources: AudioBufferSourceNode[] = [];
  private nextStart = 0;

  constructor(private sampleRate: number) {}

  /** Queue samples after whatever is already scheduled. Returns the duration in seconds. */
  async enqueue(samples: Float32Array): Promise<number> {
    this.ctx ??= new AudioContext();
    if (this.ctx.state === "suspended") await this.ctx.resume();
    const buffer = this.ctx.createBuffer(1, samples.length, this.sampleRate);
    buffer.copyToChannel(samples as Float32Array<ArrayBuffer>, 0);
    const source = this.ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(this.ctx.destination);
    this.nextStart = Math.max(this.nextStart, this.ctx.currentTime + 0.02);
    source.start(this.nextStart);
    this.sources.push(source);
    this.nextStart += buffer.duration;
    return buffer.duration;
  }

  /** Seconds of audio still waiting to play. */
  get remaining(): number {
    return this.ctx ? Math.max(0, this.nextStart - this.ctx.currentTime) : 0;
  }

  stop(): void {
    for (const source of this.sources) {
      try {
        source.stop();
      } catch {
        // already finished
      }
    }
    this.sources = [];
    this.nextStart = 0;
  }
}
