import { useEffect, useRef } from "react";
import { BAR_GAP, BAR_WIDTH, barCount, barPeaks, seekTime, spanSeconds } from "./bars";

interface Props {
  chunks: Float32Array[];
  sampleRate: number;
  /** playback position in seconds, read every frame */
  getHead: () => number;
  onSeek: (seconds: number) => void;
}

const HEIGHT = 48;

/** Mirrored bars of the synthesized audio; the part already played is in the accent colour. */
export function Waveform({ chunks, sampleRate, getHead, onSeek }: Props) {
  const ref = useRef<HTMLCanvasElement>(null);
  const live = useRef({ chunks, sampleRate, getHead });
  useEffect(() => {
    live.current = { chunks, sampleRate, getHead };
  });
  const total = chunks.reduce((n, c) => n + c.length, 0) / sampleRate;

  useEffect(() => {
    const canvas = ref.current!;
    const g = canvas.getContext("2d")!;
    const style = getComputedStyle(canvas);
    const accent = style.getPropertyValue("--accent").trim() || "currentColor";
    const rest = style.getPropertyValue("--subtle").trim() || "currentColor";
    let peaks: Float32Array = new Float32Array(0);
    let key = "";
    let drawn = "";
    let raf = 0;
    let width = 0;
    let ratio = 1;

    const frame = () => {
      raf = requestAnimationFrame(frame);
      if (document.hidden) return;
      const { chunks: data, sampleRate: rate, getHead: head } = live.current;
      const secs = data.reduce((n, c) => n + c.length, 0) / rate;
      const w = canvas.clientWidth;
      if (w !== width || window.devicePixelRatio !== ratio) {
        width = w;
        ratio = window.devicePixelRatio || 1;
        canvas.width = Math.round(w * ratio);
        canvas.height = Math.round(HEIGHT * ratio);
        key = "";
      }
      const bars = barCount(w);
      const k = `${bars}:${data.length}:${secs.toFixed(3)}`;
      if (k !== key) {
        peaks = barPeaks(data, rate, bars, spanSeconds(secs));
        key = k;
        drawn = "";
      }
      const span = spanSeconds(secs);
      const playedBars = Math.floor((Math.min(head(), secs) / span) * bars);
      const stamp = `${k}:${playedBars}`;
      if (stamp === drawn) return;
      drawn = stamp;
      canvas.setAttribute("aria-valuenow", head().toFixed(1));
      g.setTransform(ratio, 0, 0, ratio, 0, 0);
      g.clearRect(0, 0, w, HEIGHT);
      for (let b = 0; b < bars; b++) {
        const level = peaks[b];
        const h = Number.isNaN(level) ? 2 : Math.max(2, Math.min(1, level * 2.2) * (HEIGHT - 4));
        g.fillStyle = !Number.isNaN(level) && b < playedBars ? accent : rest;
        g.globalAlpha = Number.isNaN(level) ? 0.6 : 1;
        g.fillRect(b * (BAR_WIDTH + BAR_GAP), (HEIGHT - h) / 2, BAR_WIDTH, h);
      }
      g.globalAlpha = 1;
    };
    raf = requestAnimationFrame(frame);
    return () => cancelAnimationFrame(raf);
  }, []);

  const hasAudio = total > 0;
  return (
    <canvas
      ref={ref}
      className="wave"
      role="slider"
      tabIndex={hasAudio ? 0 : -1}
      aria-label="playback position, click or use arrow keys to seek"
      aria-valuemin={0}
      aria-valuemax={Math.round(total * 10) / 10}
      aria-valuenow={0}
      aria-disabled={!hasAudio}
      data-empty={!hasAudio}
      onClick={(e) => {
        if (!hasAudio) return;
        const rect = e.currentTarget.getBoundingClientRect();
        onSeek(seekTime(e.clientX - rect.left, rect.width, total));
      }}
      onKeyDown={(e) => {
        if (!hasAudio) return;
        const delta = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
        if (!delta) return;
        e.preventDefault();
        onSeek(Math.min(Math.max(0, getHead() + delta), Math.max(0, total - 0.05)));
      }}
    />
  );
}
