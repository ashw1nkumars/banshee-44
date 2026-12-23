import { useEffect, useRef } from "react";

interface Props {
  chunks: Float32Array[];
  sampleRate: number;
}

const HEIGHT = 56;
const MIN_SECONDS = 6;

/** Peak envelope of everything synthesized so far, at a fixed time scale. */
export function Waveform({ chunks, sampleRate }: Props) {
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ratio = window.devicePixelRatio || 1;
    const width = canvas.clientWidth;
    canvas.width = width * ratio;
    canvas.height = HEIGHT * ratio;
    const g = canvas.getContext("2d")!;
    g.scale(ratio, ratio);
    g.clearRect(0, 0, width, HEIGHT);
    g.fillStyle = getComputedStyle(canvas).getPropertyValue("--bar") || "#9db7ff";

    const total = chunks.reduce((n, c) => n + c.length, 0) / sampleRate;
    const pxPerSample = width / (Math.max(total, MIN_SECONDS) * sampleRate);
    let offset = 0;
    for (const chunk of chunks) {
      const step = Math.max(1, Math.floor(1 / pxPerSample));
      for (let i = 0; i < chunk.length; i += step) {
        let peak = 0;
        for (let j = i; j < Math.min(i + step, chunk.length); j++) peak = Math.max(peak, Math.abs(chunk[j]));
        const h = Math.max(1, peak * HEIGHT);
        g.fillRect(Math.floor((offset + i) * pxPerSample), (HEIGHT - h) / 2, 1, h);
      }
      offset += chunk.length;
    }
  }, [chunks, sampleRate]);

  return <canvas ref={ref} className="wave" aria-label="waveform of the synthesized audio" />;
}
