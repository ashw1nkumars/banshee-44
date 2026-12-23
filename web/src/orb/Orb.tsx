import { useEffect, useRef } from "react";
import {
  BAND_COUNT,
  buildLattice,
  forcedBands,
  orbFrame,
  orbLabel,
  smoothBands,
  stepMix,
  targetMix,
  ROTATION_SECONDS,
  type Force,
  type Mix,
  type OrbFrame,
  type OrbState,
} from "./sphere";

interface Props {
  state: OrbState;
  /** live band levels from the playback analyser, or null */
  getBands: () => Float32Array | null;
  force: Force | null;
  /** 0..1 download progress, shown as a thin line under the label while loading */
  progress: number | null;
}

const MIN_FRAME_MS = 1000 / 60 - 1;
const LABEL_GAP = 28;
const LABEL_HEIGHT = 16;

/** Orb radius: 34 percent of the shorter stage side, 30 percent of the viewport width on phones. */
export function orbRadius(width: number, height: number, viewportWidth: number): number {
  if (viewportWidth < 720) return 0.3 * viewportWidth;
  return 0.34 * Math.min(width, height);
}

function reducedMotion() {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

export function Orb({ state, getBands, force, progress }: Props) {
  const stageRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const labelRef = useRef<HTMLDivElement>(null);
  const live = useRef({ state, getBands, force });
  useEffect(() => {
    live.current = { state, getBands, force };
  });
  const wake = useRef<() => void>(() => undefined);

  const shown = force?.state ?? state;

  useEffect(() => {
    wake.current();
  }, [shown]);

  useEffect(() => {
    const stage = stageRef.current!;
    const canvas = canvasRef.current!;
    const label = labelRef.current!;
    const g = canvas.getContext("2d")!;
    const lattice = buildLattice();
    const frame: OrbFrame = orbFrame(lattice, { time: 0, spin: 0, mix: targetMix("idle"), bands: new Float32Array(BAND_COUNT), radius: 1 });
    const style = getComputedStyle(canvas);
    const outer = style.getPropertyValue("--orb-outer").trim() || "currentColor";
    const core = style.getPropertyValue("--orb-core").trim() || "currentColor";

    let width = 0;
    let height = 0;
    let radius = 0;
    let cy = 0;
    let ratio = 1;
    const smoothed = new Float32Array(BAND_COUNT);
    let mix: Mix = targetMix(live.current.force?.state ?? live.current.state);
    let time = live.current.force?.time ?? 0;
    let spin = 0.6;
    let last = 0;
    let lastDraw = 0;
    let raf = 0;
    let peak = 0;
    let peakStamp = 0;

    const layout = () => {
      ratio = window.devicePixelRatio || 1;
      width = stage.clientWidth;
      height = stage.clientHeight;
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
      radius = orbRadius(width, height, window.innerWidth);
      const group = 2 * radius + LABEL_GAP + LABEL_HEIGHT;
      cy = Math.max(radius * 1.2, (height - group) / 2 + radius);
      label.style.top = `${Math.round(cy + radius + LABEL_GAP)}px`;
    };

    const draw = () => {
      orbFrame(lattice, { time, spin, mix, bands: smoothed, radius }, frame);
      g.setTransform(ratio, 0, 0, ratio, 0, 0);
      g.clearRect(0, 0, width, height);
      const cx = width / 2;
      for (const pass of [0, 1]) {
        g.fillStyle = pass === 0 ? outer : core;
        for (let i = 0; i < frame.count; i++) {
          const white = frame.core[i] >= 0.5;
          if (white !== (pass === 1)) continue;
          g.globalAlpha = white ? frame.alpha[i] : frame.alpha[i] * 0.7;
          g.beginPath();
          g.arc(cx + frame.x[i], cy + frame.y[i], frame.r[i], 0, Math.PI * 2);
          g.fill();
        }
      }
      g.globalAlpha = 1;
    };

    const tick = (now: number) => {
      raf = 0;
      if (document.hidden) return;
      raf = requestAnimationFrame(tick);
      if (now - lastDraw < MIN_FRAME_MS) return;
      const dt = Math.min(100, last ? now - last : 16);
      last = now;
      lastDraw = now;
      const { force: forced, state: current, getBands: read } = live.current;
      const wanted = forced?.state ?? current;
      mix = forced ? targetMix(wanted) : stepMix(mix, targetMix(wanted), dt);
      if (forced?.time !== null && forced?.time !== undefined) {
        time = forced.time;
      } else {
        time += dt / 1000;
        spin += ((2 * Math.PI) / ROTATION_SECONDS) * (dt / 1000) * (1 - mix.still);
      }
      const raw = forced ? (forced.state === "speaking" ? forcedBands(forced.level) : null) : read();
      if (raw) smoothBands(smoothed, raw, forced ? 1000 : dt);
      else smoothBands(smoothed, new Float32Array(BAND_COUNT), dt);
      draw();
      // test hook: the loudest band level seen while speaking
      for (let b = 0; b < BAND_COUNT; b++) peak = Math.max(peak, smoothed[b]);
      if (now - peakStamp > 100) {
        canvas.dataset.peak = peak.toFixed(3);
        peakStamp = now;
      }
    };

    const start = () => {
      if (reducedMotion()) {
        // still frame: idle pose, dimmed only for the states that dim
        mix = { ...targetMix("idle"), idle: 0, dim: targetMix(live.current.force?.state ?? live.current.state).dim };
        draw();
        return;
      }
      last = 0;
      if (!raf && !document.hidden) raf = requestAnimationFrame(tick);
    };
    wake.current = start;

    layout();
    start();
    const observer = new ResizeObserver(() => {
      layout();
      start();
      if (reducedMotion()) draw();
    });
    observer.observe(stage);
    const onVisibility = () => start();
    document.addEventListener("visibilitychange", onVisibility);
    const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
    motion.addEventListener("change", onVisibility);
    return () => {
      if (raf) cancelAnimationFrame(raf);
      observer.disconnect();
      document.removeEventListener("visibilitychange", onVisibility);
      motion.removeEventListener("change", onVisibility);
      wake.current = () => undefined;
    };
  }, []);

  const label = orbLabel(shown);
  return (
    <div className="orb-stage" ref={stageRef}>
      <canvas ref={canvasRef} className="orb-canvas" aria-hidden="true" data-state={shown} />
      <div className="orb-label" ref={labelRef}>
        <span role="status" aria-live="polite" className={shown === "composing" ? "ellipsis" : undefined}>
          {label}
        </span>
        <div className="orb-progress" data-active={progress !== null} aria-hidden={progress === null}>
          <span style={{ transform: `scaleX(${progress ?? 0})` }} />
        </div>
      </div>
    </div>
  );
}
