// The orb as a pure function: (time, spin, state mix, band levels) -> projected points.
// Nothing here touches the DOM, so tests and screenshots can drive it directly.

export const POINT_COUNT = 700;
export const BAND_COUNT = 24;
export const BLEND_MS = 400;
export const ATTACK_MS = 60;
export const RELEASE_MS = 180;
export const PEAK_DISPLACEMENT = 0.18;
export const ROTATION_SECONDS = 40;

export type OrbState = "idle" | "composing" | "speaking" | "nomodel" | "loading";

/** Weights in 0..1. idle, composing and speaking cross-fade; still and dim are independent. */
export interface Mix {
  idle: number;
  composing: number;
  speaking: number;
  still: number;
  dim: number;
}

export interface Lattice {
  count: number;
  x: Float32Array;
  y: Float32Array;
  z: Float32Array;
  /** stable per-point value in 0..1, used to roughen the speaking displacement */
  hash: Float32Array;
}

export interface OrbInput {
  /** seconds, drives breathing, swirl and the equator sweep */
  time: number;
  /** accumulated rotation in radians; the component integrates it so it can pause without a jump */
  spin: number;
  mix: Mix;
  /** BAND_COUNT levels in 0..1, low frequencies first */
  bands: ArrayLike<number>;
  /** sphere radius in pixels */
  radius: number;
}

export interface OrbFrame {
  count: number;
  /** pixels relative to the orb centre */
  x: Float32Array;
  y: Float32Array;
  /** point radius in pixels */
  r: Float32Array;
  alpha: Float32Array;
  /** 0 = outer (accent) colour, 1 = core (white) */
  core: Float32Array;
}

const TILT = 0.42;
const VIEW = 0.32;

/** Fibonacci lattice: evenly spread points on the unit sphere. */
export function buildLattice(count = POINT_COUNT): Lattice {
  const x = new Float32Array(count);
  const y = new Float32Array(count);
  const z = new Float32Array(count);
  const hash = new Float32Array(count);
  const golden = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < count; i++) {
    const yy = 1 - ((i + 0.5) / count) * 2;
    const ring = Math.sqrt(1 - yy * yy);
    const phi = i * golden;
    x[i] = Math.cos(phi) * ring;
    y[i] = yy;
    z[i] = Math.sin(phi) * ring;
    const s = Math.sin(i * 12.9898 + 4.1414) * 43758.5453;
    hash[i] = s - Math.floor(s);
  }
  return { count, x, y, z, hash };
}

export function targetMix(state: OrbState): Mix {
  return {
    idle: state === "idle" || state === "loading" ? 1 : 0,
    composing: state === "composing" ? 1 : 0,
    speaking: state === "speaking" ? 1 : 0,
    still: state === "nomodel" ? 1 : 0,
    dim: state === "nomodel" || state === "loading" ? 1 : 0,
  };
}

/** Move every weight toward its target so a full change takes BLEND_MS. */
export function stepMix(mix: Mix, target: Mix, dtMs: number): Mix {
  const step = Math.min(1, dtMs / BLEND_MS);
  const move = (a: number, b: number) => (a < b ? Math.min(b, a + step) : Math.max(b, a - step));
  return {
    idle: move(mix.idle, target.idle),
    composing: move(mix.composing, target.composing),
    speaking: move(mix.speaking, target.speaking),
    still: move(mix.still, target.still),
    dim: move(mix.dim, target.dim),
  };
}

/** Per-band attack and release smoothing, so the orb moves like a voice and not like a meter. */
export function smoothBands(current: Float32Array, target: ArrayLike<number>, dtMs: number): Float32Array {
  for (let b = 0; b < current.length; b++) {
    const goal = target[b] ?? 0;
    const tau = goal > current[b] ? ATTACK_MS : RELEASE_MS;
    current[b] += (goal - current[b]) * (1 - Math.exp(-dtMs / tau));
  }
  return current;
}

/** Latitude to band: the equator (|y| = 0) reads band 0, the poles read the last band. */
export function bandLevel(absY: number, bands: ArrayLike<number>): number {
  const at = Math.min(1, Math.max(0, absY)) * (BAND_COUNT - 1);
  const lo = Math.floor(at);
  const hi = Math.min(BAND_COUNT - 1, lo + 1);
  const f = at - lo;
  return (bands[lo] ?? 0) * (1 - f) + (bands[hi] ?? 0) * f;
}

const smoothstep = (a: number, b: number, v: number) => {
  const t = Math.min(1, Math.max(0, (v - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

export function orbFrame(lattice: Lattice, input: OrbInput, out?: OrbFrame): OrbFrame {
  const n = lattice.count;
  const frame: OrbFrame = out ?? {
    count: n,
    x: new Float32Array(n),
    y: new Float32Array(n),
    r: new Float32Array(n),
    alpha: new Float32Array(n),
    core: new Float32Array(n),
  };
  const { time, spin, mix, bands, radius } = input;
  const breathe = 1 + 0.015 * Math.sin((2 * Math.PI * time) / 5) * mix.idle;
  const head = 2 * Math.PI * (time - Math.floor(time));
  const cs = Math.cos(spin);
  const ss = Math.sin(spin);
  const ct = Math.cos(TILT);
  const st = Math.sin(TILT);
  const cv = Math.cos(VIEW);
  const sv = Math.sin(VIEW);
  const dimFactor = 1 - 0.7 * mix.dim;

  for (let i = 0; i < n; i++) {
    const lx = lattice.x[i];
    const ly = lattice.y[i];
    const lz = lattice.z[i];

    // composing: points drift along the surface, a different angle per latitude
    const swirl = mix.composing * 0.6 * Math.sin(1.3 * time + 3.4 * ly);
    const cw = Math.cos(swirl);
    const sw = Math.sin(swirl);
    const x1 = lx * cw + lz * sw;
    const z1 = -lx * sw + lz * cw;

    // speaking: push outward along the normal by the live level of this latitude band
    const lon0 = Math.atan2(lz, lx);
    const grain = 0.65 + 0.35 * lattice.hash[i];
    const wave = 0.82 + 0.18 * Math.sin(3 * lon0 + 5 * time);
    const push = mix.speaking * PEAK_DISPLACEMENT * bandLevel(Math.abs(ly), bands) * grain * wave;
    const scale = breathe * (1 + push);

    // spin about the sphere's own axis, then tilt the axis, then tip the pole toward the viewer
    const x2 = (x1 * cs + z1 * ss) * scale;
    const z2 = (-x1 * ss + z1 * cs) * scale;
    const y2 = ly * scale;
    const x3 = x2 * ct - y2 * st;
    const y3 = x2 * st + y2 * ct;
    const y4 = y3 * cv - z2 * sv;
    const z4 = y3 * sv + z2 * cv;

    const near = Math.min(1, Math.max(0, (z4 / scale + 1) / 2));
    let r = 1 + 1.2 * near;
    let alpha = 0.25 + 0.75 * near;
    let core = smoothstep(0.55, 1, near) * 0.9;

    // composing: a band of brighter points sweeps the equator once per second
    if (mix.composing > 0) {
      const lon = Math.atan2(z1, x1);
      let d = lon - head;
      d -= 2 * Math.PI * Math.round(d / (2 * Math.PI));
      const g = mix.composing * Math.exp(-((d / 0.5) ** 2)) * Math.exp(-((ly / 0.38) ** 2));
      alpha += 0.55 * g;
      r += 0.9 * g;
      core += g;
    }
    if (mix.speaking > 0) {
      core += (0.6 * push) / PEAK_DISPLACEMENT;
      r += (1.2 * push) / PEAK_DISPLACEMENT;
    }

    frame.x[i] = x3 * radius;
    frame.y[i] = -y4 * radius;
    frame.r[i] = r;
    frame.alpha[i] = Math.min(1, alpha) * dimFactor;
    frame.core[i] = Math.min(1, core);
  }
  return frame;
}

/** Deterministic band levels for screenshots: a gentle slope from low to high frequencies. */
export function forcedBands(level: number): Float32Array {
  const out = new Float32Array(BAND_COUNT);
  const l = Math.min(1, Math.max(0, level));
  for (let b = 0; b < BAND_COUNT; b++) {
    const slope = 1 - 0.8 * (b / (BAND_COUNT - 1));
    const ripple = 0.7 + 0.3 * Math.cos(b * 1.1);
    out[b] = l * slope * ripple;
  }
  return out;
}

export interface Force {
  state: OrbState;
  level: number;
  /** freeze the clock at this many seconds, so a screenshot is reproducible */
  time: number | null;
}

const FORCEABLE: OrbState[] = ["idle", "composing", "speaking", "nomodel", "loading"];

/** `?orb=speaking&level=0.7&t=12`: for screenshots only. */
export function parseForce(search: string): Force | null {
  const params = new URLSearchParams(search);
  const raw = params.get("orb");
  const state = FORCEABLE.find((s) => s === raw);
  if (!state) return null;
  const level = Number(params.get("level") ?? 0.6);
  const t = params.get("t");
  return {
    state,
    level: Number.isFinite(level) ? Math.min(1, Math.max(0, level)) : 0.6,
    time: t !== null && Number.isFinite(Number(t)) ? Number(t) : null,
  };
}

export function orbLabel(state: OrbState): string {
  switch (state) {
    case "idle":
      return "idle";
    case "composing":
      return "composing";
    case "speaking":
      return "speaking";
    case "loading":
      return "loading model";
    case "nomodel":
      return "no model";
  }
}
