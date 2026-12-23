import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { Engine, Meta } from "./engine";
import { splitChunks } from "./frontend/chunks";
import { G2P, type Dictionary } from "./frontend/g2p";
import { loadDictionary, loadEngine, loadMeta } from "./load";
import { Orb } from "./orb/Orb";
import { BAND_COUNT, parseForce, type OrbState } from "./orb/sphere";
import { Player } from "./player";
import { Waveform } from "./Waveform";

const SAMPLE =
  "Hello, I am banshee forty four, a small voice that runs entirely in your browser. " +
  "Nothing you type here leaves this page.";
const REPO_URL = "https://github.com/ashw1nkumars/banshee-44";

type Load =
  | { kind: "loading" }
  | { kind: "ready"; engine: Engine }
  | { kind: "no-model"; dictionary: Dictionary | null }
  | { kind: "unsupported" }
  | { kind: "error"; message: string };

type Step = "queued" | "working" | "done";
type Status = "active" | "spoken" | "upcoming";

interface Metrics {
  firstAudioMs: number | null;
  synthMs: number;
  audioMs: number;
}

const EMPTY: Metrics = { firstAudioMs: null, synthMs: 0, audioMs: 0 };

function supported() {
  return typeof WebAssembly === "object" && "AudioContext" in window;
}

export function App() {
  const [load, setLoad] = useState<Load>(supported() ? { kind: "loading" } : { kind: "unsupported" });
  const [dictionary, setDictionary] = useState<Dictionary | null>(null);
  const [meta, setMeta] = useState<Meta | null>(null);
  const [progress, setProgress] = useState(0);
  const [text, setText] = useState(SAMPLE);
  const [speed, setSpeed] = useState(1);
  const [steps, setSteps] = useState<Step[]>([]);
  const [audio, setAudio] = useState<Float32Array[]>([]);
  const [runChunks, setRunChunks] = useState<string[]>([]);
  const [metrics, setMetrics] = useState<Metrics>(EMPTY);
  const [running, setRunning] = useState(false);
  const [active, setActive] = useState(-1);
  const [issue, setIssue] = useState<string | null>(null);
  const run = useRef(0);
  const player = useRef<Player | null>(null);
  const audioRef = useRef<Float32Array[]>([]);
  const headRef = useRef(0);
  const sampleRate = useRef(22050);
  const bandBuffer = useRef(new Float32Array(BAND_COUNT));
  const force = useMemo(() => parseForce(window.location.search), []);

  useEffect(() => {
    if (!supported()) return;
    (async () => {
      const [dict, m] = await Promise.all([loadDictionary(), loadMeta()]);
      setDictionary(dict);
      setMeta(m);
      if (m) sampleRate.current = m.sample_rate;
      if (!dict || !m) return setLoad({ kind: "no-model", dictionary: dict });
      try {
        let shown = 0;
        const engine = await loadEngine(dict, m, (f) => {
          if (f - shown > 0.004 || f === 1) {
            shown = f;
            setProgress(f);
          }
        });
        setLoad({ kind: "ready", engine });
      } catch (error) {
        setLoad({ kind: "error", message: String(error) });
      }
    })();
  }, []);

  const chunks = useMemo(() => splitChunks(text), [text]);
  const g2p = useMemo(() => (dictionary ? new G2P(dictionary) : null), [dictionary]);

  /** Seconds of audio before sentence `index`. */
  const before = useCallback(
    (index: number) => audioRef.current.slice(0, index).reduce((n, c) => n + c.length, 0) / sampleRate.current,
    [],
  );

  const getHead = useCallback(() => {
    const at = player.current?.current();
    if (at) headRef.current = before(at.index) + at.offset;
    return headRef.current;
  }, [before]);

  // Follow the audible sentence; also settle the playhead at the end when playback finishes.
  useEffect(() => {
    let was = false;
    const id = window.setInterval(() => {
      const at = player.current?.current() ?? null;
      setActive(at ? at.index : -1);
      if (was && !at && player.current && player.current.remaining <= 0) {
        headRef.current = audioRef.current.reduce((n, c) => n + c.length, 0) / sampleRate.current;
      }
      was = at !== null;
    }, 60);
    return () => window.clearInterval(id);
  }, []);

  const stop = useCallback(() => {
    run.current += 1;
    player.current?.stop();
    setRunning(false);
    setSteps((s) => s.map((v) => (v === "working" ? "queued" : v)));
  }, []);

  const speak = useCallback(async () => {
    if (load.kind !== "ready") return;
    const { engine } = load;
    const mine = ++run.current;
    player.current?.stop();
    player.current = new Player(engine.meta.sample_rate);
    const started = performance.now();
    const list = splitChunks(text);
    setRunning(true);
    setIssue(null);
    setAudio([]);
    audioRef.current = [];
    headRef.current = 0;
    setMetrics(EMPTY);
    setRunChunks(list);
    setSteps(list.map(() => "queued"));

    let synthMs = 0;
    let audioMs = 0;
    let firstAudioMs: number | null = null;
    try {
      for (let i = 0; i < list.length; i++) {
        if (run.current !== mine) return;
        setSteps((s) => s.map((v, k) => (k === i ? "working" : v)));
        await new Promise((resolve) => setTimeout(resolve)); // let the page repaint before compute
        const t0 = performance.now();
        const wav = await engine.chunk(list[i], speed);
        synthMs += performance.now() - t0;
        const samples = new Float32Array(wav.length + engine.pauseSamples(list[i]));
        samples.set(wav);
        if (run.current !== mine) return;
        audioRef.current = [...audioRef.current, samples];
        await player.current!.enqueue(samples, i);
        firstAudioMs ??= performance.now() - started;
        audioMs += (samples.length / engine.meta.sample_rate) * 1000;
        setAudio(audioRef.current);
        setMetrics({ firstAudioMs, synthMs, audioMs });
        setSteps((s) => s.map((v, k) => (k === i ? "done" : v)));
      }
    } catch (error) {
      if (run.current === mine) {
        setIssue(`Could not synthesize this text. ${error instanceof Error ? error.message : String(error)}`);
        setSteps((s) => s.map((v) => (v === "working" ? "queued" : v)));
      }
    }
    if (run.current === mine) setRunning(false);
  }, [load, text, speed]);

  /** Click a finished sentence to hear it again. */
  const replay = useCallback(
    async (index: number) => {
      const samples = audioRef.current[index];
      if (!samples) return;
      run.current += 1;
      setRunning(false);
      setSteps((s) => s.map((v) => (v === "working" ? "queued" : v)));
      player.current?.stop();
      player.current = new Player(sampleRate.current);
      headRef.current = before(index);
      await player.current.enqueue(samples, index);
    },
    [before],
  );

  /** Click on the waveform: play from there, then on through the sentences that exist. */
  const seek = useCallback(
    async (seconds: number) => {
      const data = audioRef.current;
      let start = 0;
      for (let i = 0; i < data.length; i++) {
        const len = data[i].length / sampleRate.current;
        if (seconds < start + len) {
          player.current?.stop();
          const next = new Player(sampleRate.current);
          player.current = next;
          headRef.current = seconds;
          await next.enqueue(data[i].subarray(Math.floor((seconds - start) * sampleRate.current)), i);
          for (let j = i + 1; j < audioRef.current.length; j++) await next.enqueue(audioRef.current[j], j);
          return;
        }
        start += len;
      }
    },
    [],
  );

  useEffect(() => () => player.current?.stop(), []);

  const rtf = metrics.audioMs > 0 ? metrics.synthMs / metrics.audioMs : null;
  const ready = load.kind === "ready";
  const playing = active >= 0;
  const busy = running || playing;
  const composing = running && steps.includes("working");

  let orb: OrbState = "idle";
  if (load.kind === "loading") orb = "loading";
  else if (load.kind !== "ready") orb = "nomodel";
  else if (playing) orb = "speaking";
  else if (composing) orb = "composing";

  const getBands = useCallback(() => (player.current ? player.current.bands(bandBuffer.current) : null), []);

  const status = (i: number): Status => {
    if (runChunks[i] !== chunks[i] || steps[i] === undefined) return "upcoming";
    if (active === i) return "active";
    if (active >= 0) return i < active ? "spoken" : "upcoming";
    return steps[i] === "done" ? "spoken" : "upcoming";
  };

  return (
    <main>
      <header className="top">
        <div>
          <h1>banshee-44</h1>
          <p>small text-to-speech, running in your browser</p>
        </div>
        <a className="repo" href={REPO_URL} rel="noreferrer">
          GitHub
          <svg viewBox="0 0 20 20" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true">
            <path d="M6 14 14 6M7.5 6H14v6.5" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
        </a>
      </header>

      <Orb state={orb} getBands={getBands} force={force} progress={load.kind === "loading" ? progress : null} />

      <section className="compose" aria-label="text to speak">
        <div className="field-head">
          <label htmlFor="text" className="field-label">
            text
          </label>
          <span className="hint">cmd or ctrl + enter to speak</span>
        </div>
        <textarea
          id="text"
          value={text}
          rows={3}
          spellCheck={false}
          placeholder="type something to hear it"
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
              e.preventDefault();
              if (ready && chunks.length > 0) void speak();
            }
          }}
        />
        <div className="field-foot">
          <p className="msg" role={issue || load.kind === "error" ? "alert" : "status"}>
            <Message load={load} issue={issue} dictionary={dictionary} model={meta} />
          </p>
          <span className="count">{text.length}</span>
        </div>

        <div className="controls">
          {busy ? (
            <button type="button" className="pill" onClick={stop}>
              Stop
            </button>
          ) : (
            <button type="button" className="pill" onClick={() => void speak()} disabled={!ready || chunks.length === 0}>
              Speak
            </button>
          )}
          <label className="speed">
            <span>speed</span>
            <input
              type="range"
              min={0.7}
              max={1.4}
              step={0.05}
              value={speed}
              onChange={(e) => setSpeed(Number(e.target.value))}
            />
            <output>{speed.toFixed(2)}x</output>
          </label>
          <div className="metrics" aria-label="measurements taken in this page">
            <Metric id="m-first" value={metrics.firstAudioMs} digits={0} unit="ms" caption="first audio" tip="time to first audio" />
            <Metric id="m-rtf" value={rtf} digits={2} unit="rtf" caption="real-time" tip="real-time factor: synthesis time over audio time, below 1 is faster than real time" />
            <Metric id="m-len" value={metrics.audioMs / 1000 || null} digits={1} unit="s" caption="audio" tip="audio length" />
          </div>
        </div>
      </section>

      <section className="sentences" aria-label="sentences">
        <h2>sentences</h2>
        {chunks.length === 0 ? (
          <p className="empty">nothing speakable yet</p>
        ) : (
          <ol>
            {chunks.map((chunk, i) => {
              const st = status(i);
              const can = runChunks[i] === chunk && audio[i] !== undefined;
              return (
                <li key={i} data-status={st}>
                  <button
                    type="button"
                    className="sentence"
                    disabled={!can}
                    aria-label={can ? `replay sentence ${i + 1}: ${chunk}` : undefined}
                    aria-current={st === "active" ? "true" : undefined}
                    onClick={() => void replay(i)}
                  >
                    <span className="bar" aria-hidden="true" />
                    <span className="body">
                      <span className="line">{chunk}</span>
                      {g2p && <span className="phones">{g2p.phonemize(chunk).join(" ").replaceAll("  ", " | ")}</span>}
                    </span>
                  </button>
                </li>
              );
            })}
          </ol>
        )}
        <Waveform chunks={audio} sampleRate={meta?.sample_rate ?? 22050} getHead={getHead} onSeek={(s) => void seek(s)} />
      </section>

      <footer>
        <p>runs in your browser · no server · 21 MB model · MIT</p>
        <p className="credits">
          pronunciations from the <a href="https://github.com/cmusphinx/cmudict">CMU Pronouncing Dictionary</a> (Carnegie Mellon
          University) · voice data: LJSpeech, public domain
        </p>
      </footer>
    </main>
  );
}

function Metric(props: { id: string; value: number | null; digits: number; unit: string; caption: string; tip: string }) {
  const shown = props.value === null ? "–" : props.value.toFixed(props.digits);
  return (
    <span className="metric" tabIndex={0} aria-describedby={props.id} aria-label={`${props.tip}: ${props.value === null ? "no run yet" : shown + " " + props.unit}`}>
      <span className="value" aria-hidden="true">
        {shown}
        <span className="unit"> {props.unit}</span>
      </span>
      <span className="cap" aria-hidden="true">
        {props.caption}
      </span>
      <span className="tip" role="tooltip" id={props.id}>
        {props.tip}
      </span>
    </span>
  );
}

function Message(props: { load: Load; issue: string | null; dictionary: Dictionary | null; model: Meta | null }) {
  if (props.issue) return <span className="bad">{props.issue}</span>;
  const { load } = props;
  if (load.kind === "unsupported") {
    return <span className="bad">This browser has no WebAssembly or Web Audio support, so the model cannot run here.</span>;
  }
  if (load.kind === "error") return <span className="bad">Could not start the model. {load.message}</span>;
  if (load.kind === "no-model") {
    return (
      <>
        {!props.model && (
          <>
            No trained model yet. Run <code>uv run banshee export --run runs/NAME --out web/public/model</code> and reload.
            The phonemes below still work.{" "}
          </>
        )}
        {!props.dictionary && (
          <>
            The pronunciation dictionary is missing: run <code>npm run fetch-dict</code> in <code>web/</code>.
          </>
        )}
      </>
    );
  }
  return null;
}
