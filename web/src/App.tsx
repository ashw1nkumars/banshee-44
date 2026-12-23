import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { Engine, Meta } from "./engine";
import { splitChunks } from "./frontend/chunks";
import { G2P, type Dictionary } from "./frontend/g2p";
import { loadDictionary, loadEngine, loadMeta } from "./load";
import { Player } from "./player";
import { Waveform } from "./Waveform";

const SAMPLE =
  "Hello, I am banshee forty four, a small voice that runs entirely in your browser. " +
  "Nothing you type here leaves this page.";

type Load =
  | { kind: "loading" }
  | { kind: "ready"; engine: Engine }
  | { kind: "no-model"; dictionary: Dictionary | null }
  | { kind: "error"; message: string };

type Step = "queued" | "working" | "done";

interface Metrics {
  firstAudioMs: number | null;
  synthMs: number;
  audioMs: number;
}

const EMPTY: Metrics = { firstAudioMs: null, synthMs: 0, audioMs: 0 };

export function App() {
  const [load, setLoad] = useState<Load>({ kind: "loading" });
  const [dictionary, setDictionary] = useState<Dictionary | null>(null);
  const [meta, setMeta] = useState<Meta | null>(null);
  const [text, setText] = useState(SAMPLE);
  const [speed, setSpeed] = useState(1);
  const [steps, setSteps] = useState<Step[]>([]);
  const [audio, setAudio] = useState<Float32Array[]>([]);
  const [metrics, setMetrics] = useState<Metrics>(EMPTY);
  const [running, setRunning] = useState(false);
  const run = useRef(0);
  const player = useRef<Player | null>(null);

  useEffect(() => {
    (async () => {
      const [dict, m] = await Promise.all([loadDictionary(), loadMeta()]);
      setDictionary(dict);
      setMeta(m);
      if (!dict || !m) return setLoad({ kind: "no-model", dictionary: dict });
      try {
        setLoad({ kind: "ready", engine: await loadEngine(dict, m) });
      } catch (error) {
        setLoad({ kind: "error", message: String(error) });
      }
    })();
  }, []);

  const chunks = useMemo(() => splitChunks(text), [text]);
  const g2p = useMemo(() => (dictionary ? new G2P(dictionary) : null), [dictionary]);

  const stop = useCallback(() => {
    run.current += 1;
    player.current?.stop();
    setRunning(false);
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
    setAudio([]);
    setMetrics(EMPTY);
    setSteps(list.map(() => "queued"));

    let synthMs = 0;
    let audioMs = 0;
    let firstAudioMs: number | null = null;
    const played: Float32Array[] = [];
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
      await player.current.enqueue(samples);
      firstAudioMs ??= performance.now() - started;
      audioMs += (samples.length / engine.meta.sample_rate) * 1000;
      played.push(samples);
      setAudio([...played]);
      setMetrics({ firstAudioMs, synthMs, audioMs });
      setSteps((s) => s.map((v, k) => (k === i ? "done" : v)));
    }
    setRunning(false);
  }, [load, text, speed]);

  useEffect(() => () => player.current?.stop(), []);

  const rtf = metrics.audioMs > 0 ? metrics.synthMs / metrics.audioMs : null;
  const ready = load.kind === "ready";

  return (
    <main>
      <header>
        <h1>banshee-44</h1>
        <p>A small text-to-speech model trained from scratch. Runs here, in your browser, with no server.</p>
      </header>

      {load.kind === "loading" && <p className="note">Loading model and dictionary...</p>}
      {load.kind === "no-model" && <MissingAssets dictionary={load.dictionary} model={meta} />}
      {load.kind === "error" && (
        <div className="note warn" role="alert">
          <strong>Could not start the model.</strong> <code>{load.message}</code>
        </div>
      )}

      <section className="panel">
        <label htmlFor="text">Text</label>
        <textarea
          id="text"
          value={text}
          rows={5}
          spellCheck={false}
          onChange={(e) => setText(e.target.value)}
        />
        <div className="controls">
          {running ? (
            <button className="primary" onClick={stop}>
              Stop
            </button>
          ) : (
            <button className="primary" onClick={speak} disabled={!ready || chunks.length === 0}>
              Speak
            </button>
          )}
          <label className="speed">
            Speed
            <input
              type="range"
              min={0.7}
              max={1.4}
              step={0.05}
              value={speed}
              onChange={(e) => setSpeed(Number(e.target.value))}
            />
            <span className="mono">{speed.toFixed(2)}x</span>
          </label>
        </div>
      </section>

      <section className="stats" aria-label="measurements taken in this page">
        <Stat label="Time to first audio" value={metrics.firstAudioMs} unit="ms" digits={0} />
        <Stat label="Real-time factor" value={rtf} unit="" digits={3} />
        <Stat label="Audio" value={metrics.audioMs / 1000 || null} unit="s" digits={2} />
      </section>

      <section className="panel">
        <label>Waveform</label>
        <Waveform chunks={audio} sampleRate={meta?.sample_rate ?? 22050} />
      </section>

      <section className="panel">
        <label>Sentences</label>
        {chunks.length === 0 ? (
          <p className="muted">Nothing speakable yet.</p>
        ) : (
          <ol className="chunks">
            {chunks.map((chunk, i) => (
              <li key={i} data-step={steps[i] ?? "idle"}>
                <span className="dot" />
                <div>
                  <div>{chunk}</div>
                  {g2p && <div className="phones mono">{g2p.phonemize(chunk).join(" ").replaceAll("  ", " | ")}</div>}
                </div>
              </li>
            ))}
          </ol>
        )}
      </section>

      <footer>
        <p>
          Real-time factor is synthesis time divided by audio time, so below 1 is faster than real
          time. Both numbers are measured by this page on your device.
        </p>
        <p>
          Pronunciations from the{" "}
          <a href="https://github.com/cmusphinx/cmudict">CMU Pronouncing Dictionary</a> (Carnegie
          Mellon University). Voice data: LJSpeech, public domain.
        </p>
      </footer>
    </main>
  );
}

function Stat(props: { label: string; value: number | null; unit: string; digits: number }) {
  const shown = props.value === null ? "-" : props.value.toFixed(props.digits);
  return (
    <div className="stat">
      <div className="stat-label">{props.label}</div>
      <div className="stat-value mono">
        {shown}
        {props.value !== null && props.unit && <span className="unit"> {props.unit}</span>}
      </div>
    </div>
  );
}

function MissingAssets(props: { dictionary: Dictionary | null; model: Meta | null }) {
  return (
    <div className="note" role="status">
      {!props.model && (
        <>
          <strong>No trained model yet.</strong>
          <p>
            The page needs the exported ONNX files. After training, run{" "}
            <code>uv run banshee export --run runs/NAME --out web/public/model</code> and reload.
            Until then the text frontend below still works.
          </p>
        </>
      )}
      {!props.dictionary && (
        <p>
          The pronunciation dictionary is missing. Run <code>npm run fetch-dict</code> in{" "}
          <code>web/</code>.
        </p>
      )}
    </div>
  );
}
