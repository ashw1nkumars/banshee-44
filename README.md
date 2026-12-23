# banshee-44

A small English text-to-speech model trained from scratch on one laptop. The whole pipeline
lives in this repo: text frontend, alignment, acoustic model, vocoder, streaming synthesis and
evaluation. It is a single-voice model trained on LJSpeech and it will sound rough; the point is
a pipeline you can read end to end and reproduce on one Mac.

## Design

```
text -> normalize -> phonemes -> acoustic model -> mel -> vocoder -> waveform
```

- **Text frontend** (`banshee44.text`). A normalizer spells out numbers, ordinals, years, currency,
  percents and common abbreviations and reduces punctuation to `, . ? !`. Grapheme to phoneme
  uses the CMU Pronouncing Dictionary (ARPAbet with stress), reuses the stem for plurals and
  possessives, and falls back to a small rule set for unknown words. Symbols are phonemes,
  the four punctuation marks and a word boundary.
- **Features** (`banshee44.audio`, `banshee44.data`). 22.05 kHz audio, 80 mel bins, hop 256, window
  1024, log-mel with centered frames. `banshee prep` downloads the data, writes a manifest with a
  fixed validation split and caches mels as float16.
- **Acoustic model** (`banshee44.models.acoustic`, about 3.0M parameters). A text encoder (conv
  blocks plus two transformer layers) predicts one mean mel vector per phoneme. Monotonic
  alignment search (`banshee44.models.align`, vectorized NumPy dynamic programming) aligns frames to
  phonemes by Gaussian likelihood. A duration predictor learns the aligned durations in the log
  domain, with no gradient into the encoder. A dilated conv decoder refines the upsampled means,
  trained with L1.
- **Vocoder** (`banshee44.models.vocoder`, about 2.5M parameters). ConvNeXt blocks over the mel
  predict STFT magnitude and phase, then an inverse STFT makes the waveform. Trained on
  ground-truth mels with a multi-resolution STFT loss plus mel L1. There is no discriminator.
- **Streaming** (`banshee44.synth`). Text is split into sentences and each one is synthesized and
  yielded as soon as it is ready, so time to first audio depends on the first sentence only.

## Browser demo

`web/` is a React and TypeScript page that runs the whole model in the browser with
onnxruntime-web: no server, nothing you type leaves the page. The text frontend is ported to
TypeScript and tested against the Python one on a shared fixture list, so both produce the same
phonemes. It plays sentence by sentence and shows time to first audio and real-time factor, both
measured by the page on your device. Without model files it shows a "no trained model yet" state
and still previews the phonemes.

```
uv run banshee export --run runs/NAME --out web/public/model   # ONNX files from a trained run
cd web
npm ci
npm run fetch-dict      # downloads the CMU dictionary into web/public, not committed
npm run dev
```

Synthesis is three ONNX graphs (encoder, decoder, vocoder) with the upsampling by duration done
in TypeScript. The vocoder graph writes the inverse STFT as plain matrix operations because ONNX
has no such operator. Tests run every graph in onnxruntime and compare it with PyTorch.

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```
uv sync
```

The reference machine is an Apple M4 with 24 GB of memory and about 40 GB of free disk. Training
uses PyTorch on MPS, and `PYTORCH_ENABLE_MPS_FALLBACK=1` is set so any operator MPS lacks runs on
the CPU. Peak memory stays well under 10 GB. On Linux, torch resolves to the CPU wheels.

## Reproduce

One command runs everything. The default budgets add up to 10 hours of training, plus prep and evaluation:

```
scripts/run_full.sh
```

It downloads LJSpeech (2.6 GB) and CMUdict into `data/`, then runs prep, both trainings, sample
synthesis, the benchmark and the evaluation, and writes `runs/<name>/results.json` with logs in
`runs/<name>/`. Settings come from environment variables:

| Variable         | Default   | Meaning                                         |
| ---------------- | --------- | ----------------------------------------------- |
| `NAME`           | `default` | run name, output in `runs/NAME`                 |
| `ACOUSTIC_HOURS` | `6`       | wall-clock budget for the acoustic model        |
| `VOCODER_HOURS`  | `4`       | wall-clock budget for the vocoder               |
| `LIMIT`          | all       | use only the first N utterances                 |
| `DEVICE`         | auto      | `mps` or `cpu`                                  |
| `SKIP_EVAL`      | `0`       | set to `1` to skip speech recognition           |

Interrupted runs resume where they stopped: rerun the same command. Both trainers stop on their
wall-clock budget, checkpoint every five minutes and cosine-decay the learning rate over the
budget.

Each step is also a command:

```
uv run banshee prep --limit 200 --name mini
uv run banshee train-acoustic --features data/features/mini --out runs/mini/acoustic --hours 0.1
uv run banshee train-vocoder  --features data/features/mini --out runs/mini/vocoder  --hours 0.1
uv run banshee synth --run runs/mini --text "Hello world." --out hello.wav --stream
uv run banshee bench --run runs/mini
uv run --extra eval banshee eval --run runs/mini --features data/features/mini
```

`banshee eval` synthesizes held-out validation sentences, transcribes them and the real recordings
with faster-whisper (an optional extra that CI never installs), and reports word error rate for
both. The real recordings give the floor the recogniser itself sets.

## Development

```
uv run ruff check
uv run ruff format --check
uv run pytest
cd web && npm run typecheck && npm run lint && npm test && npm run build
```

If you change the Python text frontend, regenerate the shared fixtures with
`uv run python -m tests.web_fixtures`; a test fails when the committed file is stale.

The tests use synthetic tones and randomly initialized tiny models, so they check behaviour
(shapes, alignment against brute force, resume, no clipping), not audio quality.

## Results

Pending. No full training run has been recorded for this repository yet, so there are no
benchmark or word error rate numbers here and no claims about how the audio sounds. They will be
added from `runs/<name>/results.json` after a full run. The demo page reports its own timing
live, so there is nothing to quote for it either.

## Limits

- One English voice, LJSpeech (read audiobook speech). No other voices, languages or styles.
- Unknown words use crude spelling rules, so rare names and loanwords will be mispronounced.
- Prosody comes only from text and punctuation; there is no pitch or energy control.
- The vocoder has no adversarial loss, so expect more buzz and smearing than a GAN vocoder.
- Streaming works per sentence. A long single sentence is only split at commas.
- The demo synthesizes on the main thread with a single WebAssembly thread, so the page can be
  unresponsive for a moment while a sentence is computed.
- Training budgets are wall-clock based, so results depend on the machine.

## Data and attribution

- [LJSpeech 1.1](https://keithito.com/LJ-Speech-Dataset/), public domain.
- [CMU Pronouncing Dictionary](https://github.com/cmusphinx/cmudict), Carnegie Mellon
  University, downloaded at prep time and by `npm run fetch-dict`, not redistributed here.

## License

MIT, see `LICENSE`.
