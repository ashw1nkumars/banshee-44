import argparse
import os
from collections.abc import Sequence
from pathlib import Path

from banshee44 import __version__

# Let PyTorch run operators MPS lacks on the CPU instead of failing.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def _prep(args: argparse.Namespace) -> None:
    from banshee44.data.prep import build_features, ensure_sources

    corpus, cmudict = ensure_sources(args.data_dir)
    out_dir = args.data_dir / "features" / args.name
    manifest = build_features(corpus, cmudict, out_dir, args.limit, args.val_count)
    print(f"wrote {manifest}")


def _train_config(args: argparse.Namespace):
    from banshee44.train.trainer import TrainConfig

    return TrainConfig(
        out_dir=args.out,
        budget_seconds=args.hours * 3600,
        max_steps=args.max_steps,
        device=args.device,
        lr=args.lr,
    )


def _train_acoustic(args: argparse.Namespace) -> None:
    from banshee44.train.acoustic import train_acoustic

    train_acoustic(args.features, _train_config(args), batch_size=args.batch_size)


def _train_vocoder(args: argparse.Namespace) -> None:
    from banshee44.train.vocoder import train_vocoder

    train_vocoder(args.features, _train_config(args), batch_size=args.batch_size)


def _add_training_args(parser: argparse.ArgumentParser, batch_size: int, lr: float) -> None:
    parser.add_argument("--features", type=Path, required=True, help="directory made by prep")
    parser.add_argument("--out", type=Path, required=True, help="run directory for checkpoints")
    parser.add_argument("--hours", type=float, default=1.0, help="wall-clock budget")
    parser.add_argument("--max-steps", type=int, help="stop after this many steps")
    parser.add_argument("--batch-size", type=int, default=batch_size)
    parser.add_argument("--lr", type=float, default=lr)
    parser.add_argument("--device", help="cpu or mps (default: mps when available)")


def _synthesizer(args: argparse.Namespace):
    from banshee44.synth import Synthesizer

    acoustic = args.acoustic or args.run / "acoustic" / "last.pt"
    vocoder = args.vocoder or args.run / "vocoder" / "last.pt"
    return Synthesizer.from_checkpoints(acoustic, vocoder, args.cmudict, args.device)


def _synth(args: argparse.Namespace) -> None:
    import time

    import numpy as np
    import soundfile as sf

    from banshee44.config import AUDIO
    from banshee44.synth import write_wav

    synth = _synthesizer(args)
    start = time.perf_counter()
    if not args.stream:
        audio = synth.synthesize(args.text, args.speed)
        write_wav(args.out, audio)
        print(f"wrote {args.out} ({len(audio) / AUDIO.sample_rate:.2f} s of audio)")
        return
    total = 0
    with sf.SoundFile(
        str(args.out), "w", samplerate=AUDIO.sample_rate, channels=1, subtype="PCM_16"
    ) as out:
        for index, chunk in enumerate(synth.stream(args.text, args.speed)):
            if index == 0:
                print(f"time to first audio: {time.perf_counter() - start:.3f} s")
            out.write(np.asarray(chunk))
            total += len(chunk)
    print(f"wrote {args.out} ({total / AUDIO.sample_rate:.2f} s of audio)")


def _bench(args: argparse.Namespace) -> None:
    import json

    from banshee44.bench import run_bench

    result = run_bench(_synthesizer(args), args.repeats)
    print(json.dumps(result, indent=2))
    if args.json:
        args.json.write_text(json.dumps(result, indent=2))


def _eval(args: argparse.Namespace) -> None:
    import json

    from banshee44.data.dataset import Features
    from banshee44.evaluate import evaluate, whisper_transcriber

    result = evaluate(
        _synthesizer(args),
        Features(args.features),
        whisper_transcriber(args.asr_model),
        args.count,
        args.run / "eval_samples",
    )
    result["asr_model"] = args.asr_model
    print(json.dumps(result, indent=2))
    (args.run / "eval.json").write_text(json.dumps(result, indent=2))


def _results(args: argparse.Namespace) -> None:
    from banshee44.results import write

    print(f"wrote {write(args.run)}")


def _export(args: argparse.Namespace) -> None:
    from banshee44.export import export_onnx
    from banshee44.synth import load_models

    acoustic, vocoder = load_models(
        args.acoustic or args.run / "acoustic" / "last.pt",
        args.vocoder or args.run / "vocoder" / "last.pt",
    )
    export_onnx(acoustic, vocoder, args.out)
    print(f"wrote ONNX models to {args.out}")


def _add_model_args(parser: argparse.ArgumentParser, device: str) -> None:
    parser.add_argument("--run", type=Path, default=Path("runs/default"), help="run directory")
    parser.add_argument("--acoustic", type=Path, help="acoustic checkpoint (default: RUN/acoustic)")
    parser.add_argument("--vocoder", type=Path, help="vocoder checkpoint (default: RUN/vocoder)")
    parser.add_argument("--cmudict", type=Path, default=Path("data/cmudict.dict"))
    parser.add_argument("--device", default=device)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="banshee", description="Small text-to-speech pipeline.")
    parser.add_argument("--version", action="version", version=f"banshee-44 {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    prep = sub.add_parser("prep", help="download LJSpeech and cache features")
    prep.add_argument("--data-dir", type=Path, default=Path("data"))
    prep.add_argument("--name", default="full", help="feature set name under data/features")
    prep.add_argument("--limit", type=int, help="only use the first N utterances")
    prep.add_argument(
        "--val-count", type=int, help="validation utterances (default 5 percent, max 100)"
    )
    prep.set_defaults(func=_prep)

    acoustic = sub.add_parser("train-acoustic", help="train the acoustic model")
    _add_training_args(acoustic, batch_size=32, lr=7e-4)
    acoustic.set_defaults(func=_train_acoustic)

    vocoder = sub.add_parser("train-vocoder", help="train the vocoder on ground-truth mels")
    _add_training_args(vocoder, batch_size=16, lr=5e-4)
    vocoder.set_defaults(func=_train_vocoder)

    synth = sub.add_parser("synth", help="turn text into a wav file")
    _add_model_args(synth, "cpu")
    synth.add_argument("--text", required=True)
    synth.add_argument("--out", type=Path, required=True)
    synth.add_argument("--stream", action="store_true", help="write sentence by sentence")
    synth.add_argument("--speed", type=float, default=1.0)
    synth.set_defaults(func=_synth)

    bench = sub.add_parser("bench", help="measure real-time factor and time to first audio")
    _add_model_args(bench, "cpu")
    bench.add_argument("--repeats", type=int, default=3)
    bench.add_argument("--json", type=Path, help="also write the result here")
    bench.set_defaults(func=_bench)

    evaluation = sub.add_parser("eval", help="word error rate on held-out sentences")
    _add_model_args(evaluation, "cpu")
    evaluation.add_argument("--features", type=Path, required=True)
    evaluation.add_argument("--count", type=int, default=20)
    evaluation.add_argument("--asr-model", default="base.en", help="faster-whisper model name")
    evaluation.set_defaults(func=_eval)

    export = sub.add_parser("export", help="export the models to ONNX for the browser demo")
    export.add_argument("--run", type=Path, default=Path("runs/default"))
    export.add_argument("--acoustic", type=Path)
    export.add_argument("--vocoder", type=Path)
    export.add_argument("--out", type=Path, default=Path("web/public/model"))
    export.set_defaults(func=_export)

    results = sub.add_parser("results", help="write RUN/results.json from a run's outputs")
    results.add_argument("--run", type=Path, required=True)
    results.set_defaults(func=_results)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    args.func(args)
    return 0
