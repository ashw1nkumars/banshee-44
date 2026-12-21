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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    args.func(args)
    return 0
