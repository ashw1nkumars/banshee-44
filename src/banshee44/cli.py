import argparse
from collections.abc import Sequence
from pathlib import Path

from banshee44 import __version__


def _prep(args: argparse.Namespace) -> None:
    from banshee44.data.prep import build_features, ensure_sources

    corpus, cmudict = ensure_sources(args.data_dir)
    out_dir = args.data_dir / "features" / args.name
    manifest = build_features(corpus, cmudict, out_dir, args.limit, args.val_count)
    print(f"wrote {manifest}")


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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    args.func(args)
    return 0
