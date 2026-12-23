"""Plot training loss and validation lines from the two training logs.

Usage: uv run --with matplotlib python scripts/plot_training.py ACOUSTIC_LOG VOCODER_LOG OUT_PNG
Logs may be gzip-compressed.
"""

import gzip
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STEP = re.compile(r"step (\d+) elapsed \d+s .*?total=([\d.]+)")
VAL = re.compile(r"validation (.*)$")


def read(path: Path) -> tuple[list[tuple[int, float]], list[tuple[int, dict[str, float]]]]:
    opener = gzip.open if path.suffix == ".gz" else open
    train, val, step = [], [], 0
    with opener(path, "rt") as handle:
        for line in handle:
            if m := STEP.search(line):
                step = int(m.group(1))
                train.append((step, float(m.group(2))))
            elif (m := VAL.search(line)) and "final" not in line:
                pairs = (item.split("=") for item in m.group(1).split())
                val.append((step, {k: float(v) for k, v in pairs}))
    return train, val


def main() -> None:
    acoustic, vocoder, out = (Path(a) for a in sys.argv[1:4])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, path, title in ((axes[0], acoustic, "Acoustic model"), (axes[1], vocoder, "Vocoder")):
        train, val = read(path)
        ax.plot(*zip(*train, strict=True), color="#bbbbbb", lw=0.8, label="train total")
        keys = list(val[0][1])
        for key in keys:
            ax.plot(
                [s for s, _ in val], [v[key] for _, v in val], lw=1.4, label=key.replace("_", " ")
            )
        ax.set_yscale("log")
        ax.set_xlabel("step")
        ax.set_ylabel("loss (log scale)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=130)


if __name__ == "__main__":
    main()
