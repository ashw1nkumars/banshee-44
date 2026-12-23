import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from banshee44.config import AUDIO
from banshee44.data.prep import build_features

CMUDICT = Path(__file__).parent / "fixtures" / "cmudict_excerpt.dict"


def write_corpus(root: Path, count: int) -> Path:
    """A tiny LJSpeech-shaped corpus of synthetic tones, so no real data is needed."""
    (root / "wavs").mkdir(parents=True)
    lines = []
    for i in range(count):
        utt = f"LJ001-{i:04d}"
        seconds = 0.5 + 0.05 * i
        t = np.arange(int(AUDIO.sample_rate * seconds)) / AUDIO.sample_rate
        tone = 0.3 * np.sin(2 * math.pi * (200 + 40 * i) * t)
        sf.write(root / "wavs" / f"{utt}.wav", tone, AUDIO.sample_rate, subtype="PCM_16")
        lines.append(f"{utt}|Hello world {i % 3}.|Hello world {i % 3}.")
    (root / "metadata.csv").write_text("\n".join(lines) + "\n")
    return root


@pytest.fixture
def corpus(tmp_path):
    return write_corpus(tmp_path / "LJSpeech-1.1", 6)


@pytest.fixture
def features(tmp_path):
    root = write_corpus(tmp_path / "corpus" / "LJSpeech-1.1", 12)
    out = tmp_path / "features"
    build_features(root, CMUDICT, out, val_count=2)
    return out
