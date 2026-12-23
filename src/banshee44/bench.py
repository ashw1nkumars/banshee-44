"""Speed benchmark: real-time factor and time to first audio."""

import time

import numpy as np

from banshee44.config import AUDIO
from banshee44.synth import Synthesizer

SENTENCES = (
    "The quick brown fox jumps over the lazy dog.",
    "Printing, in the only sense with which we are at present concerned, differs from most "
    "if not from all the arts and crafts represented in the exhibition.",
    "Why does it take so long? Nobody knows for sure.",
)


def run_bench(synth: Synthesizer, repeats: int = 3) -> dict[str, float]:
    """Synthesize a fixed text set. Real-time factor is compute seconds per audio second."""
    text = " ".join(SENTENCES)
    synth.synthesize(text)  # warm-up, so lazy initialisation is not measured
    compute, audio_seconds, first = [], [], []
    for _ in range(repeats):
        start = time.perf_counter()
        samples = 0
        first_audio = None
        for chunk in synth.stream(text):
            if first_audio is None:
                first_audio = time.perf_counter() - start
            samples += len(chunk)
        compute.append(time.perf_counter() - start)
        audio_seconds.append(samples / AUDIO.sample_rate)
        first.append(first_audio)
    return {
        "device": str(synth.device),
        "audio_seconds": float(np.mean(audio_seconds)),
        "real_time_factor": float(np.sum(compute) / np.sum(audio_seconds)),
        "time_to_first_audio_seconds": float(np.mean(first)),
    }
