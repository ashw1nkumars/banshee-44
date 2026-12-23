"""Word error rate of synthesized speech, with the ground truth audio as the reference point."""

import re
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from banshee44.audio import load_wav
from banshee44.config import AUDIO
from banshee44.data.dataset import Features
from banshee44.synth import Synthesizer, write_wav
from banshee44.text import normalize

ASR_RATE = 16_000

Transcriber = Callable[[np.ndarray], str]  # mono float32 audio at 16 kHz -> text


def words(text: str) -> list[str]:
    """Lowercase words after the same normalisation the model frontend uses."""
    return re.findall(r"[a-z']+", normalize(text))


def edit_distance(a: Sequence[str], b: Sequence[str]) -> int:
    """Levenshtein distance with unit costs."""
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def word_error_rate(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    """Total word edits over total reference words, across all pairs."""
    if len(references) != len(hypotheses):
        raise ValueError("need one hypothesis per reference")
    edits = total = 0
    for ref, hyp in zip(references, hypotheses, strict=True):
        ref_words = words(ref)
        edits += edit_distance(ref_words, words(hyp))
        total += len(ref_words)
    if total == 0:
        raise ValueError("references contain no words")
    return edits / total


def resample(wav: np.ndarray, source: int, target: int) -> np.ndarray:
    """Band-limited resampling by trimming or padding the spectrum."""
    new_length = round(len(wav) * target / source)
    spectrum = np.fft.rfft(wav)
    resized = np.zeros(new_length // 2 + 1, dtype=spectrum.dtype)
    keep = min(len(resized), len(spectrum))
    resized[:keep] = spectrum[:keep]
    return (np.fft.irfft(resized, new_length) * (new_length / len(wav))).astype(np.float32)


def whisper_transcriber(model_name: str = "base.en") -> Transcriber:
    try:
        from faster_whisper import WhisperModel
    except ImportError as error:
        raise SystemExit("banshee eval needs the eval extra: uv sync --extra eval") from error
    model = WhisperModel(model_name, device="cpu", compute_type="int8")

    def transcribe(audio: np.ndarray) -> str:
        segments, _ = model.transcribe(audio, language="en", beam_size=1)
        return " ".join(segment.text.strip() for segment in segments)

    return transcribe


def evaluate(
    synth: Synthesizer,
    features: Features,
    transcribe: Transcriber,
    count: int = 20,
    samples_dir: Path | None = None,
) -> dict:
    """Synthesize held-out validation sentences and transcribe them and the real recordings."""
    records = features.split("val")[:count]
    if not records:
        raise ValueError("no validation utterances")
    corpus = Path(features.stats["corpus"])
    references, heard_real, heard_synth = [], [], []
    seconds = 0.0
    for record in records:
        real = load_wav(corpus / record["wav"])
        fake = synth.synthesize(record["text"])
        seconds += len(fake) / AUDIO.sample_rate
        references.append(record["text"])
        heard_real.append(transcribe(resample(real, AUDIO.sample_rate, ASR_RATE)))
        heard_synth.append(transcribe(resample(fake, AUDIO.sample_rate, ASR_RATE)))
        if samples_dir is not None:
            samples_dir.mkdir(parents=True, exist_ok=True)
            write_wav(samples_dir / f"{record['id']}.wav", fake)
    return {
        "utterances": len(records),
        "synthesized_audio_seconds": seconds,
        "wer_synthesized": word_error_rate(references, heard_synth),
        "wer_ground_truth": word_error_rate(references, heard_real),
    }
