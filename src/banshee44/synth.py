"""Text to speech inference, sentence by sentence so the first audio arrives early."""

import re
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from banshee44.config import AUDIO
from banshee44.models.acoustic import AcousticConfig, AcousticModel
from banshee44.models.vocoder import Vocoder, VocoderConfig
from banshee44.text import G2P, encode, load_cmudict, normalize

SENTENCE_PAUSE = 0.18  # seconds of silence after a sentence
COMMA_PAUSE = 0.08  # seconds after a chunk that ended at a comma
MAX_CHUNK_CHARS = 220
PEAK_LIMIT = 0.98


def split_chunks(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Normalise text and split it into sentences, breaking long ones at commas."""
    clean = normalize(text)
    chunks: list[str] = []
    for sentence in re.split(r"(?<=[.?!])\s+", clean):
        sentence = sentence.strip()
        if not sentence:
            continue
        current = ""
        for piece in re.split(r"(?<=,)\s+", sentence):
            if current and len(current) + len(piece) + 1 > max_chars:
                chunks.append(current)
                current = piece
            else:
                current = f"{current} {piece}".strip()
        chunks.append(current)
    return [c for c in chunks if re.search(r"[a-z]", c)]


def _load_state(path: Path, kind: str) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["extra"].get("kind") != kind:
        raise ValueError(f"{path} is not a {kind} checkpoint")
    return state


def load_models(acoustic: Path, vocoder: Path) -> tuple[AcousticModel, Vocoder]:
    """Load a trained acoustic model and vocoder, checking they share mel statistics."""
    a_state = _load_state(acoustic, "acoustic")
    v_state = _load_state(vocoder, "vocoder")
    a_stats, v_stats = a_state["extra"]["mel_stats"], v_state["extra"]["mel_stats"]
    # Both models work on normalised mels, so they must share the same statistics.
    for key in ("mel_mean", "mel_std"):
        if abs(a_stats[key] - v_stats[key]) > 1e-6:
            raise ValueError("acoustic and vocoder were trained with different mel statistics")
    a_model = AcousticModel(AcousticConfig(**a_state["extra"]["config"]))
    a_model.load_state_dict(a_state["model"])
    v_model = Vocoder(VocoderConfig(**v_state["extra"]["config"]))
    v_model.load_state_dict(v_state["model"])
    return a_model, v_model


class Synthesizer:
    def __init__(
        self,
        acoustic: AcousticModel,
        vocoder: Vocoder,
        g2p: G2P,
        device: str | torch.device = "cpu",
    ):
        self.device = torch.device(device)
        self.acoustic = acoustic.to(self.device).eval()
        self.vocoder = vocoder.to(self.device).eval()
        self.g2p = g2p

    @classmethod
    def from_checkpoints(
        cls, acoustic: Path, vocoder: Path, cmudict: Path, device: str = "cpu"
    ) -> "Synthesizer":
        a_model, v_model = load_models(acoustic, vocoder)
        return cls(a_model, v_model, G2P(load_cmudict(cmudict)), device)

    @torch.no_grad()
    def chunk_audio(self, chunk: str, speed: float = 1.0) -> np.ndarray:
        ids = torch.tensor([encode(self.g2p(chunk))], device=self.device)
        mel = self.acoustic.infer(ids, torch.tensor([ids.shape[1]], device=self.device), speed).mel
        mel = mel.transpose(1, 2)
        if mel.shape[-1] < 2:  # the inverse STFT needs at least two frames
            mel = mel.repeat(1, 1, 2)
        wav = self.vocoder(mel)[0].float().cpu().numpy()
        peak = float(np.abs(wav).max()) if wav.size else 0.0
        return wav * (PEAK_LIMIT / peak) if peak > PEAK_LIMIT else wav

    def stream(self, text: str, speed: float = 1.0) -> Iterator[np.ndarray]:
        """Yield audio chunk by chunk, each followed by a short pause."""
        chunks = split_chunks(text)
        if not chunks:
            raise ValueError("no speakable text")
        for chunk in chunks:
            pause = COMMA_PAUSE if chunk.endswith(",") else SENTENCE_PAUSE
            silence = np.zeros(int(pause * AUDIO.sample_rate), dtype=np.float32)
            yield np.concatenate([self.chunk_audio(chunk, speed), silence])

    def synthesize(self, text: str, speed: float = 1.0) -> np.ndarray:
        return np.concatenate(list(self.stream(text, speed)))


def write_wav(path: Path, audio: np.ndarray) -> None:
    sf.write(str(path), audio, AUDIO.sample_rate, subtype="PCM_16")
