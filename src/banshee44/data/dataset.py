"""Datasets and batching over the cached features written by `banshee prep`."""

import json
import random
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset, Sampler

from banshee44.config import AUDIO
from banshee44.data.prep import MANIFEST, STATS, read_manifest


class Features:
    """A prepared feature directory: manifest records, normalisation stats and cached mels."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.stats = json.loads((self.root / STATS).read_text())
        self.records = read_manifest(self.root / MANIFEST)

    def split(self, name: str) -> list[dict]:
        return [r for r in self.records if r["split"] == name]

    def mel(self, record: dict) -> np.ndarray:
        """Normalised mel of shape (n_mels, frames), float32."""
        mel = np.load(self.root / "mels" / f"{record['id']}.npy").astype(np.float32)
        return (mel - self.stats["mel_mean"]) / self.stats["mel_std"]


class AcousticData(Dataset):
    def __init__(self, features: Features, split: str):
        self.items = [
            (torch.tensor(r["phonemes"]), torch.from_numpy(features.mel(r).T.copy()))
            for r in features.split(split)
        ]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.items[index]

    def lengths(self) -> list[int]:
        return [mel.shape[0] for _, mel in self.items]


def acoustic_collate(items):
    """Pad to (tokens, token_lens, mel, mel_lens) with mel as (B, T, n_mels)."""
    tokens, mels = zip(*items, strict=True)
    token_lens = torch.tensor([len(t) for t in tokens])
    mel_lens = torch.tensor([m.shape[0] for m in mels])
    return (
        torch.nn.utils.rnn.pad_sequence(tokens, batch_first=True),
        token_lens,
        torch.nn.utils.rnn.pad_sequence(mels, batch_first=True),
        mel_lens,
    )


class VocoderData(Dataset):
    """Random aligned (mel, waveform) segments. Mel frame t is centered on sample t * hop."""

    def __init__(self, features: Features, split: str, segment_frames: int = 48):
        corpus = Path(features.stats["corpus"])
        self.segment = segment_frames
        self.items = [
            (features.mel(r), corpus / r["wav"])
            for r in features.split(split)
            if r["n_frames"] > segment_frames
        ]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        mel, wav_path = self.items[index]
        start = random.randint(0, mel.shape[1] - self.segment)
        hop = AUDIO.hop_length
        wav, _ = sf.read(
            str(wav_path), start=start * hop, frames=(self.segment - 1) * hop, dtype="float32"
        )
        wav = np.pad(wav, (0, (self.segment - 1) * hop - len(wav)))
        return torch.from_numpy(mel[:, start : start + self.segment].copy()), torch.from_numpy(wav)


class BucketSampler(Sampler):
    """Batches of similar length: shuffle, sort inside chunks of 20 batches, shuffle batches."""

    def __init__(self, lengths: list[int], batch_size: int, seed: int = 0):
        self.lengths = lengths
        self.batch_size = batch_size
        self.rng = random.Random(seed)

    def __iter__(self) -> Iterator[list[int]]:
        order = list(range(len(self.lengths)))
        self.rng.shuffle(order)
        chunk = self.batch_size * 20
        batches = []
        for i in range(0, len(order), chunk):
            part = sorted(order[i : i + chunk], key=lambda j: self.lengths[j])
            batches += [part[k : k + self.batch_size] for k in range(0, len(part), self.batch_size)]
        self.rng.shuffle(batches)
        return iter(batches)

    def __len__(self) -> int:
        return -(-len(self.lengths) // self.batch_size)
