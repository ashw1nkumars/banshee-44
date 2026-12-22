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


TOKEN_MULTIPLE = 16
MEL_MULTIPLE = 64


def _round_up(n: int, multiple: int) -> int:
    return -(-n // multiple) * multiple


def _pad_to(seqs, length: int) -> torch.Tensor:
    out = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True)
    if out.shape[1] < length:
        out = torch.nn.functional.pad(out, (0, 0) * (out.dim() - 2) + (0, length - out.shape[1]))
    return out


def acoustic_collate(items, token_multiple: int = TOKEN_MULTIPLE, mel_multiple: int = MEL_MULTIPLE):
    """Pad to (tokens, token_lens, mel, mel_lens) with mel as (B, T, n_mels).

    Lengths are rounded up to a multiple so batches share a few padded shapes: the MPS
    backend builds a new graph for every new shape, which dominates step time otherwise.
    The model masks padded positions, so the extra padding does not change any loss.
    """
    tokens, mels = zip(*items, strict=True)
    token_lens = torch.tensor([len(t) for t in tokens])
    mel_lens = torch.tensor([m.shape[0] for m in mels])
    return (
        _pad_to(tokens, _round_up(int(token_lens.max()), token_multiple)),
        token_lens,
        _pad_to(mels, _round_up(int(mel_lens.max()), mel_multiple)),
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
