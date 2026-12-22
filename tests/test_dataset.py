import numpy as np
import torch

from banshee44.config import AUDIO
from banshee44.data.dataset import (
    AcousticData,
    BucketSampler,
    Features,
    VocoderData,
    acoustic_collate,
)


def test_acoustic_batches_are_padded_and_normalised(features):
    data = AcousticData(Features(features), "train")
    assert len(data) == 10
    tokens, token_lens, mel, mel_lens = acoustic_collate([data[0], data[5]])
    assert tokens.shape[1] % 16 == 0 and tokens.shape[1] >= int(token_lens.max())
    assert mel.shape[1] % 64 == 0 and mel.shape[1] >= int(mel_lens.max())
    assert mel.shape[2] == AUDIO.n_mels
    assert (tokens[0, token_lens[0] :] == 0).all()
    assert (mel[0, mel_lens[0] :] == 0).all()
    pooled = torch.cat([m for _, m in data.items]).numpy()
    assert abs(pooled.mean()) < 0.05 and abs(pooled.std() - 1) < 0.05


def test_vocoder_segments_align_mel_and_waveform(features):
    data = VocoderData(Features(features), "train", segment_frames=16)
    mel, wav = data[0]
    assert mel.shape == (AUDIO.n_mels, 16)
    assert wav.shape == (15 * AUDIO.hop_length,)
    assert wav.abs().max() > 0


def test_bucket_sampler_covers_every_index_once_with_similar_lengths():
    lengths = list(np.random.default_rng(0).integers(10, 500, size=100))
    sampler = BucketSampler(lengths, batch_size=8)
    batches = list(sampler)
    assert sorted(i for b in batches for i in b) == list(range(100))
    assert len(batches) == len(sampler)
    spread = np.mean([max(lengths[i] for i in b) - min(lengths[i] for i in b) for b in batches])
    assert spread < np.ptp(lengths) / 3
