import numpy as np
import pytest
import soundfile as sf
import torch

from banshee44.audio import MelExtractor, load_wav, mel_filterbank
from banshee44.config import AUDIO


def sine(freq: float, seconds: float = 0.5) -> torch.Tensor:
    t = torch.arange(int(AUDIO.sample_rate * seconds)) / AUDIO.sample_rate
    return 0.5 * torch.sin(2 * torch.pi * freq * t)


def test_filterbank_shape_and_range():
    fb = mel_filterbank()
    assert fb.shape == (AUDIO.n_mels, AUDIO.n_fft // 2 + 1)
    assert (fb >= 0).all()
    assert (fb.sum(axis=1) > 0).all()
    assert fb[:, int(AUDIO.f_max / (AUDIO.sample_rate / 2) * (fb.shape[1] - 1)) + 2 :].sum() == 0


def test_filter_centers_increase():
    centers = mel_filterbank().argmax(axis=1)
    assert (np.diff(centers) >= 0).all()
    assert centers[0] < centers[-1]


def test_frame_count_follows_hop():
    wav = sine(440, 0.5)
    mel = MelExtractor()(wav)
    assert mel.shape == (AUDIO.n_mels, 1 + wav.numel() // AUDIO.hop_length)


def test_batch_dimension_is_preserved():
    wav = torch.stack([sine(300), sine(900)])
    assert MelExtractor()(wav).shape[0] == 2


def test_higher_pitch_peaks_in_higher_mel_bin():
    extract = MelExtractor()
    low = extract(sine(300)).mean(dim=1).argmax().item()
    high = extract(sine(3000)).mean(dim=1).argmax().item()
    assert high > low


def test_silence_hits_the_floor():
    mel = MelExtractor()(torch.zeros(AUDIO.sample_rate // 4))
    assert torch.allclose(mel, torch.full_like(mel, float(np.log(AUDIO.log_floor))))


def test_load_wav_roundtrip_and_rate_check(tmp_path):
    data = sine(440).numpy()
    good = tmp_path / "good.wav"
    sf.write(good, data, AUDIO.sample_rate, subtype="PCM_16")
    loaded = load_wav(good)
    assert loaded.dtype == np.float32
    assert loaded.shape == data.shape
    assert np.abs(loaded - data).max() < 1e-3

    bad = tmp_path / "bad.wav"
    sf.write(bad, data, 16000)
    with pytest.raises(ValueError, match="22050"):
        load_wav(bad)
