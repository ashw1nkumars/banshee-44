"""Waveform loading and log-mel extraction."""

from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from banshee44.config import AUDIO, AudioConfig

_F_SP = 200.0 / 3
_MIN_LOG_HZ = 1000.0
_MIN_LOG_MEL = _MIN_LOG_HZ / _F_SP
_LOG_STEP = np.log(6.4) / 27.0


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    hz = np.asarray(hz, dtype=np.float64)
    mel = hz / _F_SP
    log_part = hz >= _MIN_LOG_HZ
    mel[log_part] = _MIN_LOG_MEL + np.log(hz[log_part] / _MIN_LOG_HZ) / _LOG_STEP
    return mel


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    mel = np.asarray(mel, dtype=np.float64)
    hz = mel * _F_SP
    log_part = mel >= _MIN_LOG_MEL
    hz[log_part] = _MIN_LOG_HZ * np.exp(_LOG_STEP * (mel[log_part] - _MIN_LOG_MEL))
    return hz


def mel_filterbank(cfg: AudioConfig = AUDIO) -> np.ndarray:
    """Triangular Slaney-scale filters with area normalisation, shape (n_mels, n_fft // 2 + 1)."""
    freqs = np.linspace(0, cfg.sample_rate / 2, cfg.n_fft // 2 + 1)
    low, high = _hz_to_mel(np.array([cfg.f_min, cfg.f_max]))
    edges = _mel_to_hz(np.linspace(low, high, cfg.n_mels + 2))
    lower = (freqs[None, :] - edges[:-2, None]) / np.diff(edges)[:-1, None]
    upper = (edges[2:, None] - freqs[None, :]) / np.diff(edges)[1:, None]
    weights = np.maximum(0.0, np.minimum(lower, upper))
    weights *= (2.0 / (edges[2:] - edges[:-2]))[:, None]
    return weights.astype(np.float32)


def load_wav(path: str | Path, cfg: AudioConfig = AUDIO) -> np.ndarray:
    """Read a mono float32 waveform. The file must already be at the model sample rate."""
    wav, rate = sf.read(str(path), dtype="float32", always_2d=True)
    if rate != cfg.sample_rate:
        raise ValueError(f"{path}: expected {cfg.sample_rate} Hz, got {rate} Hz")
    return wav.mean(axis=1)


class MelExtractor:
    """Log-mel spectrogram with centered frames, so frame t is centered on sample t * hop."""

    def __init__(self, cfg: AudioConfig = AUDIO):
        self.cfg = cfg
        self.window = torch.hann_window(cfg.win_length)
        self.filters = torch.from_numpy(mel_filterbank(cfg))

    def __call__(self, wav: torch.Tensor) -> torch.Tensor:
        """(..., samples) -> (..., n_mels, 1 + samples // hop)."""
        cfg = self.cfg
        window = self.window.to(wav.device)
        spec = torch.stft(
            wav,
            cfg.n_fft,
            hop_length=cfg.hop_length,
            win_length=cfg.win_length,
            window=window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        mel = self.filters.to(wav.device) @ spec.abs()
        return torch.log(mel.clamp_min(cfg.log_floor))
