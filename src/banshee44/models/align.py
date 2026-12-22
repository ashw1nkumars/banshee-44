"""Monotonic alignment search between phonemes and mel frames."""

import numpy as np
import torch

_NEG = -1e9


def maximum_path(logp: np.ndarray, token_lens: np.ndarray, frame_lens: np.ndarray) -> np.ndarray:
    """Best monotonic alignment by dynamic programming, vectorized over batch and tokens.

    logp: (B, N, T) log-likelihood of frame t under token i. Every token gets at least one
    frame and the path steps from token i to i or i + 1 at each frame. Returns a 0/1 array
    of the same shape with exactly one token per valid frame.
    """
    batch, n_tokens, padded_frames = logp.shape
    n_frames = int(frame_lens.max())  # padding beyond the longest utterance is never visited
    if (token_lens > frame_lens).any():
        raise ValueError("every utterance needs at least as many frames as tokens")
    score = np.full((batch, n_tokens, n_frames), _NEG, dtype=np.float64)
    score[:, 0, 0] = logp[:, 0, 0]
    for t in range(1, n_frames):
        stay = score[:, :, t - 1]
        move = np.full_like(stay, _NEG)
        move[:, 1:] = stay[:, :-1]
        score[:, :, t] = np.maximum(stay, move) + logp[:, :, t]

    path = np.zeros((batch, n_tokens, padded_frames), dtype=np.float32)
    rows = np.arange(batch)
    index = token_lens - 1
    for t in range(n_frames - 1, -1, -1):
        active = t < frame_lens
        path[rows[active], index[active], t] = 1.0
        if t == 0:
            break
        prev = np.maximum(index - 1, 0)
        came_from_previous = (index > 0) & (score[rows, prev, t - 1] > score[rows, index, t - 1])
        index = np.where(active & came_from_previous, index - 1, index)
    return path


def durations_to_path(durations: torch.Tensor, n_frames: int) -> torch.Tensor:
    """(B, N) integer durations -> (B, N, T) 0/1 alignment, T = n_frames."""
    ends = durations.cumsum(dim=1)
    starts = ends - durations
    frames = torch.arange(n_frames, device=durations.device)[None, None, :]
    return ((frames >= starts[:, :, None]) & (frames < ends[:, :, None])).float()
