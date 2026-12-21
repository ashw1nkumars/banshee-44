import itertools

import numpy as np
import pytest
import torch

from banshee44.models.align import durations_to_path, maximum_path


def brute_force_best(logp: np.ndarray) -> float:
    """Best score over every monotonic path that visits all tokens, for one (N, T) matrix."""
    n, t = logp.shape
    best = -np.inf
    for moves in itertools.combinations(range(1, t), n - 1):
        token = 0
        score = logp[0, 0]
        for frame in range(1, t):
            if frame in moves:
                token += 1
            score += logp[token, frame]
        best = max(best, score)
    return best


@pytest.mark.parametrize("n,t", [(1, 4), (2, 2), (3, 6), (4, 7), (5, 5)])
def test_matches_brute_force(n, t):
    rng = np.random.default_rng(n * 10 + t)
    for _ in range(5):
        logp = rng.normal(size=(1, n, t))
        path = maximum_path(logp, np.array([n]), np.array([t]))[0]
        assert np.isclose((path * logp[0]).sum(), brute_force_best(logp[0]))


def test_path_is_valid_monotonic_alignment():
    rng = np.random.default_rng(0)
    logp = rng.normal(size=(1, 6, 20))
    path = maximum_path(logp, np.array([6]), np.array([20]))[0]
    assert (path.sum(axis=0) == 1).all()
    tokens = path.argmax(axis=0)
    assert tokens[0] == 0 and tokens[-1] == 5
    assert set(np.diff(tokens)) <= {0, 1}


def test_padded_batch_matches_individual_runs():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(3, 8))
    b = rng.normal(size=(5, 12))
    batch = np.zeros((2, 5, 12))
    batch[0, :3, :8] = a
    batch[1] = b
    paths = maximum_path(batch, np.array([3, 5]), np.array([8, 12]))
    assert np.array_equal(paths[0, :3, :8], maximum_path(a[None], np.array([3]), np.array([8]))[0])
    assert np.array_equal(paths[1], maximum_path(b[None], np.array([5]), np.array([12]))[0])
    assert paths[0, :, 8:].sum() == 0
    assert paths[0, 3:].sum() == 0


def test_more_tokens_than_frames_is_rejected():
    with pytest.raises(ValueError):
        maximum_path(np.zeros((1, 4, 3)), np.array([4]), np.array([3]))


def test_strongly_peaked_scores_recover_the_alignment():
    truth = np.repeat(np.arange(4), [3, 1, 4, 2])
    logp = np.full((1, 4, truth.size), -5.0)
    logp[0, truth, np.arange(truth.size)] = 5.0
    path = maximum_path(logp, np.array([4]), np.array([truth.size]))[0]
    assert np.array_equal(path.argmax(axis=0), truth)


def test_durations_to_path_roundtrip():
    durations = torch.tensor([[3, 1, 4, 2], [2, 2, 0, 0]])
    path = durations_to_path(durations, 10)
    assert torch.equal(path.sum(dim=2), durations.float())
    assert path[1, :, 4:].sum() == 0
