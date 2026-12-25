import numpy as np
import pytest
import torch

from x_mas import maximum_alignment


def reference(q: np.ndarray, n_x: int, n_y: int) -> np.ndarray:
    """Glow-TTS monotonic_align/core.pyx on value [X, Y], as durations [Y]."""
    v = q[:n_x, :n_y].astype(np.float32).copy()
    neg = np.float32(-np.inf)
    for i in range(n_x):
        for j in range(max(0, n_y + i - n_x), min(n_y, i + 1)):
            stay = neg if j == i else v[i - 1, j]
            if j == 0:
                move = np.float32(0) if i == 0 else neg
            else:
                move = v[i - 1, j - 1]
            v[i, j] = np.float32(v[i, j] + max(move, stay))
    durations = np.zeros(q.shape[1], np.int64)
    j = n_y - 1
    for i in range(n_x - 1, -1, -1):
        durations[j] += 1
        if j != 0 and (j == i or v[i - 1, j] < v[i - 1, j - 1]):
            j -= 1
    return durations


SHAPES = [(3, 50, 20), (2, 300, 113), (2, 700, 260), (1, 1500, 1100), (1, 2100, 2049)]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("ties", [False, True])
def test_matches_reference(shape, dtype, ties):
    B, X, Y = shape
    g = torch.Generator().manual_seed(B * X + Y)
    if ties:
        value = torch.randint(-3, 1, shape, generator=g).float()
    else:
        value = torch.randn(shape, generator=g) * 3 - 5
    value = value.to(dtype)
    x_len = torch.randint(Y, X + 1, (B,), generator=g)
    y_len = torch.randint(max(1, Y // 3), Y + 1, (B,), generator=g)
    x_len[0], y_len[0] = X, Y
    mask = (torch.arange(X)[None, :, None] < x_len[:, None, None]) & (
        torch.arange(Y)[None, None, :] < y_len[:, None, None]
    )

    durations = maximum_alignment(value.cuda(), mask.cuda()).cpu()

    q = value.float().numpy()
    for b in range(B):
        expected = reference(q[b], int(x_len[b]), int(y_len[b]))
        assert np.array_equal(durations[b].numpy(), expected), b
