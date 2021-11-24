"""二维正弦-余弦位置编码。

谱图块沿频率与时间两个方向排布，用可分解的 2D sincos 编码：一半通道编码频率位置，
另一半编码时间位置。相比可学习位置嵌入，正弦编码能天然外推到更长的时间维度。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def _sincos_1d(dim: int, positions: NDArray[np.float64]) -> NDArray[np.float64]:
    if dim % 2 != 0:
        raise ValueError("每个方向的编码维度必须为偶数")
    omega = np.arange(dim // 2, dtype=np.float64)
    omega = 1.0 / (10000 ** (omega / (dim / 2)))
    out = positions[:, None] * omega[None, :]
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def sincos_2d(embed_dim: int, n_freq: int, n_time: int) -> NDArray[np.float64]:
    """返回 ``(n_freq * n_time, embed_dim)`` 的位置编码矩阵。

    块按行优先（先频率后时间）展平，与 :mod:`resona.masking` 中的约定一致。
    """
    if embed_dim % 2 != 0:
        raise ValueError("embed_dim 必须为偶数")
    half = embed_dim // 2
    fpos = np.repeat(np.arange(n_freq, dtype=np.float64), n_time)
    tpos = np.tile(np.arange(n_time, dtype=np.float64), n_freq)
    emb_f = _sincos_1d(half, fpos)
    emb_t = _sincos_1d(half, tpos)
    return np.concatenate([emb_f, emb_t], axis=1)
