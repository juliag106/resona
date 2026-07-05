"""梅尔刻度与三角滤波器组。

采用 HTK 定义的梅尔刻度（``2595 * log10(1 + f / 700)``），实现只依赖 numpy，
方便在没有 torch 的环境里做单元测试与离线特征抽取。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def hz_to_mel(freq: NDArray[np.float64] | float) -> NDArray[np.float64]:
    """把频率（Hz）转换为 HTK 梅尔刻度。"""
    freq = np.asarray(freq, dtype=np.float64)
    return 2595.0 * np.log10(1.0 + freq / 700.0)


def mel_to_hz(mel: NDArray[np.float64] | float) -> NDArray[np.float64]:
    """把 HTK 梅尔刻度转换回频率（Hz）。"""
    mel = np.asarray(mel, dtype=np.float64)
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(
    *,
    n_mels: int,
    n_fft: int,
    sample_rate: int,
    f_min: float = 0.0,
    f_max: float | None = None,
) -> NDArray[np.float64]:
    """构造三角形梅尔滤波器组，形状为 ``(n_mels, n_fft // 2 + 1)``。

    使用 slaney 归一化（每个滤波器按其带宽做面积归一），这样不同带宽的滤波器
    对能量的贡献大致相当。
    """
    if f_max is None:
        f_max = sample_rate / 2.0
    if not 0.0 <= f_min < f_max <= sample_rate / 2.0:
        raise ValueError("需要满足 0 <= f_min < f_max <= sample_rate / 2")

    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs)

    # 在梅尔域等间隔取 n_mels + 2 个点，再映射回 Hz 作为三角形的边界。
    mel_pts = np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2)
    hz_pts = mel_to_hz(mel_pts)

    fb = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for m in range(1, n_mels + 1):
        left, center, right = hz_pts[m - 1], hz_pts[m], hz_pts[m + 1]
        left_slope = (fft_freqs - left) / max(center - left, 1e-8)
        right_slope = (right - fft_freqs) / max(right - center, 1e-8)
        fb[m - 1] = np.maximum(0.0, np.minimum(left_slope, right_slope))
        # slaney 归一化
        enorm = 2.0 / max(right - left, 1e-8)
        fb[m - 1] *= enorm
    return fb
