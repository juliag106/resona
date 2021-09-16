"""谱图数据增强（numpy）。

主要服务于对比预训练：对同一段谱图施加两次随机增强得到两个视图。所有函数都作用在
``(n_mels, n_frames)`` 或带通道维的谱图上，不改变形状。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def spec_augment(
    spec: NDArray[np.float64],
    *,
    n_freq_masks: int = 1,
    n_time_masks: int = 1,
    freq_width: int = 8,
    time_width: int = 16,
    fill: float | None = None,
    rng: np.random.Generator | None = None,
) -> NDArray[np.float64]:
    """SpecAugment：随机遮挡若干频带与时间段。

    ``fill=None`` 时用谱图均值填充，避免引入与对数刻度不符的 0 值。
    """
    rng = rng or np.random.default_rng()
    out = np.array(spec, dtype=np.float64, copy=True)
    n_mels, n_frames = out.shape[-2], out.shape[-1]
    value = out.mean() if fill is None else fill

    for _ in range(n_freq_masks):
        w = int(rng.integers(0, freq_width + 1))
        if w > 0 and w < n_mels:
            f0 = int(rng.integers(0, n_mels - w))
            out[..., f0 : f0 + w, :] = value
    for _ in range(n_time_masks):
        w = int(rng.integers(0, time_width + 1))
        if w > 0 and w < n_frames:
            t0 = int(rng.integers(0, n_frames - w))
            out[..., :, t0 : t0 + w] = value
    return out


def random_gain(
    spec: NDArray[np.float64],
    *,
    max_db: float = 6.0,
    rng: np.random.Generator | None = None,
) -> NDArray[np.float64]:
    """在对数域加一个随机偏置，等价于线性域的随机增益。"""
    rng = rng or np.random.default_rng()
    gain_db = rng.uniform(-max_db, max_db)
    return spec + gain_db * np.log(10.0) / 20.0


def add_noise(
    spec: NDArray[np.float64],
    *,
    std: float = 0.1,
    rng: np.random.Generator | None = None,
) -> NDArray[np.float64]:
    """加性高斯噪声，模拟采集噪声，强度由 ``std`` 控制。"""
    rng = rng or np.random.default_rng()
    return spec + rng.normal(0.0, std, size=spec.shape)


def time_shift(
    spec: NDArray[np.float64],
    *,
    max_shift: int = 8,
    rng: np.random.Generator | None = None,
) -> NDArray[np.float64]:
    """沿时间轴循环平移，保持时长不变。"""
    rng = rng or np.random.default_rng()
    if max_shift <= 0:
        return np.array(spec, copy=True)
    shift = int(rng.integers(-max_shift, max_shift + 1))
    return np.roll(spec, shift, axis=-1)


def log_mixup(
    spec_a: NDArray[np.float64],
    spec_b: NDArray[np.float64],
    *,
    alpha: float = 0.3,
    rng: np.random.Generator | None = None,
) -> NDArray[np.float64]:
    """对数域 mixup。

    在对数谱上直接线性插值相当于线性域的几何平均，虽非严格能量相加，但实现简单、
    数值稳定，对表示学习足够用。混合系数从 ``Beta(alpha, alpha)`` 采样。
    """
    if spec_a.shape != spec_b.shape:
        raise ValueError("两段谱图形状必须一致")
    rng = rng or np.random.default_rng()
    lam = float(rng.beta(alpha, alpha)) if alpha > 0 else 0.5
    return lam * spec_a + (1.0 - lam) * spec_b


def two_views(
    spec: NDArray[np.float64],
    *,
    rng: np.random.Generator | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """给对比学习生成两个弱增强视图。"""
    rng = rng or np.random.default_rng()

    def one(x: NDArray[np.float64]) -> NDArray[np.float64]:
        x = spec_augment(x, rng=rng)
        x = random_gain(x, rng=rng)
        return time_shift(x, rng=rng)

    return one(spec), one(spec)
