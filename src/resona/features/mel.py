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
