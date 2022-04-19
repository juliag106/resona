"""声场（多通道）空间线索。

除了每个通道各自的谱能量，声场信号的价值在于通道之间的关系：能量差、相位差、
以及有功声强的方向。这些量都在复数 STFT 上计算，是把声场信号纳入统一表示的关键。

约定输入的多通道波形形状为 ``(n_channels, n_samples)``，函数内部按通道做 STFT。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from resona.config import FeatureConfig
from resona.features.stft import stft


def channel_stfts(waveform: NDArray[np.float64], config: FeatureConfig) -> NDArray[np.complex128]:
    """对多通道波形逐通道做 STFT，返回 ``(n_channels, n_freqs, n_frames)``。"""
    waveform = np.asarray(waveform, dtype=np.float64)
    if waveform.ndim != 2:
        raise ValueError("期望形状 (n_channels, n_samples) 的多通道波形")
    specs = [
        stft(
            ch,
            n_fft=config.n_fft,
            hop_length=config.hop_length,
            win_length=config.win_length,
            center=config.center,
        )
        for ch in waveform
    ]
    return np.stack(specs, axis=0)


def interchannel_level_difference(
    ref: NDArray[np.complex128],
    other: NDArray[np.complex128],
    *,
    eps: float = 1e-8,
) -> NDArray[np.float64]:
    """通道间能量差 ILD（dB），形状与输入 STFT 相同 ``(n_freqs, n_frames)``。"""
    return 20.0 * np.log10((np.abs(other) + eps) / (np.abs(ref) + eps))


def interchannel_phase_difference(
    ref: NDArray[np.complex128],
    other: NDArray[np.complex128],
) -> NDArray[np.float64]:
    """通道间相位差 IPD（弧度，落在 ``[-pi, pi]``），形状 ``(n_freqs, n_frames)``。

    用互谱的相位而不是两个相位相减，避免相位缠绕带来的跳变。
    """
    return np.angle(other * np.conj(ref))


def active_intensity(
    pressure: NDArray[np.complex128],
    gradients: NDArray[np.complex128],
) -> NDArray[np.float64]:
    """有功声强矢量。

    对一阶 Ambisonics / B-format 而言，``pressure`` 是全指向 W 分量 ``(n_freqs, n_frames)``，
    ``gradients`` 是速度类分量堆叠成的 ``(k, n_freqs, n_frames)``（如 X/Y/Z）。有功声强
    正比于 ``Re(conj(W) * grad)``，其方向指向声源，是声场信号最有判别力的空间线索之一。
    """
    if gradients.ndim != 3:
        raise ValueError("gradients 形状应为 (k, n_freqs, n_frames)")
    return np.real(np.conj(pressure)[None, :, :] * gradients)


def magnitude_squared_coherence(
    ref: NDArray[np.complex128],
    other: NDArray[np.complex128],
    *,
    time_avg: int = 5,
    eps: float = 1e-10,
) -> NDArray[np.float64]:
    """幅度平方相干（MSC），取值 ``[0, 1]``，反映两通道的一致程度。

    相干需要在时间上做平滑才有意义，这里用长度为 ``time_avg`` 的滑动平均近似期望。
    扩散声场下 MSC 偏低，直达声主导时偏高，对区分混响 / 声源方向有帮助。
    """
    sxy = ref * np.conj(other)
    sxx = np.abs(ref) ** 2
    syy = np.abs(other) ** 2

    kernel = np.ones(max(time_avg, 1)) / max(time_avg, 1)

    def smooth(mat: NDArray[np.complex128]) -> NDArray[np.complex128]:
        return np.apply_along_axis(
            lambda row: np.convolve(row, kernel, mode="same"), axis=1, arr=mat
        )

    sxy_s = smooth(sxy)
    sxx_s = np.real(smooth(sxx))
    syy_s = np.real(smooth(syy))
    msc = (np.abs(sxy_s) ** 2) / (sxx_s * syy_s + eps)
    # 静音 / 数值误差可能让结果略超出 [0, 1]，clip 回理论范围。
    return np.clip(msc, 0.0, 1.0)
