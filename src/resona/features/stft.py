"""短时傅里叶变换的底层构件：分帧与窗函数。

这里刻意只用 numpy 实现，保证在 CI 或离线环境下都能跑，也方便和 torch
版本做数值对照。真正的幅度谱在 :func:`magnitude_spectrogram` 中实现。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def hann_window(win_length: int, *, periodic: bool = True) -> NDArray[np.float64]:
    """生成 Hann 窗。

    ``periodic=True`` 与 ``numpy.hanning`` 的对称窗不同，采用 DFT 友好的周期窗，
    这也是绝大多数 STFT 实现（librosa / torch）默认使用的形式。
    """
    if win_length < 1:
        raise ValueError("win_length 必须为正整数")
    if win_length == 1:
        return np.ones(1, dtype=np.float64)
    denom = win_length if periodic else win_length - 1
    n = np.arange(win_length, dtype=np.float64)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * n / denom)


def frame_signal(
    signal: NDArray[np.float64],
    frame_length: int,
    hop_length: int,
    *,
    center: bool = True,
) -> NDArray[np.float64]:
    """把一维信号切成 ``(n_frames, frame_length)`` 的重叠帧矩阵。

    ``center=True`` 时先对信号做反射填充，使第 ``t`` 帧以 ``t * hop_length``
    为中心，和常见的 STFT 约定保持一致。
    """
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim != 1:
        raise ValueError("frame_signal 只接受一维信号")
    if center:
        pad = frame_length // 2
        # reflect 要求填充宽度小于信号长度；过短时退化为常数填充，避免报错。
        mode = "reflect" if signal.shape[0] > pad else "constant"
        signal = np.pad(signal, pad, mode=mode)
    if signal.shape[0] < frame_length:
        # 信号太短时补零，至少产出一帧。
        signal = np.pad(signal, (0, frame_length - signal.shape[0]))
    n_frames = 1 + (signal.shape[0] - frame_length) // hop_length
    idx = np.arange(frame_length)[None, :] + hop_length * np.arange(n_frames)[:, None]
    return signal[idx]


def _analysis_window(win_length: int, n_fft: int) -> NDArray[np.float64]:
    """得到长度为 ``n_fft`` 的分析窗；``win_length`` 更短时居中补零。"""
    if win_length > n_fft:
        raise ValueError("win_length 不能超过 n_fft")
    window = hann_window(win_length)
    if win_length == n_fft:
        return window
    pad = n_fft - win_length
    left = pad // 2
    return np.pad(window, (left, pad - left))


def stft(
    signal: NDArray[np.float64],
    *,
    n_fft: int,
    hop_length: int,
    win_length: int | None = None,
    center: bool = True,
) -> NDArray[np.complex128]:
    """计算单通道信号的复数 STFT，返回形状 ``(n_freqs, n_frames)``。"""
    win_length = win_length or n_fft
    window = _analysis_window(win_length, n_fft)
    frames = frame_signal(signal, n_fft, hop_length, center=center)
    spec = np.fft.rfft(frames * window[None, :], n=n_fft, axis=1)
    return spec.T


def magnitude_spectrogram(
    signal: NDArray[np.float64],
    *,
    n_fft: int,
    hop_length: int,
    win_length: int | None = None,
    center: bool = True,
    power: float = 1.0,
) -> NDArray[np.float64]:
    """幅度谱（``power=1``）或功率谱（``power=2``），形状 ``(n_freqs, n_frames)``。"""
    spec = stft(signal, n_fft=n_fft, hop_length=hop_length, win_length=win_length, center=center)
    mag = np.abs(spec)
    return mag if power == 1.0 else mag**power
