"""WAV 读写工具。

只用标准库 ``wave`` + numpy，支持 16 位 PCM 的读写。多通道返回 ``(n_channels, n_samples)``，
单通道返回一维数组，和前端的输入约定保持一致。刻意不引入 soundfile / scipy，保持依赖精简。
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

_INT16_MAX = 32767.0


def read_wav(path: str | Path) -> tuple[NDArray[np.float64], int]:
    """读取 16 位 PCM WAV，返回 ``(samples, sample_rate)``，幅度归一到 ``[-1, 1]``。"""
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / _INT16_MAX
    if n_channels > 1:
        data = data.reshape(-1, n_channels).T  # (n_channels, n_samples)
    return data, sample_rate


def write_wav(path: str | Path, samples: NDArray[np.float64], sample_rate: int) -> None:
    """写出 16 位 PCM WAV。接受一维或 ``(n_channels, n_samples)`` 的浮点数组。"""
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim == 1:
        interleaved = samples
        n_channels = 1
    else:
        n_channels = samples.shape[0]
        interleaved = samples.T.reshape(-1)
    clipped = np.clip(interleaved, -1.0, 1.0)
    pcm = (clipped * _INT16_MAX).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(n_channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
