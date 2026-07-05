"""对数梅尔谱前端。

把 :class:`resona.config.FeatureConfig` 里的参数落到一个可调用对象上，内部缓存
梅尔滤波器组，避免每次前向都重复构造。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from resona.config import FeatureConfig
from resona.features.mel import mel_filterbank
from resona.features.stft import magnitude_spectrogram


class LogMelSpectrogram:
    """把单通道波形转成对数梅尔谱，输出形状 ``(n_mels, n_frames)``。"""

    def __init__(self, config: FeatureConfig | None = None) -> None:
        self.config = config or FeatureConfig()
        self._fb = mel_filterbank(
            n_mels=self.config.n_mels,
            n_fft=self.config.n_fft,
            sample_rate=self.config.sample_rate,
            f_min=self.config.f_min,
            f_max=self.config.f_max,
        )

    @property
    def filterbank(self) -> NDArray[np.float64]:
        """缓存的梅尔滤波器组 ``(n_mels, n_freqs)``。"""
        return self._fb

    def __call__(self, waveform: NDArray[np.float64]) -> NDArray[np.float64]:
        waveform = np.asarray(waveform, dtype=np.float64)
        if waveform.ndim != 1:
            raise ValueError("LogMelSpectrogram 只接受单通道一维波形")
        power = magnitude_spectrogram(
            waveform,
            n_fft=self.config.n_fft,
            hop_length=self.config.hop_length,
            win_length=self.config.win_length,
            center=self.config.center,
            power=2.0,
        )
        mel = self._fb @ power
        return np.log(mel + self.config.log_offset)
