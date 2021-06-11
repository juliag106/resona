"""统一声学前端。

把三类信号收敛到同一个输出张量 ``(n_planes, n_mels, n_frames)``：

- 语音 / 环境声：单个对数梅尔平面（多通道时先下混为单通道）；
- 声场信号：对数梅尔平面 + 若干空间线索平面（ILD、IPD，相对参考通道），
  空间线索会用梅尔滤波器组做频带池化，从而和对数梅尔对齐到同样的频率维度。

这样下游的掩码建模 / 对比模型无需关心信号来自哪一类，只面对统一的“类图像”表示。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from resona.config import FeatureConfig
from resona.domains import Domain
from resona.features.logmel import LogMelSpectrogram
from resona.features.spatial import (
    channel_stfts,
    interchannel_level_difference,
    interchannel_phase_difference,
)


class UnifiedFrontend:
    """按信号域把波形转成统一的 ``(n_planes, n_mels, n_frames)`` 表示。"""

    def __init__(
        self,
        config: FeatureConfig | None = None,
        *,
        domain: Domain | str = Domain.SPEECH,
    ) -> None:
        self.domain = Domain.coerce(domain)
        self.config = config or FeatureConfig()
        self.logmel = LogMelSpectrogram(self.config)
        fb = self.logmel.filterbank
        # 频带池化用的归一化滤波器组：每个梅尔带对落在其中的线性 bin 求加权平均。
        self._pool = fb / (fb.sum(axis=1, keepdims=True) + 1e-8)

    def _mel_pool(self, linear_feat: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._pool @ linear_feat

    def _downmix(self, waveform: NDArray[np.float64]) -> NDArray[np.float64]:
        return waveform if waveform.ndim == 1 else waveform.mean(axis=0)

    def __call__(self, waveform: NDArray[np.float64]) -> NDArray[np.float64]:
        waveform = np.asarray(waveform, dtype=np.float64)

        if self.domain is not Domain.FIELD or waveform.ndim == 1:
            logmel = self.logmel(self._downmix(waveform))
            return logmel[None, :, :]

        if waveform.shape[0] < 2:
            raise ValueError("声场域需要至少 2 个通道")

        planes = [self.logmel(waveform.mean(axis=0))]
        specs = channel_stfts(waveform, self.config)
        ref = specs[0]
        for other in specs[1:]:
            planes.append(self._mel_pool(interchannel_level_difference(ref, other)))
            planes.append(self._mel_pool(interchannel_phase_difference(ref, other)))
        return np.stack(planes, axis=0)

    def n_planes(self, n_channels: int = 1) -> int:
        """给定通道数时输出的特征平面数。

        语音 / 环境声恒为 1；声场为 ``1 + 2 * (n_channels - 1)``（每个非参考通道贡献
        ILD 与 IPD 两个平面）。
        """
        if self.domain is not Domain.FIELD or n_channels < 2:
            return 1
        return 1 + 2 * (n_channels - 1)
