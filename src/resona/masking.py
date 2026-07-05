"""时频块（patch）划分与掩码策略。

掩码声学建模会把谱图切成不重叠的时频块，遮住一部分再让模型重建。这里只处理“哪些
块被遮住”的组合逻辑，纯 numpy 实现、与具体后端无关，方便单测与可视化。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class PatchGrid:
    """谱图的块网格布局。"""

    n_freq: int  # 频率方向的块数
    n_time: int  # 时间方向的块数
    patch_freq: int
    patch_time: int

    @property
    def n_patches(self) -> int:
        return self.n_freq * self.n_time

    def expand(self, patch_mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
        """把 ``(n_freq, n_time)`` 的块级掩码放大成逐 bin 的掩码。"""
        if patch_mask.shape != (self.n_freq, self.n_time):
            raise ValueError("patch_mask 形状与网格不一致")
        block = np.ones((self.patch_freq, self.patch_time), dtype=bool)
        return np.kron(patch_mask, block)


def patch_grid(shape: tuple[int, int], patch_freq: int, patch_time: int) -> PatchGrid:
    """由谱图形状 ``(n_mels, n_frames)`` 构造块网格（多余的边缘 bin 会被丢弃）。"""
    n_mels, n_frames = shape
    if patch_freq <= 0 or patch_time <= 0:
        raise ValueError("patch 尺寸必须为正")
    return PatchGrid(
        n_freq=n_mels // patch_freq,
        n_time=n_frames // patch_time,
        patch_freq=patch_freq,
        patch_time=patch_time,
    )
