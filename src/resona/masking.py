"""时频块（patch）划分与掩码策略。

掩码声学建模会把谱图切成不重叠的时频块，遮住一部分再让模型重建。这里只处理“哪些
块被遮住”的组合逻辑，纯 numpy 实现、与具体后端无关，方便单测与可视化。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from resona.config import MaskConfig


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


@dataclass
class MaskResult:
    """一次掩码的结果。"""

    grid: PatchGrid
    patch_mask: NDArray[np.bool_]  # (n_freq, n_time)，True 表示被遮住

    @property
    def num_masked(self) -> int:
        return int(self.patch_mask.sum())

    @property
    def mask_ratio(self) -> float:
        return self.num_masked / max(self.grid.n_patches, 1)

    @property
    def masked_indices(self) -> NDArray[np.int64]:
        """被遮住块的展平索引（行优先）。"""
        return np.flatnonzero(self.patch_mask.reshape(-1)).astype(np.int64)

    def bin_mask(self) -> NDArray[np.bool_]:
        return self.grid.expand(self.patch_mask)


def _random_mask(grid: PatchGrid, ratio: float, rng: np.random.Generator) -> NDArray[np.bool_]:
    total = grid.n_patches
    n_mask = int(round(ratio * total))
    flat = np.zeros(total, dtype=bool)
    if n_mask > 0:
        idx = rng.choice(total, size=n_mask, replace=False)
        flat[idx] = True
    return flat.reshape(grid.n_freq, grid.n_time)


def _block_mask(
    grid: PatchGrid, ratio: float, rng: np.random.Generator, min_block: int
) -> NDArray[np.bool_]:
    """沿时间轴按连续块遮挡，更接近真实的丢帧 / 遮挡场景。"""
    mask = np.zeros((grid.n_freq, grid.n_time), dtype=bool)
    target = int(round(ratio * grid.n_patches))
    masked = 0
    guard = 0
    while masked < target and guard < 10 * grid.n_time:
        guard += 1
        width = int(rng.integers(min_block, max(min_block, grid.n_time // 4) + 1))
        start = int(rng.integers(0, grid.n_time))
        cols = np.arange(start, min(start + width, grid.n_time))
        f0 = int(rng.integers(0, grid.n_freq))
        newly = ~mask[f0, cols]
        mask[f0, cols] = True
        masked += int(newly.sum())
    return mask


def _axis_mask(
    grid: PatchGrid, ratio: float, rng: np.random.Generator, *, axis: int
) -> NDArray[np.bool_]:
    """整行（时间）或整列（频率）遮挡。``axis=1`` 遮时间列，``axis=0`` 遮频率行。"""
    mask = np.zeros((grid.n_freq, grid.n_time), dtype=bool)
    n = grid.n_time if axis == 1 else grid.n_freq
    k = int(round(ratio * n))
    if k <= 0:
        return mask
    idx = rng.choice(n, size=k, replace=False)
    if axis == 1:
        mask[:, idx] = True
    else:
        mask[idx, :] = True
    return mask


def _timefreq_mask(grid: PatchGrid, ratio: float, rng: np.random.Generator) -> NDArray[np.bool_]:
    """时间与频率方向各遮一部分再取并集（SpecAugment 风格）。"""
    half = 1.0 - (1.0 - ratio) ** 0.5  # 使并集比例约等于目标 ratio
    t = _axis_mask(grid, half, rng, axis=1)
    f = _axis_mask(grid, half, rng, axis=0)
    return t | f


def build_masker(config: MaskConfig) -> Callable[[tuple[int, int]], MaskResult]:
    """根据 :class:`resona.config.MaskConfig` 返回一个 ``masker(shape) -> MaskResult``。"""
    from resona.config import MaskConfig as _MaskConfig

    if not isinstance(config, _MaskConfig):
        raise TypeError("build_masker 需要 MaskConfig")

    strategies = {
        "random": lambda g, rng: _random_mask(g, config.mask_ratio, rng),
        "block": lambda g, rng: _block_mask(g, config.mask_ratio, rng, config.min_block),
        "time": lambda g, rng: _axis_mask(g, config.mask_ratio, rng, axis=1),
        "freq": lambda g, rng: _axis_mask(g, config.mask_ratio, rng, axis=0),
        "timefreq": lambda g, rng: _timefreq_mask(g, config.mask_ratio, rng),
    }
    if config.strategy not in strategies:
        raise ValueError(f"未知掩码策略 {config.strategy!r}")
    make = strategies[config.strategy]

    def masker(shape: tuple[int, int]) -> MaskResult:
        grid = patch_grid(shape, config.patch_freq, config.patch_time)
        rng = np.random.default_rng(config.seed)
        return MaskResult(grid=grid, patch_mask=make(grid, rng))

    return masker
